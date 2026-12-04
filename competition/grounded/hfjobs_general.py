"""Run the general-skills check (general_eval.py) for any profiled model on one HF Jobs GPU in the public vLLM image
that serves it (images.py). The checkout and the items go to the runs dataset; the job downloads the weights
anonymously, runs each step's check on the same items and uploads its replies, metrics.json and log to
runs/<label>/<step>*. --adapter-run fetches the adapter a hfjobs_train.py run saved (runs/<run>/adapter) to
{in}/adapter, so one job runs the base and the tuned model:
  python competition/grounded/hfjobs_general.py --token-file <file> --label qwen3.5-4b-general \\
      --model Qwen/Qwen3.5-4B --items general_items.jsonl --adapter-run <train label> \\
      --step 'base=' --step 'tuned=--adapter {in}/adapter'
Where general_check reads no tool calls in the model's reply format, the tool items stay out of the upload and the
plan counts them. --tree reruns an uploaded checkout; --dry-run prints the job it would start and uploads nothing.
Fetch with hf_runs.py, then set the tuned run against the base:
  python competition/grounded/general_check.py compare <dir>/base/<model name>/metrics.json \\
      <dir>/tuned/adapter/metrics.json"""

import argparse
import json
import logging
import pathlib
import shlex
import tempfile
from collections import Counter

import general_check
from hf_runs import (
    ADAPTER_DIR,
    adapter_input_dirs,
    launch,
    read_token,
    runs_repo,
    upload_input,
    upload_tree,
    verify_adapter_run,
)
from huggingface_hub import HfApi
from images import serving_image
from jsonl import read_jsonl, write_jsonl
from model_profiles import require_profile

logger = logging.getLogger(__name__)

TREE_ROOT = "/tmp/run/tree"
ITEMS = "general_items.jsonl"


def build_steps(model: str, steps: dict[str, list[str]]) -> list[dict]:
    """Each step's general_eval.py call on the uploaded items, which writes {out}/<step>/<model or adapter name>/."""
    command = ["python3", "competition/grounded/general_eval.py", "--model", model, "--items", f"{{in}}/{ITEMS}"]
    return [{"name": step, "command": [*command, "--out", f"{{out}}/{step}", *flags]} for step, flags in steps.items()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--token-file", required=True, help="a file holding the token for Jobs and the runs dataset")
    parser.add_argument("--label", required=True, help="the run's name: runs/<label>/ in the dataset")
    parser.add_argument("--model", required=True, help="a hub id model_profiles.PROFILES holds")
    parser.add_argument("--items", required=True, help="the items build_general_items.py wrote")
    parser.add_argument("--step", action="append", required=True, help="name=<general_eval.py flags>, run in order")
    parser.add_argument("--adapter-run", help=f"a hfjobs_train.py run whose adapter the job fetches to {ADAPTER_DIR}")
    parser.add_argument(
        "--tree", help="an uploaded tree (trees/grounded-<digest>.tar.gz) to run instead of this checkout"
    )
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="30m")
    parser.add_argument(
        "--backend", choices=("hf", "modal"), default="hf", help="HF Jobs, or one Modal GPU on the active profile"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    profile = require_profile(args.model)
    image = serving_image(args.model)
    steps = {name: shlex.split(flags) for name, flags in (entry.split("=", 1) for entry in args.step)}
    if any(ADAPTER_DIR in flag for flags in steps.values() for flag in flags) != bool(args.adapter_run):
        raise SystemExit(
            f"a step serves {ADAPTER_DIR} exactly when --adapter-run fetches it there: pass both or neither"
        )
    # The tasks the check cannot score in this reply format leave the upload; an item of an unknown task still raises.
    unscorable = set(general_check.TASKS) - set(general_check.scorable_tasks(profile.reply_format))
    items = read_jsonl(args.items)
    kept = [item for item in items if item["task"] not in unscorable]
    if not kept:
        raise SystemExit(f"{args.items} holds no items the check scores for {args.model}")
    general_check.reject_unscorable(kept, profile.reply_format)
    left_out = Counter(item["task"] for item in items if item["task"] in unscorable)
    if left_out:
        logger.info(
            "general_check scores no %s in the %r reply format: %d items stay out of the upload",
            " or ".join(sorted(left_out)),
            profile.reply_format,
            left_out.total(),
        )
    spec = {
        "root": TREE_ROOT,
        "label": args.label,
        "inputs": {ITEMS: f"runs/{args.label}/inputs/{ITEMS}"},
        "input_dirs": adapter_input_dirs(args.adapter_run),
        "steps": build_steps(args.model, steps),
    }
    if args.dry_run:
        plan = {
            "image": image,
            "flavor": args.flavor,
            "timeout": args.timeout,
            "items": dict(Counter(item["task"] for item in kept)),
            "left_out": dict(left_out),
            "spec": spec,
        }
        logger.info("%s", json.dumps(plan, indent=1))
        return
    token = read_token(args.token_file)
    api = HfApi(token=token)
    repo = runs_repo(api)
    if args.tree and not api.file_exists(repo, args.tree, repo_type="dataset"):
        raise SystemExit(f"{repo} holds no {args.tree}")
    if args.adapter_run:
        verify_adapter_run(api, repo, args.adapter_run)
    spec |= {"repo": repo, "tree": args.tree or upload_tree(api, repo)}
    with tempfile.TemporaryDirectory() as scratch:
        local = args.items
        if left_out:
            local = str(pathlib.Path(scratch) / ITEMS)
            write_jsonl(local, kept)
        upload_input(api, repo, args.label, local, ITEMS)
    launch(
        api,
        image=image,
        spec=spec,
        flavor=args.flavor,
        timeout=args.timeout,
        label=args.label,
        token=token,
        backend=args.backend,
    )


if __name__ == "__main__":
    main()
