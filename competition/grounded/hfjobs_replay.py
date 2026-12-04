"""Sample the replay rows (sample_replay.py) for any profiled base model on one HF Jobs GPU in the public vLLM image
that serves it (images.py). The checkout and the prompts go to the runs dataset; the job downloads the weights
anonymously, samples, and uploads the rows, their report and the log to runs/<label>/.
  python competition/grounded/hfjobs_replay.py --token-file <file> --label ministral3-8b-replay \\
      --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --prompts replay_prompts.jsonl [--strata tool_use]
--strata keeps the named strata only; where general_check reads no tool calls in the model's reply format, the tool
prompts stay out of the upload and the plan counts them. --config defaults to the profile's SFT recipe; --tree reruns
an uploaded checkout; --dry-run prints the job it would start and uploads nothing. Fetch with hf_runs.py, then mix the
rows into the SFT data with mix_sft.py."""

import argparse
import json
import logging
import pathlib
import shlex
import tempfile
from collections import Counter

import general_check
from hf_runs import ROOT, launch, read_token, runs_repo, upload_input, upload_tree
from huggingface_hub import HfApi
from images import serving_image
from jsonl import read_jsonl, write_jsonl
from model_profiles import require_profile
from replay_rows import require_prompts

logger = logging.getLogger(__name__)

TREE_ROOT = "/tmp/run/tree"
PROMPTS = "replay_prompts.jsonl"


def build_steps(model: str, config: str, flags: list[str]) -> list[dict]:
    """The one step: sample_replay.py on the uploaded prompts, writing {out}/replay_sft.jsonl and its report."""
    command = ["python3", "competition/grounded/sample_replay.py", "--model", model, "--config", config]
    command += ["--prompts", f"{{in}}/{PROMPTS}", "--out", "{out}/replay_sft.jsonl"]
    return [{"name": "replay", "command": [*command, *flags]}]


def select_prompts(records: list[dict], strata: set[str] | None, reads_calls: bool) -> tuple[list[dict], Counter]:
    """The prompts of ``strata`` (every one when None), tool prompts only where the model's calls can be read, and the
    count left out per stratum; raises on a stratum the prompts do not hold, or when none is left."""
    present = {record.get("stratum") for record in records}
    if strata and not strata <= present:
        raise SystemExit(
            f"the prompts hold no stratum {sorted(strata - present)} (they hold {sorted(map(str, present))})"
        )
    kept, left_out = [], Counter()
    for record in records:
        if (strata and record.get("stratum") not in strata) or (record.get("tools") and not reads_calls):
            left_out[record.get("stratum")] += 1
        else:
            kept.append(record)
    if not kept:
        raise SystemExit("no prompt is left to sample")
    return kept, left_out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--token-file", required=True, help="a file holding the token for Jobs and the runs dataset")
    parser.add_argument("--label", required=True, help="the run's name: runs/<label>/ in the dataset")
    parser.add_argument("--model", required=True, help="the base model: a hub id model_profiles.PROFILES holds")
    parser.add_argument("--prompts", required=True, help="the replay prompts build_replay_prompts.py wrote")
    parser.add_argument("--strata", help="comma-separated strata to sample (default: all), such as tool_use")
    parser.add_argument("--config", help="the SFT recipe the rows feed (default: the profile's)")
    parser.add_argument("--flags", default="", help="further sample_replay.py flags, such as --max-tokens")
    parser.add_argument(
        "--tree", help="an uploaded tree (trees/grounded-<digest>.tar.gz) to run instead of this checkout"
    )
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="1h")
    parser.add_argument(
        "--backend", choices=("hf", "modal"), default="hf", help="HF Jobs, or one Modal GPU on the active profile"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    profile = require_profile(args.model)
    image = serving_image(args.model)
    config = args.config or profile.recipe
    if config is None or not (ROOT / config).is_file():
        raise SystemExit(f"no SFT recipe {config} in the checkout: pass --config")
    # Checked here, so a bad file fails before any upload.
    reads_calls = "tool_use" in general_check.scorable_tasks(profile.reply_format)
    strata = set(args.strata.split(",")) if args.strata else None
    prompts, left_out = select_prompts(require_prompts(read_jsonl(args.prompts)), strata, reads_calls)
    if left_out:
        logger.info("%d prompts stay out of the upload: %s", left_out.total(), dict(left_out))
    spec = {
        "root": TREE_ROOT,
        "label": args.label,
        "inputs": {PROMPTS: f"runs/{args.label}/inputs/{PROMPTS}"},
        "steps": build_steps(args.model, config, shlex.split(args.flags)),
    }
    if args.dry_run:
        plan = {
            "image": image,
            "flavor": args.flavor,
            "timeout": args.timeout,
            "prompts": dict(Counter(record.get("stratum") for record in prompts)),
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
    spec |= {"repo": repo, "tree": args.tree or upload_tree(api, repo)}
    with tempfile.TemporaryDirectory() as scratch:
        local = args.prompts
        if left_out:
            local = str(pathlib.Path(scratch) / PROMPTS)
            write_jsonl(local, prompts)
        upload_input(api, repo, args.label, local, PROMPTS)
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
