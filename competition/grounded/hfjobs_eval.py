"""Run the grounded eval (run_eval.sh, then eval_report.py) for any profiled model on one HF Jobs GPU in the public
vLLM image that serves it (images.py). The checkout and the items files go to the runs dataset; the job downloads the
weights anonymously, runs each step's eval and its report, and uploads replies, metrics, logs and reports to
runs/<label>/<step>*. --adapter-run fetches the adapter a hfjobs_train.py run saved (runs/<run>/adapter) to
{in}/adapter, which a step serves by naming it, so one job can run the base and the adapter on the same requests (the
zero-adapter check); repeated as name=<run>, it fetches each run's adapter to {in}/<name>, so one job compares several
adapters on the same requests and seeds.
  python competition/grounded/hfjobs_eval.py --token-file <file> --label qwen3.5-4b-base --model Qwen/Qwen3.5-4B \\
      --items standard=items_eval_final_variants.jsonl hard=items_hard_eval.jsonl \\
      --step 'off=--latency-probe 20' \\
      --step 'on-low=--template-kwargs reasoning_effort=low --temperature 1.0 --top-p 0.95 --latency-probe 20'
  ... --adapter-run <train label> --step 'tuned=--adapter {in}/adapter --latency-probe 20'
  ... --adapter-run r2=<run> --adapter-run r3=<run> --step 'r2=--adapter {in}/r2' --step 'r3=--adapter {in}/r3'
--tree reruns an uploaded checkout, so runs compare on one code; --dry-run prints the job it would start and uploads
nothing. Watch and fetch with hf_runs.py."""

import argparse
import json
import logging
import pathlib
import shlex

from hf_runs import launch, read_token, runs_repo, upload_input, upload_tree
from huggingface_hub import HfApi
from images import serving_image
from model_profiles import require_profile

logger = logging.getLogger(__name__)

TREE_ROOT = "/tmp/run/tree"


def adapter_dirs(entries: list[str]) -> dict[str, str]:
    """The job spec's input_dirs for the --adapter-run entries: a bare run's adapter to {in}/adapter, a name=<run>
    entry's to {in}/<name>; raises when two entries take one name."""
    dirs: dict[str, str] = {}
    for entry in entries:
        name, _, run = entry.rpartition("=")
        name = name or "adapter"
        if name in dirs:
            raise SystemExit(f"two --adapter-run entries fetch to {{in}}/{name}: name each, as name=<run>")
        dirs[name] = f"runs/{run}/adapter"
    return dirs


def build_steps(model: str, names: list[str], steps: dict[str, list[str]]) -> list[dict]:
    """Each step's run_eval.sh call on the named items, then its eval_report.py tables over the same files."""
    items = [f"{{in}}/{name}.jsonl" for name in names]
    result = []
    for step, flags in steps.items():
        # eval.py names its output directory after the served adapter, or the model when there is none.
        served = flags[flags.index("--adapter") + 1] if "--adapter" in flags else model
        command = ["bash", "competition/grounded/run_eval.sh", "--model", model, "--items", *items]
        result.append({"name": step, "command": [*command, "--out", f"{{out}}/{step}", *flags]})
        run = f"{{out}}/{step}/{pathlib.PurePosixPath(served).name}"
        report = ["python3", "competition/grounded/eval_report.py", "--run", run]
        subsets = [f"{name}={{in}}/{name}.jsonl" for name in names]
        result.append(
            {
                "name": f"{step}.report",
                "command": [*report, "--items", *subsets, "--json", f"{{out}}/{step}.summary.json"],
                "continue_on_error": True,
            }
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--token-file", required=True, help="a file holding the token for Jobs and the runs dataset")
    parser.add_argument("--label", required=True, help="the run's name: runs/<label>/ in the dataset")
    parser.add_argument("--model", required=True, help="a hub id model_profiles.PROFILES holds")
    parser.add_argument("--items", nargs="+", required=True, help="name=items.jsonl, scored together")
    parser.add_argument("--step", action="append", required=True, help="name=<eval.py flags>, run in order")
    parser.add_argument(
        "--adapter-run",
        action="append",
        default=[],
        help="a hfjobs_train.py run whose adapter the job fetches to {in}/adapter, or name=<run> to {in}/<name>",
    )
    parser.add_argument(
        "--tree", help="an uploaded tree (trees/grounded-<digest>.tar.gz) to run instead of this checkout"
    )
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="2h")
    parser.add_argument(
        "--backend", choices=("hf", "modal"), default="hf", help="HF Jobs, or one Modal GPU on the active profile"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    require_profile(args.model)
    image = serving_image(args.model)
    files = dict(entry.split("=", 1) for entry in args.items)
    steps = {name: shlex.split(flags) for name, flags in (entry.split("=", 1) for entry in args.step)}
    spec = {
        "root": TREE_ROOT,
        "label": args.label,
        "inputs": {f"{name}.jsonl": f"runs/{args.label}/inputs/{name}.jsonl" for name in files},
        "input_dirs": adapter_dirs(args.adapter_run),
        "steps": build_steps(args.model, list(files), steps),
    }
    if args.dry_run:
        plan = {"image": image, "flavor": args.flavor, "timeout": args.timeout, "spec": spec}
        logger.info("%s", json.dumps(plan, indent=1))
        return
    token = read_token(args.token_file)
    api = HfApi(token=token)
    repo = runs_repo(api)
    if args.tree and not api.file_exists(repo, args.tree, repo_type="dataset"):
        raise SystemExit(f"{repo} holds no {args.tree}")
    spec |= {"repo": repo, "tree": args.tree or upload_tree(api, repo)}
    for name, local in files.items():
        upload_input(api, repo, args.label, local, f"{name}.jsonl")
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
