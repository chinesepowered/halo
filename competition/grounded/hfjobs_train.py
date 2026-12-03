"""Train any grounded SFT recipe on one HF Jobs GPU in the public Halo training image, running this checkout's Halo
(the tree first on PYTHONPATH, as modal_train.py mounts it). The checkout and the --data rows go to the runs dataset;
the job writes the rows to the path the recipe's dataset names, downloads the weights anonymously, trains into
{out}/train with the launch log beside it (Halo refuses a non-empty output_dir), and uploads the newest checkpoint as
runs/<label>/adapter/ with the log, a GPU memory trace and meta.json.
  python competition/grounded/hfjobs_train.py --token-file <file> --label <label> \\
      --recipe competition/grounded/sft-qwen3.5-4b-grounded-lora.yaml --data <sft rows.jsonl> \\
      [--overrides "--max_steps=1 --learning_rate=0.0 --save_steps=1 --eval_strategy=no"]   # a zero adapter
--dry-run prints the job it would start and uploads nothing. Watch and fetch with hf_runs.py."""

import argparse
import json
import logging
import pathlib
import shlex

import yaml
from hf_runs import ROOT, launch, read_token, runs_repo, upload_input, upload_tree
from huggingface_hub import HfApi

logger = logging.getLogger(__name__)

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
TREE_ROOT = "/tmp/run/tree"


def recipe_data_paths(recipe: pathlib.Path) -> list[str]:
    """The absolute local paths the recipe's dataset names, which the job fills with the --data rows; raises when it
    names none."""
    sources = yaml.safe_load(recipe.read_text(encoding="utf-8"))["dataset"]
    paths = [source for source in sources if isinstance(source, str) and source.startswith("/")]
    if not paths:
        raise SystemExit(f"{recipe} names no local dataset path for --data to fill: {sources}")
    return paths


def build_steps(recipe: str, overrides: list[str]) -> list[dict]:
    """The training step: scripts/training/sft.py on the recipe from the tree, into {out}/train."""
    command = ["python", "scripts/training/sft.py", recipe, "--output_dir={out}/train", *overrides]
    env = {"PYTHONPATH": TREE_ROOT, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    return [{"name": "train", "command": command, "env": env}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--token-file", required=True, help="a file holding the token for Jobs and the runs dataset")
    parser.add_argument("--label", required=True, help="the run's name: runs/<label>/ in the dataset")
    parser.add_argument("--recipe", required=True, help="the SFT recipe, a path in this checkout")
    parser.add_argument("--data", required=True, help="the SFT rows JSONL the recipe's dataset path receives")
    parser.add_argument("--overrides", default="", help="extra sft.py flags, e.g. --max_steps=3")
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="6h")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    recipe = (ROOT / args.recipe).resolve().relative_to(ROOT).as_posix()
    spec = {
        "root": TREE_ROOT,
        "label": args.label,
        "inputs": {"sft.jsonl": f"runs/{args.label}/inputs/sft.jsonl"},
        "place": {path: "sft.jsonl" for path in recipe_data_paths(ROOT / recipe)},
        "steps": build_steps(recipe, shlex.split(args.overrides)),
        "adapter_from": "{out}/train",
    }
    if args.dry_run:
        plan = {"image": HALO_IMAGE, "flavor": args.flavor, "timeout": args.timeout, "spec": spec}
        logger.info("%s", json.dumps(plan, indent=1))
        return
    token = read_token(args.token_file)
    api = HfApi(token=token)
    repo = runs_repo(api)
    spec |= {"repo": repo, "tree": upload_tree(api, repo)}
    upload_input(api, repo, args.label, args.data, "sft.jsonl")
    launch(api, image=HALO_IMAGE, spec=spec, flavor=args.flavor, timeout=args.timeout, label=args.label, token=token)


if __name__ == "__main__":
    main()
