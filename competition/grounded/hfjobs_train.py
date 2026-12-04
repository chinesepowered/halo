"""Train any grounded SFT recipe on one HF Jobs GPU in the public Halo training image, running this checkout's Halo
(the tree first on PYTHONPATH, as modal_train.py mounts it). The checkout goes to the runs dataset; the job downloads
the weights anonymously, trains into {out}/train with the launch log beside it (Halo refuses a non-empty output_dir),
and uploads the newest checkpoint as runs/<label>/adapter/ with the log, a GPU memory trace and meta.json. The recipe
trains on the dataset it names; --data trains it on those rows instead, through a copy of the recipe that names them.
  python competition/grounded/hfjobs_train.py --token-file <file> --label <label> \\
      --recipe competition/grounded/sft-qwen3.5-4b-grounded-lora.yaml [--data <sft rows.jsonl>] \\
      [--overrides "--max_steps=1 --learning_rate=0.0 --save_steps=1 --eval_strategy=no"]   # a zero adapter
--dry-run prints the job it would start and uploads nothing. Watch and fetch with hf_runs.py."""

import argparse
import json
import logging
import pathlib
import shlex
import tempfile

from hf_runs import ROOT, launch, read_token, runs_repo, upload_input, upload_tree
from huggingface_hub import HfApi
from images import HALO_IMAGE
from recipes import with_local_data

logger = logging.getLogger(__name__)

TREE_ROOT = "/tmp/run/tree"
# Where the job writes the --data rows and the recipe copy that trains on them.
DATA_PATH = "/tmp/run/data/sft.jsonl"
RECIPE_PATH = "/tmp/run/data/recipe.yaml"


def build_steps(recipe: str, overrides: list[str]) -> list[dict]:
    """The training step: scripts/training/sft.py on the recipe from the tree, into {out}/train."""
    command = ["python", "scripts/training/sft.py", recipe, "--output_dir={out}/train", *overrides]
    env = {"PYTHONPATH": TREE_ROOT, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    return [{"name": "train", "command": command, "env": env}]


def build_spec(label: str, recipe: str, overrides: list[str], data: bool) -> dict:
    """The job spec: train the recipe as it stands, or, with ``data``, the copy at RECIPE_PATH that names the rows the
    job writes to DATA_PATH."""
    spec = {"root": TREE_ROOT, "label": label, "adapter_from": "{out}/train"}
    if not data:
        return spec | {"steps": build_steps(recipe, overrides)}
    inputs = {name: f"runs/{label}/inputs/{name}" for name in ("sft.jsonl", "recipe.yaml")}
    place = {DATA_PATH: "sft.jsonl", RECIPE_PATH: "recipe.yaml"}
    return spec | {"inputs": inputs, "place": place, "steps": build_steps(RECIPE_PATH, overrides)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--token-file", required=True, help="a file holding the token for Jobs and the runs dataset")
    parser.add_argument("--label", required=True, help="the run's name: runs/<label>/ in the dataset")
    parser.add_argument("--recipe", required=True, help="the SFT recipe, a path in this checkout")
    parser.add_argument("--data", help="SFT rows (JSONL) to train on instead of the recipe's dataset")
    parser.add_argument("--overrides", default="", help="extra sft.py flags, e.g. --max_steps=3")
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="6h")
    parser.add_argument(
        "--backend", choices=("hf", "modal"), default="hf", help="HF Jobs, or one Modal GPU on the active profile"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    recipe = (ROOT / args.recipe).resolve().relative_to(ROOT).as_posix()
    spec = build_spec(args.label, recipe, shlex.split(args.overrides), data=bool(args.data))
    if args.dry_run:
        plan = {"image": HALO_IMAGE, "flavor": args.flavor, "timeout": args.timeout, "spec": spec}
        logger.info("%s", json.dumps(plan, indent=1))
        return
    token = read_token(args.token_file)
    api = HfApi(token=token)
    repo = runs_repo(api)
    spec |= {"repo": repo, "tree": upload_tree(api, repo)}
    if args.data:
        upload_input(api, repo, args.label, args.data, "sft.jsonl")
        with tempfile.TemporaryDirectory() as directory:
            copy = pathlib.Path(directory) / "recipe.yaml"
            copy.write_text(with_local_data((ROOT / recipe).read_text(encoding="utf-8"), DATA_PATH), encoding="utf-8")
            upload_input(api, repo, args.label, str(copy), "recipe.yaml")
    launch(
        api,
        image=HALO_IMAGE,
        spec=spec,
        flavor=args.flavor,
        timeout=args.timeout,
        label=args.label,
        token=token,
        backend=args.backend,
    )


if __name__ == "__main__":
    main()
