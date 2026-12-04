"""Train an offline-GRPO recipe on one HF Jobs GPU in the public Halo training image, continuing from a hfjobs_train.py
run's SFT adapter and running this checkout's Halo (the tree first on PYTHONPATH). The job fetches that adapter, folds
it into its base with merge_peft_adapters.py --streaming outside the run's output, trains a fresh adapter on the merged
model and the uploaded rows through a copy of the recipe that names them, then stacks the two adapters into one on the
base with concat_lora.py. The folded adapter is uploaded as runs/<label>/adapter/, the GRPO checkpoints under train/,
and for a model whose vLLM LoRA names modules otherwise (engine_adapter.py) the folded adapter's engine copy as engine/.
  python competition/grounded/hfjobs_grpo.py --token-file <file> --label <label> --model <hub id> \\
      --adapter-run <SFT run> --recipe competition/grounded/offline-grpo-inkling2-mini-grounded.yaml \\
      --data <build_grpo.py rows> [--overrides="--max_steps=3 --save_steps=3 --eval_strategy=no"]   # a smoke test
--dry-run prints the job it would start and uploads nothing. Watch and fetch with hf_runs.py, and score the folded
adapter with hfjobs_eval.py --adapter-run <label>."""

import argparse
import json
import logging
import pathlib
import shlex
import tempfile

from engine_adapter import ENGINE_RENAMES
from hf_runs import (
    ADAPTER_DIR,
    ROOT,
    adapter_input_dirs,
    launch,
    read_token,
    runs_repo,
    upload_input,
    upload_tree,
    verify_adapter_run,
)
from huggingface_hub import HfApi
from images import HALO_IMAGE
from model_profiles import require_profile
from recipes import with_local_data

logger = logging.getLogger(__name__)

TREE_ROOT = "/tmp/run/tree"
# Where the job writes the rows and the recipe copy that trains on them.
DATA_PATH = "/tmp/run/data/grpo.jsonl"
RECIPE_PATH = "/tmp/run/data/recipe.yaml"
# The SFT model, the base with the adapter folded in: outside {out}, so it is never uploaded.
MERGED_PATH = "/tmp/run/merged"
FOLDED_PATH = "{out}/fold/checkpoint-0"


def build_steps(model: str, overrides: list[str]) -> list[dict]:
    """Merge the fetched SFT adapter into its base, train offline GRPO on the merged model into {out}/train, fold the
    SFT adapter with the newest GRPO checkpoint into FOLDED_PATH and, where vLLM names ``model``'s modules otherwise,
    write the folded adapter's engine copy to {out}/engine."""
    env = {"PYTHONPATH": TREE_ROOT, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    merge = ["python", "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", ADAPTER_DIR]
    merge += ["--output_dir", MERGED_PATH, "--streaming"]
    train = ["python", "scripts/training/grpo/offline.py", RECIPE_PATH, "--output_dir={out}/train"]
    train += [f"--model_name_or_path={MERGED_PATH}", *overrides]
    fold = ["python3", "competition/grounded/concat_lora.py", "--first", ADAPTER_DIR, "--second", "{out}/train"]
    fold += ["--out", FOLDED_PATH]
    steps = [
        {"name": "merge", "command": merge, "env": env},
        {"name": "train", "command": train, "env": env},
        {"name": "fold", "command": fold, "env": env},
    ]
    if model in ENGINE_RENAMES:
        engine = ["python3", "competition/grounded/engine_adapter.py", "--model", model, "--adapter", FOLDED_PATH]
        steps.append({"name": "engine", "command": [*engine, "--out", "{out}/engine"], "env": env})
    return steps


def build_spec(label: str, model: str, adapter_run: str, overrides: list[str]) -> dict:
    """The job spec: the SFT run's adapter as an input directory, the rows and the recipe copy as input files placed
    where the copy names them, the three steps, and the folded adapter as the run's adapter."""
    return {
        "root": TREE_ROOT,
        "label": label,
        "inputs": {name: f"runs/{label}/inputs/{name}" for name in ("grpo.jsonl", "recipe.yaml")},
        "input_dirs": adapter_input_dirs(adapter_run),
        "place": {DATA_PATH: "grpo.jsonl", RECIPE_PATH: "recipe.yaml"},
        "steps": build_steps(model, overrides),
        "adapter_from": "{out}/fold",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--token-file", required=True, help="a file holding the token for Jobs and the runs dataset")
    parser.add_argument("--label", required=True, help="the run's name: runs/<label>/ in the dataset")
    parser.add_argument("--model", required=True, help="the base's hub id, a profile of model_profiles.py")
    parser.add_argument(
        "--adapter-run", required=True, help="the hfjobs_train.py run whose SFT adapter GRPO continues"
    )
    parser.add_argument("--recipe", required=True, help="the offline-GRPO recipe, a path in this checkout")
    parser.add_argument("--data", required=True, help="build_grpo.py's rows (JSONL) to train on")
    parser.add_argument("--overrides", default="", help="extra offline.py flags, e.g. --max_steps=3")
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="6h")
    parser.add_argument(
        "--backend", choices=("hf", "modal"), default="hf", help="HF Jobs, or one Modal GPU on the active profile"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    require_profile(args.model)
    recipe = (ROOT / args.recipe).resolve().relative_to(ROOT).as_posix()
    spec = build_spec(args.label, args.model, args.adapter_run, shlex.split(args.overrides))
    if args.dry_run:
        plan = {"image": HALO_IMAGE, "flavor": args.flavor, "timeout": args.timeout, "recipe": recipe, "spec": spec}
        logger.info("%s", json.dumps(plan, indent=1))
        return
    token = read_token(args.token_file)
    api = HfApi(token=token)
    repo = runs_repo(api)
    verify_adapter_run(api, repo, args.adapter_run)
    spec |= {"repo": repo, "tree": upload_tree(api, repo)}
    upload_input(api, repo, args.label, args.data, "grpo.jsonl")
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
