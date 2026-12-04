"""Sample rollouts (sample_grpo.py) for any profiled model on one HF Jobs GPU in the public vLLM image that serves it
(images.py), for self-distillation or offline GRPO. The checkout and the items go to the runs dataset; the job
downloads the weights anonymously, samples, and uploads the rollouts, their report and the log to runs/<label>/.
  python competition/grounded/hfjobs_sample.py --token-file <file> --label ministral3-8b-rft-pilot \\
      --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --items pool_sft_v2.jsonl \\
      --exclude items_similar_to_heldout.jsonl --flags '--prompts 20 --samples 2 --temperature 0.8'
--config defaults to the profile's SFT recipe; --tree reruns an uploaded checkout; --dry-run prints the job it would
start and uploads nothing. Watch and fetch with hf_runs.py, then build the SFT rows with build_rft.py."""

import argparse
import json
import logging
import shlex

from grpo_rollouts import select_items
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
from images import serving_image
from jsonl import read_jsonl
from model_profiles import require_profile

logger = logging.getLogger(__name__)

TREE_ROOT = "/tmp/run/tree"


def build_steps(model: str, config: str, flags: list[str], exclude: bool, adapter: bool = False) -> list[dict]:
    """The one step: sample_grpo.py on the uploaded items, writing {out}/rollouts.jsonl and its report; with
    ``adapter``, it samples the model with the adapter the job fetched to ADAPTER_DIR."""
    command = ["python3", "competition/grounded/sample_grpo.py", "--model", model, "--config", config]
    command += ["--items", "{in}/items.jsonl", "--out", "{out}/rollouts.jsonl"]
    command += ["--exclude", "{in}/exclude.jsonl"] if exclude else []
    command += ["--adapter", ADAPTER_DIR] if adapter else []
    return [{"name": "sample", "command": [*command, *flags]}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--token-file", required=True, help="a file holding the token for Jobs and the runs dataset")
    parser.add_argument("--label", required=True, help="the run's name: runs/<label>/ in the dataset")
    parser.add_argument("--model", required=True, help="a hub id model_profiles.PROFILES holds")
    parser.add_argument("--items", required=True, help="the prompt pool: train items JSONL")
    parser.add_argument("--exclude", help="items JSONL whose ids are left out of the pool")
    parser.add_argument("--config", help="the training YAML the rows feed (default: the profile's SFT recipe)")
    parser.add_argument("--adapter-run", help="a hfjobs_train.py run whose adapter the job samples on --model")
    parser.add_argument(
        "--flags", default="", help="further sample_grpo.py flags, such as --samples and --temperature"
    )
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
        raise SystemExit(f"no training YAML {config} in the checkout: pass --config")
    # The pool sample_grpo.py will draw from, checked here so a bad file fails before any upload.
    exclude = frozenset(str(item["id"]) for item in read_jsonl(args.exclude)) if args.exclude else frozenset()
    pool = select_items(read_jsonl(args.items), None, 0, exclude)
    inputs = {"items.jsonl": args.items, **({"exclude.jsonl": args.exclude} if args.exclude else {})}
    spec = {
        "root": TREE_ROOT,
        "label": args.label,
        "inputs": {name: f"runs/{args.label}/inputs/{name}" for name in inputs},
        "input_dirs": adapter_input_dirs(args.adapter_run),
        "steps": build_steps(
            args.model, config, shlex.split(args.flags), bool(args.exclude), adapter=bool(args.adapter_run)
        ),
    }
    if args.dry_run:
        plan = {"image": image, "flavor": args.flavor, "timeout": args.timeout, "pool": len(pool), "spec": spec}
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
    for name, local in inputs.items():
        upload_input(api, repo, args.label, local, name)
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
