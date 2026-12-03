"""Sample the replay rows (sample_replay.py) for any profiled base model on one HF Jobs GPU in the public Halo vLLM
image. The checkout and the prompts go to the runs dataset; the job downloads the weights anonymously, samples, and
uploads the rows, their report and the log to runs/<label>/.
  python competition/grounded/hfjobs_replay.py --token-file <file> --label qwen3.5-4b-replay \\
      --model Qwen/Qwen3.5-4B --prompts replay_prompts.jsonl [--flags '--max-tokens 4096']
--config defaults to the profile's SFT recipe; --tree reruns an uploaded checkout; --dry-run prints the job it would
start and uploads nothing. Fetch with hf_runs.py, then mix the rows into the SFT data with mix_sft.py."""

import argparse
import json
import logging
import shlex
from collections import Counter

from hf_runs import ROOT, launch, read_token, runs_repo, upload_input, upload_tree
from huggingface_hub import HfApi
from jsonl import read_jsonl
from model_profiles import require_profile
from replay_rows import require_prompts

logger = logging.getLogger(__name__)

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0"
TREE_ROOT = "/tmp/run/tree"
PROMPTS = "replay_prompts.jsonl"


def build_steps(model: str, config: str, flags: list[str]) -> list[dict]:
    """The one step: sample_replay.py on the uploaded prompts, writing {out}/replay_sft.jsonl and its report."""
    command = ["python3", "competition/grounded/sample_replay.py", "--model", model, "--config", config]
    command += ["--prompts", f"{{in}}/{PROMPTS}", "--out", "{out}/replay_sft.jsonl"]
    return [{"name": "replay", "command": [*command, *flags]}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--token-file", required=True, help="a file holding the token for Jobs and the runs dataset")
    parser.add_argument("--label", required=True, help="the run's name: runs/<label>/ in the dataset")
    parser.add_argument("--model", required=True, help="the base model: a hub id model_profiles.PROFILES holds")
    parser.add_argument("--prompts", required=True, help="the replay prompts build_replay_prompts.py wrote")
    parser.add_argument("--config", help="the SFT recipe the rows feed (default: the profile's)")
    parser.add_argument("--flags", default="", help="further sample_replay.py flags, such as --max-tokens")
    parser.add_argument(
        "--tree", help="an uploaded tree (trees/grounded-<digest>.tar.gz) to run instead of this checkout"
    )
    parser.add_argument("--flavor", default="h200")
    parser.add_argument("--timeout", default="1h")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    profile = require_profile(args.model)
    config = args.config or profile.recipe
    if config is None or not (ROOT / config).is_file():
        raise SystemExit(f"no SFT recipe {config} in the checkout: pass --config")
    # Checked here, so a bad file fails before any upload.
    prompts = require_prompts(read_jsonl(args.prompts))
    spec = {
        "root": TREE_ROOT,
        "label": args.label,
        "inputs": {PROMPTS: f"runs/{args.label}/inputs/{PROMPTS}"},
        "steps": build_steps(args.model, config, shlex.split(args.flags)),
    }
    if args.dry_run:
        plan = {
            "image": VLLM_IMAGE,
            "flavor": args.flavor,
            "timeout": args.timeout,
            "prompts": dict(Counter(record.get("stratum") for record in prompts)),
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
    upload_input(api, repo, args.label, args.prompts, PROMPTS)
    launch(api, image=VLLM_IMAGE, spec=spec, flavor=args.flavor, timeout=args.timeout, label=args.label, token=token)


if __name__ == "__main__":
    main()
