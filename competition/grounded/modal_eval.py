"""Run the grounded eval (run_eval.sh) or the general-skills check (general_eval.py) on one Modal H200 in the public
Halo vLLM image.

The weights come from the Hugging Face cache on the halo-cache Volume. Each run writes its items, a log per step and
the replies and metrics to the ftmeta Volume under runs/<label>/<step>, fetched with
`modal volume get ftmeta runs/<label> <dir>`. A step is one call of the check's command; --steps names them, e.g.
  modal run --detach competition/grounded/modal_eval.py --label base-pilot --items items_pilot.jsonl \
      --steps "low=--latency-probe 4;high=--reasoning-strength high --seeds 0"
--items joins several local files with commas (a.jsonl,b.jsonl); they are scored as one set.
An adapter modal_train.py saved sits on the same Volume: --steps "ours=--adapter /ftmeta/checkpoints/<label>".
--check general runs general_eval.py on the items build_general_items.py wrote instead, e.g.
  modal run --detach competition/grounded/modal_eval.py --label general --check general \
      --items general_items.jsonl --steps "base=;ours=--adapter /ftmeta/checkpoints/<label>/checkpoint-<N>"
"""

import json
import logging
import pathlib
import shlex
import subprocess
import time

import modal

logger = logging.getLogger(__name__)

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
# The checkout root on the launching machine; in the container this module sits at /root, and the checkout's
# files are already mounted under /workspace.
ROOT = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path("/workspace")
TEMPLATE = "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
# The command a step of each check runs, before its --items, --out and the step's flags.
CHECKS = {
    "grounded": ["bash", "competition/grounded/run_eval.sh"],
    "general": ["python3", "competition/grounded/general_eval.py"],
}

app = modal.App("ftmeta-eval")
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    # Modal reads the image's Python version through `python`, and the image ships only python3. Modal's runtime
    # finds its dependencies through its own sitecustomize, which the image's vLLM-patch sitecustomize shadows: a .pth
    # file appends them instead, after the image's packages, as that sitecustomize would.
    .run_commands(
        'ln -s "$(command -v python3)" /usr/local/bin/python',
        'echo /__modal/deps > "$(python3 -c \'import sysconfig; print(sysconfig.get_paths()["purelib"])\')/modal_deps.pth"',
    )
    .env({"HF_HOME": "/cache/hf", "VLLM_CACHE_ROOT": "/ftmeta/vllm-cache"})
    .add_local_dir(
        ROOT / "competition/grounded", "/workspace/competition/grounded", ignore=["__pycache__", ".ruff_cache"]
    )
    .add_local_file(ROOT / TEMPLATE, f"/workspace/{TEMPLATE}")
)
cache = modal.Volume.from_name("halo-cache", create_if_missing=True, version=2)
ftmeta = modal.Volume.from_name("ftmeta", create_if_missing=True, version=2)


@app.function(
    image=image,
    gpu="H200",
    cpu=8,
    memory=65536,
    volumes={"/cache": cache, "/ftmeta": ftmeta},
    timeout=90 * 60,
)
def evaluate(label: str, items: str, steps: dict[str, list[str]], check: str = "grounded") -> dict:
    """Run each step's call of the check's command (CHECKS) in order on ``items`` (JSONL text); returns each step's
    exit code and seconds, and the GPU."""
    started = time.time()
    run_dir = pathlib.Path("/ftmeta/runs") / label
    run_dir.mkdir(parents=True, exist_ok=True)
    items_path = run_dir / "items.jsonl"
    items_path.write_text(items, encoding="utf-8")
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True
    ).stdout.strip()
    outcome = {"gpu": gpu, "steps": {}}
    for name, flags in steps.items():
        command = [*CHECKS[check], "--items", str(items_path), "--out", str(run_dir / name)]
        tee = f"{shlex.join([*command, *flags])} 2>&1 | tee {shlex.quote(str(run_dir / f'{name}.log'))}"
        step_start = time.time()
        code = subprocess.run(["bash", "-o", "pipefail", "-c", tee], cwd="/workspace").returncode
        outcome["steps"][name] = {"flags": flags, "exit_code": code, "seconds": round(time.time() - step_start, 1)}
        ftmeta.commit()
    outcome["function_seconds"] = round(time.time() - started, 1)
    (run_dir / "outcome.json").write_text(json.dumps(outcome, indent=1), encoding="utf-8")
    ftmeta.commit()
    return outcome


@app.local_entrypoint()
def main(label: str, items: str, steps: str = "eval=", check: str = "grounded") -> None:
    """--items takes one JSONL file or several joined by commas, scored together; --check names the check each step
    runs: grounded (run_eval.sh) or general (general_eval.py)."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if check not in CHECKS:
        raise SystemExit(f"--check {check!r} is none of {sorted(CHECKS)}")
    named = (step.split("=", 1) for step in steps.split(";") if step.strip())
    parsed = {name.strip(): shlex.split(flags) for name, flags in named}
    texts = (pathlib.Path(path).read_text(encoding="utf-8") for path in items.split(","))
    outcome = evaluate.remote(label, "".join(t if t.endswith("\n") else f"{t}\n" for t in texts), parsed, check)
    logger.info(json.dumps(outcome, indent=1))
