"""One grounded-eval job on one Modal H200: a branch's competition/grounded/run_eval.sh steps in order, each followed
by its eval_report.py step, in the vLLM image that serves the model. The branch's code (a git archive) and the items
files are mounted at /workspace; the publish account's HF token reaches the container only as the call's secret, so
eval.py can fetch the private adapters and dataset files. Each step's output, log and summary land on the ftmeta
Volume under runs/gpu-dec9/<label>/, with meta.json (step seconds, GPU, image, adapter revisions, items sha256).
  GPU_DEC9_SRC=<archive dir> GPU_DEC9_ITEMS=<items dir> GPU_DEC9_IMAGE=<image ref> \
      modal run --detach gpu_dec9_eval.py --plan <plan.json>
A plan holds label, timeout_seconds, steps [{name, command, env, continue_on_error}] (command parts may name {out}),
and record_models, the hub repos whose current revision the job records."""

import hashlib
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import time

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
IMAGE_REF = os.environ.get("GPU_DEC9_IMAGE", VLLM_IMAGE)
SRC = pathlib.Path(os.environ.get("GPU_DEC9_SRC", "/nonexistent-src"))
ITEMS = pathlib.Path(os.environ.get("GPU_DEC9_ITEMS", "/nonexistent-items"))
# A file holding a Hugging Face token that can read the private adapters; the token goes to the job as a secret.
TOKEN_FILE = pathlib.Path(os.environ.get("GPU_DEC9_TOKEN_FILE", "/nonexistent-token-file"))
OUT = pathlib.Path("/tmp/run/out")
RESULTS = pathlib.Path("/results/runs/gpu-dec9")

app = modal.App("gpu-dec9-eval")
cache = modal.Volume.from_name("halo-cache", create_if_missing=True, version=2)
results = modal.Volume.from_name("ftmeta", create_if_missing=True, version=2)

# As competition/grounded/modal_jobs.py builds a serving image: a `python` on PATH and Modal's dependencies appended to
# sys.path by a .pth file, since the vLLM image's own sitecustomize shadows Modal's.
image = (
    modal.Image.from_registry(IMAGE_REF)
    .entrypoint([])
    .run_commands(
        'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
        'echo /__modal/deps > "$(python3 -c \'import sysconfig; print(sysconfig.get_paths()["purelib"])\')/modal_deps.pth"',
    )
    .env({"HF_HOME": "/cache/hf"})
    .add_local_dir(SRC / "competition/grounded", "/workspace/competition/grounded", ignore=["__pycache__", "test_*.py"])
    .add_local_dir(SRC / "jinja-templates", "/workspace/jinja-templates")
    .add_local_dir(ITEMS, "/workspace/items")
)


def _sync(label: str) -> None:
    destination = RESULTS / label
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(OUT, destination, dirs_exist_ok=True)
    results.commit()


def _run_step(step: dict) -> int:
    command = [part.replace("{out}", str(OUT)) for part in step["command"]]
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", **step.get("env", {})}
    print(f"[gpu-dec9] {step['name']}: {shlex.join(command)}", flush=True)
    with (OUT / f"{step['name']}.log").open("w") as log:
        process = subprocess.Popen(
            command, cwd="/workspace", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            errors="replace",
        )
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        return process.wait()


@app.function(
    image=image, gpu="H200", cpu=8, memory=65536, volumes={"/cache": cache, "/results": results}, timeout=3600,
    scaledown_window=2,
)
def run_job(plan: dict) -> dict:
    from huggingface_hub import HfApi  # noqa: PLC0415  (only the container has it)

    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
    api = HfApi()
    meta = {
        "label": plan["label"],
        "image": IMAGE_REF,
        "gpu": gpu,
        "items_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(pathlib.Path("/workspace/items").glob("*.jsonl"))
        },
        "model_revisions": {repo: api.model_info(repo).sha for repo in plan.get("record_models", [])},
        "steps": [],
    }
    failed = False
    for step in plan["steps"]:
        step_start = time.time()
        code = _run_step(step)
        meta["steps"].append(
            {"name": step["name"], "command": shlex.join(step["command"]), "exit_code": code,
             "seconds": round(time.time() - step_start, 1)}
        )
        meta["seconds"] = round(time.time() - started, 1)
        (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
        _sync(plan["label"])
        if code and not step.get("continue_on_error"):
            failed = True
            break
    meta["failed"] = failed
    meta["seconds"] = round(time.time() - started, 1)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    _sync(plan["label"])
    return meta


@app.local_entrypoint()
def main(plan: str) -> None:
    spec = json.loads(pathlib.Path(plan).read_text(encoding="utf-8"))
    secret = modal.Secret.from_dict({"HF_TOKEN": TOKEN_FILE.read_text(encoding="utf-8").strip()})
    runner = run_job.with_options(timeout=spec["timeout_seconds"], secrets=[secret])
    call = runner.spawn(spec)
    print(f"[gpu-dec9] {spec['label']}: Modal call {call.object_id} on H200 in {IMAGE_REF}", flush=True)
    print(json.dumps(call.get(), indent=1), flush=True)
