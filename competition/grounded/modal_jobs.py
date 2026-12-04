"""Run one hf_runs.py job on a Modal GPU as HF Jobs would run it: the job's command (the bootstrap that fetches the tree
and inputs from the runs dataset, then hf_job.py, which uploads the results there) in the job's image, with the token
only as the call's secret, which hf_job.py drops before any step runs. Weights cache on the halo-cache Volume.
hf_runs.launch starts it for a launcher's --backend modal, on the active Modal profile:
  modal run --detach competition/grounded/modal_jobs.py --job-file <job.json>
The job file holds label, image, command, env, gpu, timeout_seconds and secret_env, the variable of this process
that holds the token. Watch with `modal app logs <app id>`; fetch with hf_runs.py fetch."""

import json
import logging
import os
import pathlib
import subprocess
import sys

import modal
from images import HALO_IMAGE, VLLM_IMAGE, VLLM_NIGHTLY_IMAGE

logger = logging.getLogger(__name__)

app = modal.App("grounded-jobs")
cache = modal.Volume.from_name("halo-cache", create_if_missing=True, version=2)


def _image(ref: str) -> modal.Image:
    """``ref`` as Modal runs it: a ``python`` on PATH, through which Modal reads the Python version, and Modal's
    dependencies appended to sys.path by a .pth file, since the vLLM image's own sitecustomize shadows Modal's."""
    return (
        modal.Image.from_registry(ref)
        .entrypoint([])
        .run_commands(
            'command -v python >/dev/null || ln -s "$(command -v python3)" /usr/local/bin/python',
            'echo /__modal/deps > "$(python3 -c \'import sysconfig; print(sysconfig.get_paths()["purelib"])\')/modal_deps.pth"',
        )
        .env({"HF_HOME": "/cache/hf"})
        .add_local_python_source("images")
    )


def _run(command: list[str], env: dict[str, str]) -> int:
    """Run ``command`` with ``env`` over the container's environment; returns its exit code."""
    return subprocess.run(command, env={**os.environ, **env}, check=False).returncode


@app.function(image=_image(VLLM_IMAGE), gpu="H200", cpu=8, memory=65536, volumes={"/cache": cache}, timeout=3600)
def run_vllm(command: list[str], env: dict[str, str]) -> int:
    """A job in the vLLM image; the launch sets its GPU, timeout and secret."""
    return _run(command, env)


@app.function(
    image=_image(VLLM_NIGHTLY_IMAGE), gpu="H200", cpu=8, memory=65536, volumes={"/cache": cache}, timeout=3600
)
def run_vllm_nightly(command: list[str], env: dict[str, str]) -> int:
    """A job in vLLM's nightly image; the launch sets its GPU, timeout and secret."""
    return _run(command, env)


@app.function(image=_image(HALO_IMAGE), gpu="H200", cpu=8, memory=65536, volumes={"/cache": cache}, timeout=3600)
def run_halo(command: list[str], env: dict[str, str]) -> int:
    """A job in the Halo training image; the launch sets its GPU, timeout and secret."""
    return _run(command, env)


RUNNERS = {VLLM_IMAGE: run_vllm, VLLM_NIGHTLY_IMAGE: run_vllm_nightly, HALO_IMAGE: run_halo}


@app.local_entrypoint()
def main(job_file: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    job = json.loads(pathlib.Path(job_file).read_text(encoding="utf-8"))
    if job["image"] not in RUNNERS:
        raise SystemExit(f"no Modal runner for {job['image']}; add one beside those of RUNNERS")
    secret = modal.Secret.from_dict({"HF_TOKEN": os.environ[job["secret_env"]]})
    runner = RUNNERS[job["image"]].with_options(gpu=job["gpu"], timeout=job["timeout_seconds"], secrets=[secret])
    call = runner.spawn(job["command"], job["env"])
    logger.info("%s: Modal call %s on %s in %s", job["label"], call.object_id, job["gpu"], job["image"])
