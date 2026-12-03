"""The job side of hf_runs.py, run inside an HF Jobs container from the extracted tree: keep the token for the runs
dataset only, fetch the run's inputs, run its steps in order with each one's output teed to <step>.log, then upload
what the run wrote, its logs, a GPU memory trace and meta.json to runs/<label>/, after a failed step too. No step
sees the token, so a step's model downloads are anonymous.

RUN_SPEC (JSON): repo, tree, root and label; inputs {name: dataset file} and input_dirs {name: dataset directory},
fetched into {in}/<name>; place {absolute path: input name}, copies made before the steps; steps [{name, command,
env, continue_on_error}], whose command parts may name {in} and {out}; adapter_from, a training output directory
whose newest checkpoint is uploaded as adapter/ and whose older checkpoints are not uploaded."""

import json
import logging
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import threading
import time

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

logger = logging.getLogger(__name__)

IN = pathlib.Path("/tmp/run/in")
OUT = pathlib.Path("/tmp/run/out")
GPU_QUERY = ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"]


def expand(part: str) -> str:
    """A command part with {in} and {out} replaced by the run's input and output directories."""
    return part.replace("{in}", str(IN)).replace("{out}", str(OUT))


def newest_checkpoint(output_dir: pathlib.Path) -> pathlib.Path | None:
    """The checkpoint-<step> directory with the highest step, or None when there is none."""
    checkpoints = [path for path in output_dir.glob("checkpoint-*") if path.name.split("-")[-1].isdigit()]
    return max(checkpoints, key=lambda path: int(path.name.split("-")[-1]), default=None)


def keep_newest_checkpoint(output_dir: pathlib.Path, adapter: pathlib.Path) -> str | None:
    """Move the newest checkpoint of ``output_dir`` to ``adapter`` and delete the older ones; returns its name."""
    newest = newest_checkpoint(output_dir)
    if newest is None:
        return None
    for path in output_dir.glob("checkpoint-*"):
        if path != newest:
            shutil.rmtree(path)
    shutil.move(newest, adapter)
    return newest.name


def _sample_gpu(trace: pathlib.Path, stop: threading.Event) -> None:
    """Append one memory and utilization row per GPU to ``trace`` every 10 s until ``stop`` is set."""
    with trace.open("w") as handle:
        handle.write("seconds,gpu,memory_used_mib,utilization_pct\n")
        start = time.time()
        while not stop.wait(10):
            done = subprocess.run(GPU_QUERY, capture_output=True, text=True)
            for gpu, row in enumerate(done.stdout.strip().splitlines()):
                handle.write(f"{time.time() - start:.0f},{gpu},{row.replace(' ', '')}\n")
            handle.flush()


def _run_step(step: dict, root: pathlib.Path, env: dict[str, str]) -> int:
    """Run one step from ``root``, its output teed to the job log and <out>/<name>.log; returns its exit code."""
    command = [expand(part) for part in step["command"]]
    logger.info("[hf_job] %s: %s", step["name"], shlex.join(command))
    with (OUT / f"{step['name']}.log").open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=root,
            env={**env, **{key: expand(value) for key, value in step.get("env", {}).items()}},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        return process.wait()


def _fetch_inputs(api: HfApi, spec: dict) -> None:
    repo = spec["repo"]
    for name, path in spec.get("inputs", {}).items():
        shutil.copy(hf_hub_download(repo, path, repo_type="dataset", token=api.token), IN / name)
    for name, directory in spec.get("input_dirs", {}).items():
        local = snapshot_download(repo, repo_type="dataset", allow_patterns=[f"{directory}/*"], token=api.token)
        shutil.copytree(pathlib.Path(local) / directory, IN / name)
    for target, name in spec.get("place", {}).items():
        pathlib.Path(target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(IN / name, target)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    spec = json.loads(os.environ.pop("RUN_SPEC"))
    api = HfApi(token=os.environ.pop("HF_TOKEN"))
    root = pathlib.Path(spec["root"])
    # The image's own environment (the vLLM image's PYTHONPATH carries its patches); a step adds to it.
    env = dict(os.environ)
    IN.mkdir(parents=True)
    OUT.mkdir(parents=True)
    gpu = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()
    meta = {"label": spec["label"], "tree": spec["tree"], "gpu": gpu, "steps": []}
    stop = threading.Event()
    sampler = threading.Thread(target=_sample_gpu, args=(OUT / "gpu_trace.csv", stop), daemon=True)
    started = time.time()
    failed = True
    try:
        _fetch_inputs(api, spec)
        sampler.start()
        for step in spec["steps"]:
            step_start = time.time()
            code = _run_step(step, root, env)
            meta["steps"].append({"name": step["name"], "exit_code": code, "seconds": round(time.time() - step_start)})
            if code and not step.get("continue_on_error"):
                break
        failed = any(
            result["exit_code"] and not step.get("continue_on_error")
            for result, step in zip(meta["steps"], spec["steps"], strict=False)
        )
    except Exception as error:
        meta["error"] = repr(error)
        raise
    finally:
        stop.set()
        if spec.get("adapter_from"):
            meta["adapter"] = keep_newest_checkpoint(pathlib.Path(expand(spec["adapter_from"])), OUT / "adapter")
        meta["seconds"] = round(time.time() - started)
        meta["failed"] = failed
        (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
        api.upload_folder(
            repo_id=spec["repo"], repo_type="dataset", folder_path=str(OUT), path_in_repo=f"runs/{spec['label']}"
        )
        logger.info("[hf_job] uploaded runs/%s: %s", spec["label"], json.dumps(meta))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
