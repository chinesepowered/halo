"""Run the grounded offline-GRPO stage on Modal, on the eval's vLLM image and the SFT run's Halo image and Volumes
(modal_eval.py, modal_train.py). The White Circle scoring between sampling and training runs on the launching
machine (score_rollouts.py), not here.
  merge:  fold an SFT adapter on the ftmeta Volume into the base with Halo's streaming merge, on CPU
  sample: sample_grpo.py on one H200 against items uploaded with --items; rollouts land in runs/<label>
  train:  scripts/training/grpo/offline.py on offline-grpo-glimmer-grounded.yaml on one H200, this checkout's Halo,
          the rows uploaded with --data; checkpoints land in checkpoints/<label>
Each spawns its job and returns, so run it with `modal run --detach`: the job then outlives the launching process,
which a closed terminal would otherwise cancel. `status --call-id <id>` reports a spawned job's result once it is done.
  modal run --detach competition/grounded/modal_grpo.py::merge --adapter checkpoints/sft-v1b/checkpoint-<N> \\
      --output models/sft-v1b-merged    # the model_name_or_path offline-grpo-glimmer-grounded.yaml trains
  modal run --detach competition/grounded/modal_grpo.py::sample --label rollouts-v1 --items items_rl.jsonl \\
      --flags "--model /ftmeta/models/sft-v1b-merged --samples 8"
  modal run --detach competition/grounded/modal_grpo.py::train --label grpo-v1 --data grpo_train.jsonl \\
      [--overrides "--max_steps=10 --save_strategy=no"]
  modal run competition/grounded/modal_grpo.py::status --call-id fc-...
Logs and outputs stay on the ftmeta Volume (`modal volume get ftmeta <path> <dir>`): models/<name>.merge.log,
runs/<label>/ and checkpoints/<label>.launch.log beside checkpoints/<label>/. Every entrypoint but status takes
--dry-run, which logs the remote command and starts no container (`modal run` still registers the app's functions)."""

import json
import logging
import pathlib
import shlex
import subprocess
import time

import modal
import modal_eval
import modal_train

logger = logging.getLogger(__name__)

VOLUME_MOUNT = modal_train.VOLUME_MOUNT
RECIPE = "competition/grounded/offline-grpo-glimmer-grounded.yaml"

app = modal.App("ftmeta-grpo")
# The containers import this module, and so the two it reuses.
vllm_image = modal_eval.image.add_local_python_source("modal_eval", "modal_train")
halo_image = modal_train.image.add_local_python_source("modal_eval", "modal_train")
volumes = {"/cache": modal_eval.cache, VOLUME_MOUNT: modal_eval.ftmeta}

with halo_image.imports():
    import yaml


def _run_logged(command: list[str], log: pathlib.Path) -> int:
    """Run ``command`` from the checkout with its output teed to ``log``; returns its exit code."""
    log.parent.mkdir(parents=True, exist_ok=True)
    tee = f"{shlex.join(command)} 2>&1 | tee {shlex.quote(str(log))}"
    return subprocess.run(["bash", "-o", "pipefail", "-c", tee], cwd="/workspace").returncode


def _spawned(call: modal.FunctionCall, what: str) -> None:
    logger.info(
        "spawned %s: %s; modal run competition/grounded/modal_grpo.py::status --call-id %s",
        call.object_id,
        what,
        call.object_id,
    )


def _gpu() -> str:
    return subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip()


def merge_command(adapter: str, output: str) -> list[str]:
    return [
        "python",
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        f"{VOLUME_MOUNT}/{adapter}",
        "--output_dir",
        f"{VOLUME_MOUNT}/{output}",
        "--streaming",
    ]


def sample_command(label: str, flags: list[str]) -> list[str]:
    run_dir = f"{VOLUME_MOUNT}/runs/{label}"
    items, out = f"{run_dir}/items.jsonl", f"{run_dir}/grpo_rollouts.jsonl"
    return ["python3", "competition/grounded/sample_grpo.py", "--items", items, "--out", out, *flags]


def train_command(label: str, overrides: list[str]) -> list[str]:
    output_dir = f"{VOLUME_MOUNT}/checkpoints/{label}"
    return ["python", "scripts/training/grpo/offline.py", RECIPE, f"--output_dir={output_dir}", *overrides]


@app.function(image=halo_image, cpu=8, memory=32768, volumes=volumes, timeout=90 * 60)
def merge_adapter(adapter: str, output: str) -> dict:
    """Write the base with the SFT adapter folded in to ``output`` on the ftmeta Volume; the base comes from the
    halo-cache Volume's Hugging Face cache, at the revision the adapter records."""
    started = time.time()
    code = _run_logged(merge_command(adapter, output), pathlib.Path(VOLUME_MOUNT, f"{output}.merge.log"))
    modal_eval.ftmeta.commit()
    return {"exit_code": code, "seconds": round(time.time() - started, 1), "output": f"{VOLUME_MOUNT}/{output}"}


@app.function(image=vllm_image, gpu="H200", cpu=8, memory=65536, volumes=volumes, timeout=2 * 3600)
def sample_rollouts(label: str, items: str, flags: list[str]) -> dict:
    """Write ``items`` (JSONL text) to runs/<label> and run sample_grpo.py there; returns the exit code, seconds, GPU."""
    started = time.time()
    run_dir = pathlib.Path(VOLUME_MOUNT, "runs", label)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "items.jsonl").write_text(items, encoding="utf-8")
    code = _run_logged(sample_command(label, flags), run_dir / "sample.log")
    modal_eval.ftmeta.commit()
    return {"exit_code": code, "seconds": round(time.time() - started, 1), "gpu": _gpu(), "run_dir": str(run_dir)}


@app.function(image=halo_image, gpu="H200", cpu=8, memory=65536, volumes=volumes, timeout=8 * 3600)
def train_grpo(label: str, data: bytes, overrides: list[str]) -> dict:
    """Write ``data`` to the recipe's dataset path on the ftmeta Volume, then run offline GRPO with the output under
    checkpoints/<label>; returns the exit code, seconds, GPU and command."""
    started = time.time()
    (dataset,) = yaml.safe_load((pathlib.Path("/workspace") / RECIPE).read_text(encoding="utf-8"))["dataset"]
    pathlib.Path(dataset).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(dataset).write_bytes(data)
    command = train_command(label, overrides)
    # Beside the output directory: Halo refuses to train into a directory that already holds a file.
    code = _run_logged(command, pathlib.Path(VOLUME_MOUNT, "checkpoints", f"{label}.launch.log"))
    modal_eval.ftmeta.commit()
    return {
        "exit_code": code,
        "seconds": round(time.time() - started, 1),
        "gpu": _gpu(),
        "command": shlex.join(command),
    }


@app.local_entrypoint()
def merge(adapter: str, output: str, dry_run: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if dry_run:
        logger.info("would run on CPU: %s", shlex.join(merge_command(adapter, output)))
        return
    _spawned(merge_adapter.spawn(adapter, output), f"merging into {output}")


@app.local_entrypoint()
def sample(label: str, items: str, flags: str = "", dry_run: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    text = pathlib.Path(items).read_text(encoding="utf-8")
    if dry_run:
        rows = sum(1 for line in text.splitlines() if line.strip())
        logger.info(
            "would upload %d items, then run on H200: %s", rows, shlex.join(sample_command(label, shlex.split(flags)))
        )
        return
    _spawned(sample_rollouts.spawn(label, text, shlex.split(flags)), f"sampling into runs/{label}")


@app.local_entrypoint()
def train(label: str, data: str, overrides: str = "", dry_run: bool = False) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    payload = pathlib.Path(data).read_bytes()
    if dry_run:
        rows = payload.count(b"\n")
        command = shlex.join(train_command(label, shlex.split(overrides)))
        logger.info("would upload %d rows (%.1f MB), then run on H200: %s", rows, len(payload) / 1e6, command)
        return
    _spawned(train_grpo.spawn(label, payload, shlex.split(overrides)), f"training into checkpoints/{label}")


@app.local_entrypoint()
def status(call_id: str) -> None:
    """Log a spawned job's result (its exit code, seconds and paths), or that it is still running."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        result = modal.FunctionCall.from_id(call_id).get(timeout=0)
    except modal.exception.OutputExpiredError:
        logger.info("%s finished long ago and its result expired; its log is on the ftmeta Volume", call_id)
        return
    except (TimeoutError, modal.exception.TimeoutError):
        logger.info("%s is still running", call_id)
        return
    logger.info(json.dumps(result, indent=1))
