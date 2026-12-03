"""Train the grounded LoRA SFT recipe on one Modal H200 with the stock Halo image, running this checkout's Halo.

The checkout is mounted over the image's /workspace and put first on PYTHONPATH, so the run uses Halo at this branch,
not the image's 1.3.0. The base weights come from the Hugging Face cache on the halo-cache Volume. --data uploads the
SFT rows to the path the recipe's dataset names on the ftmeta Volume; the adapter checkpoints land there under
checkpoints/<label> and the launch log beside them, fetched with `modal volume get ftmeta checkpoints/<label> <dir>`.
  modal run --detach competition/grounded/modal_train.py --data sft_train.jsonl --label grounded-v1 \
      [--overrides "--max_steps=20 --save_steps=20"]
"""

import logging
import pathlib
import shlex
import subprocess
import time

import modal

logger = logging.getLogger(__name__)

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# The checkout root on the launching machine; in the container this module sits at /root, and the checkout's
# files are already mounted under /workspace.
ROOT = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path("/workspace")
RECIPE = "competition/grounded/sft-glimmer-grounded-lora.yaml"
VOLUME_MOUNT = "/ftmeta"

app = modal.App("ftmeta-train")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/cache/hf",
            "HF_DATASETS_CACHE": f"{VOLUME_MOUNT}/hf-datasets",
            "HALO_DATA_ROOT": f"{VOLUME_MOUNT}/halo",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(ROOT, "/workspace", ignore=[".git", "**/__pycache__", "**/.ruff_cache", "**/*.log"])
)
cache = modal.Volume.from_name("halo-cache", create_if_missing=True, version=2)
ftmeta = modal.Volume.from_name("ftmeta", create_if_missing=True, version=2)

with image.imports():
    import yaml


@app.function(
    image=image,
    gpu="H200",
    cpu=8,
    memory=65536,
    volumes={"/cache": cache, VOLUME_MOUNT: ftmeta},
    timeout=12 * 3600,
)
def train(label: str, data: bytes | None, overrides: list[str]) -> dict:
    """Write ``data`` to the recipe's dataset path on the ftmeta Volume, then run scripts/training/sft.py on the
    recipe with the output under checkpoints/<label> and ``overrides`` appended; returns the exit code and seconds."""
    started = time.time()
    for source in yaml.safe_load((pathlib.Path("/workspace") / RECIPE).read_text())["dataset"]:
        if not source.startswith(f"{VOLUME_MOUNT}/"):
            continue
        if data is None:
            raise ValueError(f"the recipe reads {source} from the ftmeta Volume: pass --data <sft_train.jsonl>")
        pathlib.Path(source).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(source).write_bytes(data)
    output_dir = pathlib.Path(VOLUME_MOUNT) / "checkpoints" / label
    # The log sits beside the output directory: Halo refuses to train into a directory that already holds a file.
    log = output_dir.with_name(f"{label}.launch.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    command = ["python", "scripts/training/sft.py", RECIPE, f"--output_dir={output_dir}", *overrides]
    tee = f"{shlex.join(command)} 2>&1 | tee {shlex.quote(str(log))}"
    code = subprocess.run(["bash", "-o", "pipefail", "-c", f"nvidia-smi -L && {tee}"], cwd="/workspace").returncode
    ftmeta.commit()
    return {"exit_code": code, "seconds": round(time.time() - started, 1), "output_dir": str(output_dir)}


@app.local_entrypoint()
def main(label: str, data: str = "", overrides: str = "") -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    payload = pathlib.Path(data).read_bytes() if data else None
    # Spawned, not awaited: with `modal run --detach` the run outlives this client, which a closed terminal or a
    # killed process would otherwise cancel with it.
    call = train.spawn(label, payload, shlex.split(overrides))
    logger.info("spawned %s: training into checkpoints/%s", call.object_id, label)
