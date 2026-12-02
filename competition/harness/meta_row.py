"""The opt-meta measurement: the reference kit's tokenization mode on Muse-Glimmer-30B's tokenizer, base against ours.
--model, --revision and --overrides measure any tokenizer and config the same way, for example the base with
`--tokenizer_backend=gigatoken` against ours with it.

Meta's models have no reference row, so this runs the kit's own `preparation.py tokenization` (which both commits
hold) the way `compare.py run` runs a row: one container, 16 workers on 16 pinned CPUs, a cold cache per launch, one
discarded warm-up launch per side, then `--repeats` interleaved launches per side. Every launch's content digest must
match across both sides. The base and head trees ship without .git; the tokenizer files are downloaded at a pinned
revision and the FineWeb-Edu sample is fetched by the kit. Results go to the `halo-results` volume under
meta/<label>/ (result.json, report.txt).

Usage (from this directory):
  modal run --detach meta_row.py --base-tree <dir at the base commit> --head-tree <dir> --label <name> [--gpu RTX-PRO-6000] \
      [--model <hub id> --revision <sha>] [--overrides --tokenizer_backend=gigatoken] [--env K=V,K=V]
"""

import io
import json
import os
import pathlib
import shutil
import statistics
import subprocess
import tarfile

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BASE_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
CONFIG = "scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml"

app = modal.App("halo-meta-row")
image = modal.Image.from_registry(HALO_IMAGE).entrypoint([]).env({"HALO_IN_CONTAINER": "1"})
results = modal.Volume.from_name("halo-results", create_if_missing=True, version=2)


def _launch(tree: pathlib.Path, root: pathlib.Path, name: str, extra_env: dict[str, str], overrides: list[str]) -> dict:
    run = root / "launches" / name
    shutil.rmtree(run, ignore_errors=True)
    for sub in ("cache", "home", "tmp"):
        (run / sub).mkdir(parents=True)
    env = {
        **os.environ,
        **extra_env,
        "PYTHONPATH": str(tree),
        "HF_DATASETS_CACHE": str(run / "cache"),
        "HOME": str(run / "home"),
        "XDG_CACHE_HOME": str(run / "home" / ".cache"),
        "TMPDIR": str(run / "tmp"),
        "REF_OUT": str(run / "result.json"),
        "HALO_DATASET_NUM_PROC": "16",
        "HF_HUB_OFFLINE": "1",
    }
    # Its own copy of the sample, as the kit gives each launch.
    shutil.copy(root / "sample.parquet", run / "sample.parquet")
    command = [
        "python", "scripts/benchmarks/reference/preparation.py", "tokenization", CONFIG,
        f"--input={run / 'sample.parquet'}", f"--output={run / 'out' / 'prepared'}", f"--model_name_or_path={root / 'model'}",
        *overrides,
    ]
    done = subprocess.run(command, cwd=tree, env=env, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{name} failed:\n{(done.stdout + done.stderr)[-4000:]}")
    # The launch's own log line naming its tokenizer backend, the evidence of which backend each side ran.
    backend = [line.strip() for line in (done.stdout + done.stderr).splitlines() if "backend" in line.lower()]
    return json.loads((run / "result.json").read_text()) | {"backend_log": backend}


@app.function(image=image, cpu=(16.0, 16.0), memory=32768, timeout=30 * 60, volumes={"/results": results})
def measure(
    base_tar: bytes, head_tar: bytes, extra_env: dict[str, str], repeats: int, label: str, model: str, revision: str,
    overrides: list[str], head_commit: str,
) -> str:
    from huggingface_hub import snapshot_download

    root = pathlib.Path("/tmp/meta-root")
    trees = {}
    for side, blob in (("base", base_tar), ("head", head_tar)):
        trees[side] = pathlib.Path("/tmp/trees") / side
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            tar.extractall(trees[side], filter="data")
    snapshot_download(model, revision=revision, local_dir=root / "model", allow_patterns=["tokenizer*", "*.json", "*.jinja", "*.model", "*.tiktoken"])
    subprocess.run(
        ["python", "scripts/benchmarks/reference/preparation.py", "fetch", str(root / "sample.parquet")],
        cwd=trees["base"], env={**os.environ, "PYTHONPATH": str(trees["base"])}, check=True, capture_output=True,
    )
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip() if shutil.which("nvidia-smi") else None
    launches = {"base": [], "head": []}
    order = [("base", "warm-up"), ("head", "warm-up")] + [(side, i) for i in range(repeats) for side in ("base", "head")]
    for side, index in order:
        result = _launch(trees[side], root, f"{side}-{index}", extra_env, overrides)
        record = {key: result[key] for key in ("tokens_per_second", "tokenize_s", "load_s", "total_tokens", "content_sha256", "workers", "cpus_pinned", "tokenizer_sha256", "backend_log")}
        print(json.dumps({"side": side, "index": index, **{k: record[k] for k in ("tokens_per_second", "tokenize_s", "content_sha256")}}), flush=True)
        if index != "warm-up":
            launches[side].append(record)
    digests = {record["content_sha256"] for side in launches for record in launches[side]}
    tokenizers = {record["tokenizer_sha256"] for side in launches for record in launches[side]}
    base_rate = statistics.median(r["tokens_per_second"] for r in launches["base"])
    head_rate = statistics.median(r["tokens_per_second"] for r in launches["head"])
    summary = {
        "model": model, "revision": revision, "base_commit": BASE_COMMIT, "head_commit": head_commit, "repeats": repeats, "gpu": gpu,
        "cpu_count": os.cpu_count(), "affinity": len(os.sched_getaffinity(0)),
        "extra_env": extra_env, "overrides": overrides, "base_rate": base_rate, "head_rate": head_rate, "speedup": head_rate / base_rate,
        "digests_identical": len(digests) == 1, "tokenizer_identical": len(tokenizers) == 1, "launches": launches,
    }
    report = (
        f"tokenization: {model}@{revision[:12]} {' '.join(overrides)}, base {BASE_COMMIT[:12]}, head {head_commit[:12]}, {repeats} interleaved repeats per side\n"
        f"base {base_rate:,.1f} text-tokens/s, head {head_rate:,.1f} text-tokens/s, speedup {head_rate / base_rate:.3f}; "
        f"one content digest across every launch: {len(digests) == 1}; one tokenizer sha256: {len(tokenizers) == 1}; gpu: {gpu}\n"
    )
    saved = pathlib.Path("/results/meta") / label
    saved.mkdir(parents=True, exist_ok=True)
    (saved / "result.json").write_text(json.dumps(summary, indent=1))
    (saved / "report.txt").write_text(report)
    results.commit()
    return report


def _tar(path: str) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(path, arcname=".", filter=lambda info: None if "__pycache__" in info.name or info.name.startswith("./.git") else info)
    return buffer.getvalue()


@app.local_entrypoint()
def main(base_tree: str, head_tree: str, label: str, repeats: int = 3, gpu: str = "",
         env: str = "HALO_TOKENIZER_BACKEND=gigatoken", model: str = MODEL, revision: str = REVISION, overrides: str = "") -> None:
    extra_env = dict(item.split("=", 1) for item in env.split(",") if item)
    override_list = overrides.split()
    head_commit = subprocess.run(["git", "-C", head_tree, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if subprocess.run(["git", "-C", head_tree, "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip():
        head_commit += "-dirty"
    function = measure.with_options(gpu=gpu) if gpu else measure
    print(f"volume path: meta/{label}; model {model}@{revision[:12]}; overrides {override_list}; env {extra_env}; gpu {gpu or 'none'}")
    print(function.remote(_tar(base_tree), _tar(head_tree), extra_env, repeats, label, model, revision, override_list, head_commit))
