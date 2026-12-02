"""Run one reference-kit CPU row (tokenization or data-processing) on a 16-core Modal container: base vs our checkout.

The kit's own `compare.py run` and `report`, on the stock Halo 1.3.0 image, from a copy of the given checkout (which
must hold the base commit). The container writes result.json, the report and the run's output tail to the
`halo-results` volume under <row>/<label>/, so a run launched with --detach survives the local client; the local
entrypoint also copies them next to --out when it is still attached at the end.

Usage (from this directory):
  modal run --detach cpu_row.py --row qwen3-4b-tokenization-cpu16 --checkout <halo checkout> --out <dir> \
      --label <name> [--env HALO_TOKENIZER_BACKEND=gigatoken] [--gpu RTX-PRO-6000]
--gpu attaches an idle GPU of the type the manifest names: a CPU row's run.hardware gives the measuring machine's GPU.
  modal volume get halo-results <row>/<label> <local dir>      # fetch a detached run's files later
"""

import io
import json
import os
import pathlib
import shutil
import subprocess
import tarfile

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BASE_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"

app = modal.App("halo-cpu-row")
image = modal.Image.from_registry(HALO_IMAGE).entrypoint([]).env({"HALO_IN_CONTAINER": "1"})
results = modal.Volume.from_name("halo-results", create_if_missing=True, version=2)


@app.function(image=image, cpu=(16.0, 16.0), memory=32768, timeout=30 * 60, volumes={"/results": results})
def run_row(checkout_tar: bytes, row: str, base: str, extra_env: dict[str, str], label: str) -> dict:
    src = pathlib.Path("/tmp/halo")
    with tarfile.open(fileobj=io.BytesIO(checkout_tar)) as tar:
        tar.extractall(src, filter="data")
    subprocess.run(["git", "config", "--global", "--add", "safe.directory", "*"], check=True)
    subprocess.run(["git", "worktree", "prune"], cwd=src, check=False)
    root = pathlib.Path("/tmp/ref")
    # The kit hands the driver's environment to both sides' launches; the base ignores a variable it does not read.
    env = {**os.environ, "PYTHONPATH": str(src), **extra_env}
    kit = ["python", "scripts/benchmarks/reference/compare.py"]
    run = subprocess.run([*kit, "run", row, "--base", base, "--root", str(root)], cwd=src, env=env, capture_output=True, text=True)
    report = subprocess.run([*kit, "report", str(root / "results" / row)], cwd=src, env=env, capture_output=True, text=True)
    result = root / "results" / row / "result.json"
    # Each launch's own log line naming its tokenizer backend, the evidence of which backend each side ran.
    backends = [
        f"{log.parent.relative_to(root)}: "
        + (" | ".join(line.strip() for line in log.read_text(errors="replace").splitlines() if "backend" in line.lower())
           or "no backend line: the row config's tokenizer_backend")
        for log in sorted(root.glob("**/launch.log"))
    ]
    outcome = {
        "run_returncode": run.returncode,
        "run_output_tail": (run.stdout + run.stderr)[-8000:],
        "launch_backends": "\n".join(backends) + "\n",
        "report": report.stdout + report.stderr,
        "result_json": result.read_text() if result.exists() else None,
        "cpu_count": os.cpu_count(),
        "affinity": len(os.sched_getaffinity(0)),
        "extra_env": extra_env,
        "gpu": subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True
        ).stdout.strip() if shutil.which("nvidia-smi") else None,
    }
    saved = pathlib.Path("/results") / row / label
    saved.mkdir(parents=True, exist_ok=True)
    (saved / "run_output_tail.txt").write_text(outcome["run_output_tail"])
    (saved / "report.txt").write_text(outcome["report"])
    (saved / "launch_backends.txt").write_text(outcome["launch_backends"])
    if outcome["result_json"]:
        (saved / "result.json").write_text(outcome["result_json"])
    (saved / "meta.json").write_text(json.dumps({k: outcome[k] for k in ("run_returncode", "cpu_count", "affinity", "extra_env", "gpu")}))
    results.commit()
    return outcome


@app.local_entrypoint()
def main(row: str, checkout: str, out: str, label: str, base: str = BASE_COMMIT, env: str = "", gpu: str = "") -> None:
    if not (pathlib.Path(checkout) / ".git").is_dir():
        # A worktree's .git is a file naming a directory on this host, which the container cannot read.
        raise SystemExit(f"{checkout} is not a full clone: the kit resolves the base commit with git")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(checkout, arcname=".", filter=lambda info: None if "__pycache__" in info.name else info)
    print(f"shipping checkout: {len(buffer.getvalue()) / 1e6:.1f} MB")
    extra_env = dict(item.split("=", 1) for item in env.split(",") if item)
    print(f"extra env for both sides: {extra_env}; results volume path: {row}/{label}")
    function = run_row.with_options(gpu=gpu) if gpu else run_row
    result = function.remote(buffer.getvalue(), row, base, extra_env, label)
    out_dir = pathlib.Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_output_tail.txt").write_text(result["run_output_tail"])
    (out_dir / "report.txt").write_text(result["report"])
    (out_dir / "launch_backends.txt").write_text(result["launch_backends"])
    if result["result_json"]:
        (out_dir / "result.json").write_text(result["result_json"])
    meta = {k: result[k] for k in ("run_returncode", "cpu_count", "affinity", "extra_env", "gpu")}
    (out_dir / "meta.json").write_text(json.dumps(meta))
    print(json.dumps(meta))
    print(result["report"][-4000:])
