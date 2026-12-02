"""Run one reference-kit row on a HuggingFace Jobs host (native, not sandboxed): base vs our checkout, as cpu_row.py does
on Modal. The checkout (a clean full clone: the kit resolves the base commit with git) is uploaded once per commit to a
private dataset repo; each job downloads it, runs the kit's `compare.py run` and `report` on the public Halo image, and
uploads result.json, the report, the run's output tail, each launch's backend line and meta.json to
results/<row>/<label>/.

Usage (HF_TOKEN in the environment, from a token with write access and Jobs credits):
  python hf_row.py launch --label <name> --checkout <full clone> --rows <row>[,<row>...] [--flavor rtx-pro-6000]
      [--env HALO_TOKENIZER_BACKEND=gigatoken]
  python hf_row.py fetch --label <name> --rows <row>[,...] --out-prefix <dir prefix>   # files into <prefix>_<row>/
  python hf_row.py status --label <name>          # every job launched under the label, this script's or hf_pairs.py's
"""

import argparse
import io
import json
import os
import pathlib
import re
import subprocess
import tarfile

from huggingface_hub import HfApi, hf_hub_download

REPO = "halo-kit-runs"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BASE_COMMIT = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
FILES = ("result.json", "report.txt", "run_output_tail.txt", "launch_backends.txt", "meta.json")

# Prepended to every job script. A job's container sees every CPU of a shared host, and the kit pins the first 16 it
# may use, so jobs that share a host would share CPUs 0-15. Each job holds itself to its own block of 16 physical
# cores (one hardware thread each), idle when chosen, and reports how much CPU time anything else used on them.
PIN = r'''
import os, pathlib, time

def _jiffies():
    rows = {}
    for line in pathlib.Path("/proc/stat").read_text().splitlines():
        name, *values = line.split()
        if name.startswith("cpu") and name[3:].isdigit():
            values = list(map(int, values))
            rows[int(name[3:])] = (sum(values) - values[3] - values[4], sum(values))
    return rows

def _siblings(cpu):
    text = pathlib.Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
    cpus = set()
    for part in text.split(","):
        low, _, high = part.partition("-")
        cpus.update(range(int(low), int(high or low) + 1))
    return cpus

def _our_cpu_seconds():
    times = os.times()
    return times.user + times.system + times.children_user + times.children_system

def core_blocks(size=16):
    """This process's CPUs as blocks of ``size`` physical cores, one hardware thread each, in CPU order."""
    firsts = [cpu for cpu in sorted(os.sched_getaffinity(0)) if min(_siblings(cpu)) == cpu]
    return [firsts[i:i + size] for i in range(0, len(firsts) - size + 1, size)]

def pin_idle_block(block, size=16, rounds=10):
    """Hold this process and everything it starts to one hardware thread on each of ``size`` physical cores whose
    threads were all under 5% busy over 3 s, trying blocks of cores from ``block`` on; return what a report needs.
    A process its parent already held to one block keeps that block."""
    blocks = core_blocks(size)
    for attempt in range(rounds):
        before = _jiffies(); time.sleep(3); after = _jiffies()
        busy = {cpu: (after[cpu][0] - before[cpu][0]) / max(1, after[cpu][1] - before[cpu][1]) for cpu in after}
        order = [blocks[(block + i) % len(blocks)] for i in range(len(blocks))]
        load = [max(busy[thread] for cpu in cpus for thread in _siblings(cpu)) for cpus in order]
        if min(load) < 0.05 or attempt == rounds - 1:
            chosen = order[load.index(min(load))]
            os.sched_setaffinity(0, chosen)
            threads = sorted({thread for cpu in chosen for thread in _siblings(cpu)})
            return {"cpus": chosen, "threads": threads, "busiest_thread_when_chosen": round(min(load), 3),
                    "attempts": attempt + 1, "start": _jiffies(), "began": time.time(), "ours": _our_cpu_seconds()}
        time.sleep(20)

def pin_report(pin):
    """CPU seconds this job used and CPU seconds anything else used on its cores' threads since ``pin_idle_block``."""
    end, hz = _jiffies(), os.sysconf("SC_CLK_TCK")
    used = sum(end[cpu][0] - pin["start"][cpu][0] for cpu in pin["threads"]) / hz
    ours = _our_cpu_seconds() - pin["ours"]
    boot = pathlib.Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    model = next((line.split(":", 1)[1].strip() for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines()
                  if line.startswith("model name")), None)
    return {"cpus": pin["cpus"], "cpu_model": model, "busiest_thread_when_chosen": pin["busiest_thread_when_chosen"],
            "attempts": pin["attempts"], "seconds": round(time.time() - pin["began"], 1),
            "cpu_seconds_on_threads": round(used, 1), "our_cpu_seconds": round(ours, 1),
            "foreign_cpu_seconds": round(used - ours, 1), "host_boot_id": boot}
'''

# Runs inside the job: download the checkout, run the kit as cpu_row.py does, upload what it wrote.
JOB = PIN + r'''
import json, os, pathlib, shutil, subprocess, tarfile
from huggingface_hub import HfApi, hf_hub_download
pin = pin_idle_block(int(os.environ["RUN_BLOCK"]))
repo, tree, label, row, base = (os.environ[key] for key in ("RUN_REPO", "RUN_TREE", "RUN_LABEL", "RUN_ROW", "RUN_BASE"))
extra = json.loads(os.environ["RUN_EXTRA_ENV"])
api = HfApi(token=os.environ.pop("HF_TOKEN"))  # the measured launches need no token: every download is public
scratch = pathlib.Path(os.environ.get("RUN_SCRATCH", "/tmp"))  # hf_host.py runs two of these in one container
src, root, out = scratch / "halo", scratch / "ref", scratch / "out"
with tarfile.open(hf_hub_download(repo, tree, repo_type="dataset", token=api.token)) as tar:
    tar.extractall(src, filter="data")
subprocess.run(["git", "config", "--global", "--add", "safe.directory", "*"], check=True)
subprocess.run(["git", "worktree", "prune"], cwd=src, check=False)
commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, capture_output=True, text=True, check=True).stdout.strip()
env = {**os.environ, "PYTHONPATH": str(src), **extra}
kit = ["python", "scripts/benchmarks/reference/compare.py"]
run = subprocess.run([*kit, "run", row, "--base", base, "--root", str(root)], cwd=src, env=env, capture_output=True, text=True)
report = subprocess.run([*kit, "report", str(root / "results" / row)], cwd=src, env=env, capture_output=True, text=True)
backends = [
    f"{log.parent.relative_to(root)}: "
    + (" | ".join(line.strip() for line in log.read_text(errors="replace").splitlines() if "backend" in line.lower())
       or "no backend line: the row config's tokenizer_backend")
    for log in sorted(root.glob("**/launch.log"))
]
out.mkdir()
(out / "run_output_tail.txt").write_text((run.stdout + run.stderr)[-8000:])
(out / "report.txt").write_text(report.stdout + report.stderr)
(out / "launch_backends.txt").write_text("\n".join(backends) + "\n")
result = root / "results" / row / "result.json"
if result.exists():
    shutil.copy(result, out / "result.json")
# Each launch's own record (preparation.py's result, with its load_s), as launches/<side>-<n>.json.
(out / "launches").mkdir()
for record in sorted((root / "results" / row).glob("*/*/recording.json")):
    shutil.copy(record, out / "launches" / f"{record.parent.name}.json")
gpu = None
if shutil.which("nvidia-smi"):
    query = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    gpu = subprocess.run(query, capture_output=True, text=True).stdout.strip()
meta = {"run_returncode": run.returncode, "cpu_count": os.cpu_count(), "affinity": len(os.sched_getaffinity(0)),
        "extra_env": extra, "gpu": gpu, "host": "huggingface-jobs", "flavor": os.environ["RUN_FLAVOR"], "head_commit": commit,
        "pin": pin_report(pin)}
(out / "meta.json").write_text(json.dumps(meta))
print((out / "report.txt").read_text())
api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(out), path_in_repo=f"results/{row}/{label}")
'''


def job_tag(text: str) -> str:
    """``text`` as a job name or label value, which HF Jobs limits to letters, digits, '-' and '_'."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", text)[:60]


def results_repo(api: HfApi) -> str:
    """The private dataset repo that holds the uploaded checkouts and every job's results, created on first use."""
    repo = f"{api.whoami()['name']}/{REPO}"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    return repo


def upload_tree(api: HfApi, checkout: str) -> tuple[str, str]:
    """Upload a clean full clone once per commit; return the repo and the tarball's path in it, named by the commit."""
    if not (pathlib.Path(checkout) / ".git").is_dir():
        # A worktree's .git is a file naming a directory on this host, which the job cannot read.
        raise SystemExit(f"{checkout} is not a full clone: the kit resolves the base commit with git")
    git = ["git", "-C", checkout]
    if subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip():
        raise SystemExit(f"{checkout} has uncommitted changes: commit them, so the upload is the commit it is named by")
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    repo, tree = results_repo(api), f"trees/{commit}.tar.gz"
    if api.file_exists(repo, tree, repo_type="dataset"):
        print(f"checkout {commit[:12]} already uploaded")
        return repo, tree
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(checkout, arcname=".", filter=lambda info: None if "__pycache__" in info.name else info)
    api.upload_file(path_or_fileobj=buffer.getvalue(), path_in_repo=tree, repo_id=repo, repo_type="dataset")
    print(f"uploaded checkout {commit[:12]}: {len(buffer.getvalue()) / 1e6:.1f} MB")
    return repo, tree


def launch(
    api: HfApi, label: str, checkout: str, rows: list[str], flavor: str, extra_env: dict[str, str], first_block: int
) -> None:
    """One job per row; the jobs prefer consecutive blocks of cores, so up to six of them can share a host."""
    repo, tree = upload_tree(api, checkout)
    for index, row in enumerate(rows):
        job = api.run_job(
            image=HALO_IMAGE,
            command=["python", "-c", JOB],
            env={"RUN_REPO": repo, "RUN_TREE": tree, "RUN_LABEL": label, "RUN_ROW": row, "RUN_BASE": BASE_COMMIT,
                 "RUN_FLAVOR": flavor, "RUN_EXTRA_ENV": json.dumps(extra_env), "RUN_BLOCK": str(first_block + index)},
            secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
            flavor=flavor,
            timeout="40m",
            name=job_tag(f"halo-{row}"),
            labels={"run": job_tag(label), "part": job_tag(row)},
        )
        print(f"{row}: job {job.id}")


def status(api: HfApi, label: str) -> None:
    for job in api.list_jobs(labels={"run": job_tag(label)}):
        print(f"{(job.labels or {}).get('part', '?'):45} {job.id}  {job.status.stage:10} {job.status.message or ''}")


def fetch(api: HfApi, label: str, rows: list[str], out_prefix: str) -> None:
    repo = results_repo(api)
    for row in rows:
        out = pathlib.Path(f"{out_prefix}_{row}")
        out.mkdir(parents=True, exist_ok=True)
        for name in FILES:
            try:
                path = hf_hub_download(repo, f"results/{row}/{label}/{name}", repo_type="dataset", token=api.token)
            except Exception:  # an optional file the run did not write
                print(f"{row}: no {name}")
                continue
            (out / name).write_bytes(pathlib.Path(path).read_bytes())
        launches = [entry.path for entry in api.list_repo_tree(repo, f"results/{row}/{label}/launches", repo_type="dataset")
                    ] if api.file_exists(repo, f"results/{row}/{label}/result.json", repo_type="dataset") else []
        for remote in launches:
            (out / "launches").mkdir(exist_ok=True)
            path = hf_hub_download(repo, remote, repo_type="dataset", token=api.token)
            (out / "launches" / pathlib.PurePosixPath(remote).name).write_bytes(pathlib.Path(path).read_bytes())
        print(f"{row}: {sorted(p.name for p in out.iterdir())}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("launch", "fetch", "status"))
    parser.add_argument("--label", required=True)
    parser.add_argument("--rows", default="")
    parser.add_argument("--checkout", help="a clean full clone holding the base commit; launch only")
    parser.add_argument("--flavor", default="rtx-pro-6000")
    parser.add_argument("--env", default="HALO_TOKENIZER_BACKEND=gigatoken")
    parser.add_argument("--out-prefix", default="")
    parser.add_argument("--first-block", type=int, default=1, help="the block of 16 cores the first job prefers")
    args = parser.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    rows = args.rows.split(",")
    if args.action == "status":
        status(api, args.label)
    elif not rows[0]:
        raise SystemExit("--rows names the rows to launch or fetch")
    elif args.action == "launch":
        if not args.checkout:
            raise SystemExit("launch needs --checkout")
        extra_env = dict(item.split("=", 1) for item in args.env.split(",") if item)
        launch(api, args.label, args.checkout, rows, args.flavor, extra_env, args.first_block)
    else:
        fetch(api, args.label, rows, args.out_prefix)


if __name__ == "__main__":
    main()
