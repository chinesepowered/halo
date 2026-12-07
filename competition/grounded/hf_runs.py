"""Runs on HuggingFace Jobs or Modal, on the private dataset that holds them (`<account>/halo-kit-runs`, or the repo
that GROUNDED_RUNS_REPO names, such as an organization's): the checkout
uploaded once per content (trees/grounded-<digest>.tar.gz), each run's inputs and results under runs/<label>/, and
the HF jobs' status, logs, cost and cancel. A job gets the token only as its secret; hf_job.py drops it before any
step runs, so model downloads inside a job are anonymous. A launcher's --backend modal runs the same job through
modal_jobs.py on the active Modal profile, with the modal CLI on PATH; watch those with `modal app logs`.

  python competition/grounded/hf_runs.py status --token-file <file> [--label <label>]
  python competition/grounded/hf_runs.py logs --token-file <file> --job <id> [--tail 40]
  python competition/grounded/hf_runs.py cancel --token-file <file> --job <id>
  python competition/grounded/hf_runs.py fetch --token-file <file> --label <label> --out <dir>
Status lists every job of the account (or of one label) with its stage, minutes and dollars.
"""

import argparse
import datetime
import hashlib
import io
import json
import logging
import os
import pathlib
import re
import shutil
import subprocess
import tarfile
import tempfile

from huggingface_hub import HfApi, JobInfo, snapshot_download

logger = logging.getLogger(__name__)

REPO_NAME = "halo-kit-runs"
ADAPTER_DIR = "{in}/adapter"
# The checkout root: this file sits in competition/grounded/.
ROOT = pathlib.Path(__file__).resolve().parents[2]
# Path parts a tree leaves out: version control, caches and logs.
_SKIPPED_PARTS = frozenset({".git", "__pycache__", ".ruff_cache", ".pytest_cache", ".mypy_cache", ".venv"})
# The Modal GPU each HF Jobs flavor a launcher may name runs on under --backend modal.
MODAL_GPUS = {"h200": "H200", "h100": "H100"}
# The environment variable that hands the token to the modal CLI, which reads it into the call's secret.
MODAL_TOKEN_ENV = "GROUNDED_HF_TOKEN"
# The environment variable that names the runs dataset (`<namespace>/<name>`) when it is not the token account's own.
RUNS_REPO_ENV = "GROUNDED_RUNS_REPO"
_TIMEOUT_UNITS = {"s": 1, "m": 60, "h": 3600}
# Runs inside the job: fetch the tree, then hand over to its hf_job.py, which reads the same RUN_SPEC.
BOOTSTRAP = """\
import json, os, sys, tarfile
from huggingface_hub import hf_hub_download
spec = json.loads(os.environ["RUN_SPEC"])
tree = hf_hub_download(spec["repo"], spec["tree"], repo_type="dataset", token=os.environ["HF_TOKEN"])
with tarfile.open(tree) as tar:
    tar.extractall(spec["root"], filter="data")
runner = os.path.join(spec["root"], "competition/grounded/hf_job.py")
os.execv(sys.executable, [sys.executable, runner])
"""


def read_token(path: str) -> str:
    """The token in ``path``; never printed."""
    token = pathlib.Path(path).read_text(encoding="utf-8").strip()
    if not token:
        raise SystemExit(f"{path} holds no token")
    return token


def account(api: HfApi) -> str:
    """The token's account: the namespace of its jobs (every jobs call names it, as the hub client would otherwise
    look it up without the token)."""
    return api.whoami()["name"]


def runs_repo(api: HfApi) -> str:
    """The private runs dataset: the one GROUNDED_RUNS_REPO names, else the token account's. Raises when it does not
    exist, as this module never creates a repo."""
    repo = os.environ.get(RUNS_REPO_ENV) or f"{account(api)}/{REPO_NAME}"
    if not api.repo_exists(repo, repo_type="dataset"):
        raise SystemExit(f"the dataset {repo} does not exist; it holds every run, so create it (private) first")
    return repo


def job_tag(text: str) -> str:
    """``text`` as a job name or label value, which HF Jobs limits to letters, digits, '-' and '_'."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", text)[:60]


def tree_files(root: pathlib.Path) -> list[pathlib.Path]:
    """The checkout's files a tree holds, sorted: everything but version control, caches and logs."""
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and not _SKIPPED_PARTS.intersection(path.relative_to(root).parts)
        and path.suffix not in {".log", ".pyc"}
    )


def tree_digest(root: pathlib.Path, files: list[pathlib.Path]) -> str:
    """A digest of the files' checkout paths and bytes, which names the tree."""
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def upload_tree(api: HfApi, repo: str, root: pathlib.Path = ROOT) -> str:
    """Upload the checkout as it is on disk (uncommitted files included), once per content; returns its path in the
    dataset."""
    files = tree_files(root)
    name = f"trees/grounded-{tree_digest(root, files)[:16]}.tar.gz"
    if api.file_exists(repo, name, repo_type="dataset"):
        logger.info("tree %s already uploaded", name)
        return name
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for path in files:
            tar.add(path, arcname=path.relative_to(root).as_posix())
    api.upload_file(path_or_fileobj=buffer.getvalue(), path_in_repo=name, repo_id=repo, repo_type="dataset")
    logger.info("uploaded %s: %d files, %.1f MB", name, len(files), len(buffer.getvalue()) / 1e6)
    return name


def upload_input(api: HfApi, repo: str, label: str, local: str, name: str) -> str:
    """Upload one input file of a run as runs/<label>/inputs/<name>; returns its path in the dataset."""
    path = f"runs/{label}/inputs/{name}"
    api.upload_file(path_or_fileobj=local, path_in_repo=path, repo_id=repo, repo_type="dataset")
    return path


def adapter_input_dirs(run: str | None) -> dict[str, str]:
    """The job spec's input_dirs that fetch a hfjobs_train.py run's adapter to ADAPTER_DIR; none without a run."""
    return {"adapter": f"runs/{run}/adapter"} if run else {}


def verify_adapter_run(api: HfApi, repo: str, run: str) -> None:
    """Raises when the hfjobs_train.py run ``run`` saved no adapter in the runs dataset."""
    adapter_config = f"runs/{run}/adapter/adapter_config.json"
    if not api.file_exists(repo, adapter_config, repo_type="dataset"):
        raise SystemExit(f"{repo} holds no {adapter_config}: run {run} saved no adapter")


def timeout_seconds(timeout: str) -> int:
    """An HF Jobs timeout such as "90m" or "6h", in seconds; raises on another form."""
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([smh])", timeout)
    if match is None:
        raise SystemExit(f"timeout {timeout!r} is not a number followed by s, m or h")
    return round(float(match[1]) * _TIMEOUT_UNITS[match[2]])


def modal_job(*, image: str, command: list[str], env: dict[str, str], flavor: str, timeout: str, label: str) -> dict:
    """The job file modal_jobs.py runs; raises on a flavor with no Modal GPU. It names the token's variable, never
    the token."""
    if flavor not in MODAL_GPUS:
        raise SystemExit(f"flavor {flavor} has no Modal GPU; --backend modal takes {sorted(MODAL_GPUS)}")
    return {
        "label": label,
        "image": image,
        "command": command,
        "env": env,
        "gpu": MODAL_GPUS[flavor],
        "timeout_seconds": timeout_seconds(timeout),
        "secret_env": MODAL_TOKEN_ENV,
    }


def _launch_modal(job: dict, token: str) -> str:
    """Start ``job`` through modal_jobs.py; the token reaches the CLI in its environment, not its arguments or the
    job file. Returns the CLI's last line, which names the call."""
    cli = shutil.which("modal")
    if cli is None:
        raise SystemExit("--backend modal needs the modal CLI on PATH")
    with tempfile.TemporaryDirectory() as directory:
        job_file = pathlib.Path(directory) / "job.json"
        job_file.write_text(json.dumps(job), encoding="utf-8")
        done = subprocess.run(
            [cli, "run", "--detach", str(ROOT / "competition/grounded/modal_jobs.py"), "--job-file", str(job_file)],
            env={**os.environ, MODAL_TOKEN_ENV: token},
            capture_output=True,
            text=True,
            check=False,
        )
    if done.returncode:
        raise SystemExit(f"modal run exited {done.returncode}: {done.stderr[-2000:]}")
    return done.stdout.strip().splitlines()[-1]


def launch(
    api: HfApi, *, image: str, spec: dict, flavor: str, timeout: str, label: str, token: str, backend: str = "hf"
) -> str:
    """Start one job running hf_job.py on ``spec`` in ``image`` on HF Jobs, or on Modal for ``backend`` "modal"; the
    token travels only as the job's secret. Returns the HF job's id, or the line naming the Modal call."""
    command = ["python3", "-c", BOOTSTRAP]
    env = {"RUN_SPEC": json.dumps(spec), "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
    if backend == "modal":
        job = modal_job(image=image, command=command, env=env, flavor=flavor, timeout=timeout, label=label)
        started = _launch_modal(job, token)
        logger.info("%s", started)
        return started
    job = api.run_job(
        image=image,
        command=command,
        env=env,
        secrets={"HF_TOKEN": token},
        flavor=flavor,
        timeout=timeout,
        name=job_tag(f"grounded-{label}"),
        labels={"run": job_tag(label)},
        namespace=account(api),
    )
    logger.info("%s: job %s on %s (%s), timeout %s", label, job.id, flavor, image, timeout)
    return job.id


def _job_cost(job: JobInfo, per_minute: dict[str, float], now: datetime.datetime) -> tuple[float, float]:
    """Minutes and dollars a job has used: from its start to its end, or to now while it runs."""
    start = getattr(job, "started_at", None) or job.created_at
    end = getattr(job, "finished_at", None) or (now if job.status.stage in ("RUNNING", "SCHEDULING") else start)
    minutes = max(0.0, (end - start).total_seconds() / 60) if start and end else 0.0
    return minutes, minutes * per_minute.get(job.flavor, 0.0)


def _status(api: HfApi, label: str | None) -> None:
    per_minute = {hw.name: hw.unit_cost_usd for hw in api.list_jobs_hardware()}
    now = datetime.datetime.now(datetime.UTC)
    total = 0.0
    jobs = api.list_jobs(labels={"run": job_tag(label)} if label else None, namespace=account(api))
    for job in sorted(jobs, key=lambda job: job.created_at):
        minutes, dollars = _job_cost(job, per_minute, now)
        total += dollars
        run = (job.labels or {}).get("run", "")
        logger.info(
            f"{job.created_at:%m-%d %H:%M} {job.id} {run:32} {job.flavor:12} {job.status.stage:10} "
            f"{minutes:6.1f} min ${dollars:6.2f}  {job.status.message or ''}"
        )
    logger.info("total $%.2f", total)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("status", "logs", "cancel", "fetch"))
    parser.add_argument("--token-file", required=True, help="a file holding the token for Jobs and the runs dataset")
    parser.add_argument("--label", help="a run's label (status: every run when left out)")
    parser.add_argument("--job", help="a job id (logs, cancel)")
    parser.add_argument("--tail", type=int, default=40, help="log lines to show")
    parser.add_argument("--out", help="directory to fetch a run's results into")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    api = HfApi(token=read_token(args.token_file))
    if args.action == "status":
        _status(api, args.label)
    elif args.action == "logs":
        for line in api.fetch_job_logs(job_id=args.job, tail=args.tail, namespace=account(api)):
            logger.info("%s", line)
    elif args.action == "cancel":
        api.cancel_job(job_id=args.job, namespace=account(api))
        logger.info("cancelled %s", args.job)
    else:
        if not (args.label and args.out):
            raise SystemExit("fetch needs --label and --out")
        repo = runs_repo(api)
        # Inputs and adapter weights stay in the dataset; the jobs read them from there.
        local = snapshot_download(
            repo,
            repo_type="dataset",
            allow_patterns=[f"runs/{args.label}/*"],
            ignore_patterns=[f"runs/{args.label}/inputs/*", "*.safetensors"],
            token=api.token,
        )
        source = pathlib.Path(local) / "runs" / args.label
        target = pathlib.Path(args.out)
        for path in sorted(source.rglob("*")):
            if path.is_file():
                destination = target / path.relative_to(source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(path.read_bytes())
        logger.info("fetched runs/%s into %s", args.label, target)


if __name__ == "__main__":
    main()
