"""Like-for-like pairs on a HuggingFace Jobs host, natively: meta_row.py's measurement (the kit's tokenization mode on a
track's tokenizer, base against ours, one discarded warm-up launch per side, then interleaved launches, every content
digest compared) once with both sides set to `tokenizer_backend: gigatoken` and once with both on the default backend.
One job per track runs both pairs. Both trees are `git archive`s of one uploaded clean full clone, the base commit and
HEAD; each pair uploads result.json and report.txt to results/meta/<label>-<track>-<giga|hf>/ in the private dataset.

Usage (HF_TOKEN in the environment; from this directory):
  python hf_pairs.py launch --label <name> --checkout <full clone> [--tracks opt-hf,...] [--flavor rtx-pro-6000]
      [--repeats 3]
  python hf_pairs.py fetch --label <name> --splits-dir <dir> --hf-dir <dir>      # <track>.json in each
  python hf_row.py status --label <name>
"""

import argparse
import json
import os
import pathlib

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

from hf_row import BASE_COMMIT, HALO_IMAGE, PIN, job_tag, results_repo, upload_tree

# track -> (tokenizer repo, revision), the revisions the kit's rows pin.
TRACKS = {
    "opt-hf": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
    "opt-gpt-oss": ("openai/gpt-oss-20b", "6cee5e81ee83917806bbde320786a8fb61efebee"),
    "opt-gemma": ("google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"),
    "opt-mistral": ("mistralai/Mistral-Small-4-119B-2603", "a11f36bebf709121056b1dbcc943d1c6afbe494d"),
    "opt-nemotron": ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"),
    "opt-inkling": ("thinkingmachines/Inkling-2-Small", "885d78bfca61a7e9a498e33cfa7ad35850533b8c"),
    "opt-meta": ("meta-models/Muse-Glimmer-30B", "1297fd7dfeac4598948a5d15886968435c81c2b7"),
}
# Each pair's config overrides, applied to both sides.
KINDS = {"giga": ["--tokenizer_backend=gigatoken"], "hf": []}

# Runs inside the job: both trees from the uploaded clone, the tokenizer at its pinned revision, the kit's sample, then
# each pair as meta_row.py measures it.
JOB = PIN + r'''
import io, json, os, pathlib, shutil, statistics, subprocess, tarfile, traceback
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
spec = json.loads(os.environ["RUN_SPEC"])
pin = pin_idle_block(spec["block"])
api = HfApi(token=os.environ.pop("HF_TOKEN"))  # the downloads below are public and the launches run offline
scratch = pathlib.Path(os.environ.get("RUN_SCRATCH", "/tmp"))  # hf_host.py runs two of these in one container
clone, trees, root = scratch / "halo", scratch / "trees", scratch / "meta-root"
config = "scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml"
with tarfile.open(hf_hub_download(spec["repo"], spec["tree"], repo_type="dataset", token=api.token)) as tar:
    tar.extractall(clone, filter="data")
subprocess.run(["git", "config", "--global", "--add", "safe.directory", "*"], check=True)
head_commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=clone, capture_output=True, text=True, check=True).stdout.strip()
for side, revision in (("base", spec["base"]), ("head", head_commit)):
    archive = subprocess.run(["git", "archive", revision], cwd=clone, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(trees / side, filter="data")
snapshot_download(spec["model"], revision=spec["revision"], local_dir=root / "model", token=False,
                  allow_patterns=["tokenizer*", "*.json", "*.jinja", "*.model", "*.tiktoken"])
subprocess.run(["python", "scripts/benchmarks/reference/preparation.py", "fetch", str(root / "sample.parquet")],
               cwd=trees / "base", env={**os.environ, "PYTHONPATH": str(trees / "base")},
               check=True, capture_output=True)
gpu = None
if shutil.which("nvidia-smi"):
    query = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    gpu = subprocess.run(query, capture_output=True, text=True).stdout.strip()


def launch(side, name, overrides):
    run = root / "launches" / name
    shutil.rmtree(run, ignore_errors=True)
    for sub in ("cache", "home", "tmp"):
        (run / sub).mkdir(parents=True)
    env = {**os.environ, "PYTHONPATH": str(trees / side), "HF_DATASETS_CACHE": str(run / "cache"), "HOME": str(run / "home"),
           "XDG_CACHE_HOME": str(run / "home" / ".cache"), "TMPDIR": str(run / "tmp"), "REF_OUT": str(run / "result.json"),
           "HALO_DATASET_NUM_PROC": "16", "HF_HUB_OFFLINE": "1"}
    shutil.copy(root / "sample.parquet", run / "sample.parquet")  # its own copy, as the kit gives each launch
    command = ["python", "scripts/benchmarks/reference/preparation.py", "tokenization", config,
               f"--input={run / 'sample.parquet'}", f"--output={run / 'out' / 'prepared'}",
               f"--model_name_or_path={root / 'model'}", *overrides]
    done = subprocess.run(command, cwd=trees / side, env=env, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{name} failed:\n{(done.stdout + done.stderr)[-4000:]}")
    backend = [line.strip() for line in (done.stdout + done.stderr).splitlines() if "backend" in line.lower()]
    return json.loads((run / "result.json").read_text()) | {"backend_log": backend}


failed = []
for kind, overrides in spec["kinds"].items():
    out = scratch / "out" / kind
    out.mkdir(parents=True)
    try:
        launches = {"base": [], "head": []}
        repeats = [(side, i) for i in range(spec["repeats"]) for side in ("base", "head")]
        order = [("base", "warm-up"), ("head", "warm-up"), *repeats]
        for side, index in order:
            result = launch(side, f"{kind}-{side}-{index}", overrides)
            record = {key: result[key] for key in ("tokens_per_second", "tokenize_s", "load_s", "total_tokens", "content_sha256",
                                                   "workers", "cpus_pinned", "tokenizer_sha256", "backend_log")}
            print(json.dumps({"kind": kind, "side": side, "index": index,
                              **{k: record[k] for k in ("tokens_per_second", "tokenize_s", "content_sha256")}}), flush=True)
            if index != "warm-up":
                launches[side].append(record)
        digests = {record["content_sha256"] for side in launches for record in launches[side]}
        tokenizers = {record["tokenizer_sha256"] for side in launches for record in launches[side]}
        base_rate = statistics.median(r["tokens_per_second"] for r in launches["base"])
        head_rate = statistics.median(r["tokens_per_second"] for r in launches["head"])
        summary = {
            "model": spec["model"], "revision": spec["revision"], "base_commit": spec["base"], "head_commit": head_commit,
            "repeats": spec["repeats"], "gpu": gpu, "host": "huggingface-jobs", "flavor": spec["flavor"],
            "cpu_count": os.cpu_count(), "affinity": len(os.sched_getaffinity(0)), "extra_env": {}, "overrides": overrides,
            "base_rate": base_rate, "head_rate": head_rate, "speedup": head_rate / base_rate,
            "digests_identical": len(digests) == 1, "tokenizer_identical": len(tokenizers) == 1, "launches": launches,
            "pin": pin_report(pin),
        }
        report = (
            f"tokenization: {spec['model']}@{spec['revision'][:12]} {' '.join(overrides)}, base {spec['base'][:12]}, "
            f"head {head_commit[:12]}, {spec['repeats']} interleaved repeats per side\n"
            f"base {base_rate:,.1f} text-tokens/s, head {head_rate:,.1f} text-tokens/s, "
            f"speedup {head_rate / base_rate:.3f}; one content digest across every launch: {len(digests) == 1}; "
            f"one tokenizer sha256: {len(tokenizers) == 1}; gpu: {gpu}\n"
        )
        (out / "result.json").write_text(json.dumps(summary, indent=1))
        (out / "report.txt").write_text(report)
        print(report, flush=True)
    except Exception:
        failed.append(kind)
        (out / "error.txt").write_text(traceback.format_exc())
        print(traceback.format_exc(), flush=True)
    api.upload_folder(repo_id=spec["repo"], repo_type="dataset", folder_path=str(out),
                      path_in_repo=f"results/meta/{spec['label']}-{spec['track']}-{kind}")
if failed:
    raise SystemExit(f"pairs failed: {failed}")
'''


def launch(
    api: HfApi, label: str, checkout: str, tracks: list[str], flavor: str, repeats: int, first_block: int
) -> None:
    """One job per track; the jobs prefer consecutive blocks of cores, so up to six of them can share a host."""
    repo, tree = upload_tree(api, checkout)
    for index, track in enumerate(tracks):
        model, revision = TRACKS[track]
        spec = {"repo": repo, "tree": tree, "label": label, "track": track, "model": model, "revision": revision,
                "base": BASE_COMMIT, "repeats": repeats, "flavor": flavor, "kinds": KINDS, "block": first_block + index}
        job = api.run_job(
            image=HALO_IMAGE,
            command=["python", "-c", JOB],
            env={"RUN_SPEC": json.dumps(spec)},
            secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
            flavor=flavor,
            timeout="60m",
            name=job_tag(f"pairs-{track}"),
            labels={"run": job_tag(label), "part": job_tag(f"pairs-{track}")},
        )
        print(f"{track}: job {job.id}")


def fetch(api: HfApi, label: str, tracks: list[str], splits_dir: pathlib.Path, hf_dir: pathlib.Path) -> None:
    repo = results_repo(api)
    for track in tracks:
        for kind, out in (("giga", splits_dir), ("hf", hf_dir)):
            out.mkdir(parents=True, exist_ok=True)
            for name, target in (("result.json", f"{track}.json"), ("report.txt", f"{track}.report.txt")):
                try:
                    path = hf_hub_download(repo, f"results/meta/{label}-{track}-{kind}/{name}", repo_type="dataset",
                                           token=api.token)
                except EntryNotFoundError:
                    print(f"{track} {kind}: no {name}")
                    continue
                (out / target).write_bytes(pathlib.Path(path).read_bytes())
            report = out / f"{track}.report.txt"
            print(f"{track} {kind}: {report.read_text().strip() if report.exists() else 'missing'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("launch", "fetch"))
    parser.add_argument("--label", required=True)
    parser.add_argument("--tracks", default=",".join(TRACKS))
    parser.add_argument("--checkout", help="a clean full clone holding the base commit; launch only")
    parser.add_argument("--flavor", default="rtx-pro-6000")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--first-block", type=int, default=1, help="the block of 16 cores the first job prefers")
    parser.add_argument("--splits-dir", type=pathlib.Path)
    parser.add_argument("--hf-dir", type=pathlib.Path)
    args = parser.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    tracks = args.tracks.split(",")
    unknown = sorted(set(tracks) - set(TRACKS))
    if unknown:
        raise SystemExit(f"unknown tracks {unknown}: choose from {sorted(TRACKS)}")
    if args.action == "launch":
        if not args.checkout:
            raise SystemExit("launch needs --checkout")
        launch(api, args.label, args.checkout, tracks, args.flavor, args.repeats, args.first_block)
    elif args.splits_dir is None or args.hf_dir is None:
        raise SystemExit("fetch needs --splits-dir and --hf-dir")
    else:
        fetch(api, args.label, tracks, args.splits_dir, args.hf_dir)


if __name__ == "__main__":
    main()
