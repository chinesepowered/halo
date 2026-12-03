"""Run rows and pairs on one whole HuggingFace Jobs host: an rtx-pro-6000x8 job holds all eight GPUs, so no other job
shares the machine. Inside it, hf_row.py's and hf_pairs.py's job scripts run as subprocesses, two at a time, each
held to its own 16 physical cores on its own socket and its own scratch directory; each uploads to the paths those
scripts use, so their `fetch` and `status` work unchanged.

Usage (HF_TOKEN in the environment; from this directory):
  python hf_host.py --label <name> --checkout <clean full clone> [--rows r1,r2] [--tracks opt-hf,...] [--workers 2]
"""

import argparse
import json
import os

from huggingface_hub import HfApi

import hf_pairs
import hf_row
from hf_row import BASE_COMMIT, HALO_IMAGE, PIN, job_tag, upload_tree

# Runs inside the host job: each task is one of the single-job scripts, started with that script's environment and
# held to its worker's block of cores from its first instruction, so no task's start-up lands on another's cores.
HOST = PIN + r'''
import json, os, subprocess, threading, time
spec = json.loads(os.environ["RUN_SPEC"])
tasks = list(spec["tasks"])
lock = threading.Lock()
blocks = core_blocks()

def worker(index, block):
    while True:
        with lock:
            if not tasks:
                return
            task = tasks.pop(0)
        scratch = f"/tmp/w{index}-{task['name']}"
        os.makedirs(scratch)
        env = {**os.environ, **task["env"], "RUN_SCRATCH": scratch, "RUN_BLOCK": str(block)}
        began = time.time()
        cpus = blocks[block % len(blocks)]
        done = subprocess.run(["python", "-c", JOBS[task["script"]]], env=env, capture_output=True, text=True,
                              preexec_fn=lambda: os.sched_setaffinity(0, cpus))
        print(f"[host] {task['name']} on block {block}: exit {done.returncode} after {time.time() - began:.0f} s", flush=True)
        if done.returncode:
            print((done.stdout + done.stderr)[-3000:], flush=True)

# Blocks of 16 physical cores, one per socket: 0 is CPUs 0-15, 3 is CPUs 48-63 on a 2 x 48-core host.
threads = [threading.Thread(target=worker, args=(index, block)) for index, block in enumerate(spec["blocks"])]
[thread.start() for thread in threads]
[thread.join() for thread in threads]
'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--checkout", required=True)
    parser.add_argument("--rows", default="")
    parser.add_argument("--tracks", default="")
    parser.add_argument("--blocks", default="0,3", help="one block of 16 cores per concurrent task")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--env", default="", help="NAME=VALUE,... for the rows only; they run as pinned without")
    parser.add_argument("--flavor", default="rtx-pro-6000x8")
    parser.add_argument("--base", default=BASE_COMMIT, help="the rows' base commit, for an A/B of two of our own")
    args = parser.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo, tree = upload_tree(api, args.checkout)
    extra_env = dict(item.split("=", 1) for item in args.env.split(",") if item)
    tasks = []
    for row in filter(None, args.rows.split(",")):
        tasks.append({"name": row, "script": "row", "env": {
            "RUN_REPO": repo, "RUN_TREE": tree, "RUN_LABEL": args.label, "RUN_ROW": row, "RUN_BASE": args.base,
            "RUN_FLAVOR": args.flavor, "RUN_EXTRA_ENV": json.dumps(extra_env)}})
    for track in filter(None, args.tracks.split(",")):
        model, revision = hf_pairs.TRACKS[track]
        spec = {"repo": repo, "tree": tree, "label": args.label, "track": track, "model": model, "revision": revision,
                "base": BASE_COMMIT, "repeats": args.repeats, "flavor": args.flavor, "kinds": hf_pairs.KINDS, "block": 0}
        tasks.append({"name": f"pairs-{track}", "script": "pairs", "env": {"RUN_SPEC": json.dumps(spec)}})
    # The pair script reads its block from its spec; the host's RUN_BLOCK overrides it through this shim.
    pairs_job = hf_pairs.JOB.replace('pin = pin_idle_block(spec["block"])', 'pin = pin_idle_block(int(os.environ["RUN_BLOCK"]))')
    assert pairs_job != hf_pairs.JOB, "hf_pairs.JOB no longer pins from its spec's block"
    script = f"JOBS = {{'row': {hf_row.JOB!r}, 'pairs': {pairs_job!r}}}\n" + HOST
    host_spec = {"tasks": tasks, "blocks": [int(block) for block in args.blocks.split(",")]}
    job = api.run_job(image=HALO_IMAGE, command=["python", "-c", script], env={"RUN_SPEC": json.dumps(host_spec)},
                      secrets={"HF_TOKEN": os.environ["HF_TOKEN"]}, flavor=args.flavor, timeout="150m",
                      name=job_tag(f"host-{args.label}"), labels={"run": job_tag(args.label), "part": "host"})
    print(f"host: job {job.id}, {len(tasks)} tasks on blocks {host_spec['blocks']}")


if __name__ == "__main__":
    main()
