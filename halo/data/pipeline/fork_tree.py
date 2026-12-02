"""A multi-worker ``Dataset.map``'s shard cache files, written by processes forked in a doubling tree that each map
their shard as soon as they start, for ``datasets`` to load as its own pool's output. ``datasets`` forks every pool
worker from the parent in turn and starts a manager process before any worker maps a row."""

import contextlib
import functools
import glob
import inspect
import os
import pickle
import signal
import sys
import tempfile
import traceback
from collections.abc import Callable
from typing import NoReturn

import datasets
from datasets import Dataset

# How ``Dataset.map`` names each worker's shard cache file, which it loads back instead of mapping that shard again.
_SHARD_CACHE_SUFFIX = inspect.signature(Dataset.map).parameters["suffix_template"].default

# Signals a caller may answer by raising. A tree process takes them at their default action, since an exception there
# would run the rest of the caller's code in a forked copy of it.
_CALLER_SIGNALS = {signal.SIGINT, signal.SIGTERM}


def _flushed_fork() -> int:
    """``os.fork`` after flushing Python's output buffers, which the child would otherwise write a second time."""
    sys.stdout.flush()
    sys.stderr.flush()
    return os.fork()


def _failure_record(error: BaseException) -> bytes:
    """``error`` for the parent, pickled apart from its summary and traceback, which survive an exception that cannot
    unpickle."""
    try:
        pickled = pickle.dumps(error)
    except Exception:
        pickled = None
    summary = f"{type(error).__name__}: {error}"
    return pickle.dumps({"error": pickled, "summary": summary, "trace": traceback.format_exc()})


def _record_outcome(records: str, rank: int, outcome: str, payload: bytes = b"") -> None:
    """Leave how a shard ended for the parent, which an exit status cannot carry; renamed into place once written."""
    path = os.path.join(records, f"{rank:05d}.{outcome}")
    with open(f"{path}.partial", "wb") as handle:
        handle.write(payload)
    os.replace(f"{path}.partial", path)


def _raise_recorded_failure(path: str, num_proc: int) -> NoReturn:
    """Raise the exception a shard recorded at ``path``, its traceback as a note; one that cannot unpickle comes back
    as a RuntimeError holding its summary."""
    with open(path, "rb") as handle:
        record = pickle.load(handle)
    try:
        error = pickle.loads(record["error"])
    except Exception:
        error = RuntimeError(record["summary"])
    rank = int(os.path.basename(path).partition(".")[0])
    error.add_note(f"Raised by map shard {rank} of {num_proc} in a forked process:\n{record['trace']}")
    raise error


def _map_tree_shards(
    dataset: Dataset, fn: Callable, num_proc: int, cache_name: Callable[[int], str], map_kwargs: dict, records: str
) -> NoReturn:
    """In the tree's root: cover shards ``[0, num_proc)`` by handing the upper half of the range to a new child until
    one shard is left, map that shard into its cache file, record how it ended, reap the children and exit, whatever
    is raised."""
    lowest, highest, children = 0, num_proc, []
    try:
        # As datasets sets for its own workers: an HF tokenizer's thread pool does not survive a fork.
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        # A progress bar per shard would interleave on the terminal.
        datasets.disable_progress_bars()
        while highest - lowest > 1:
            middle = (lowest + highest) // 2
            child = _flushed_fork()
            if child == 0:
                lowest, children = middle, []
            else:
                children.append(child)
                highest = middle
        dataset.shard(num_shards=num_proc, index=lowest, contiguous=True).map(
            fn, cache_file_name=cache_name(lowest), **map_kwargs
        )
        if not os.path.exists(cache_name(lowest)):  # the callable returned None: datasets keeps the shard as it was
            _record_outcome(records, lowest, "unchanged")
    except BaseException as error:
        _record_outcome(records, lowest, "failed", _failure_record(error))
    finally:
        try:
            for child in children:
                os.waitpid(child, 0)
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(0)


def _fork_into_own_group(run: Callable[[], NoReturn]) -> int:
    """Fork ``run`` into a process group of its own with the caller's signals at their defaults, blocked across the
    fork so none lands before that; returns its pid, the group's id. Killing the group stops every process it forks."""
    held = signal.pthread_sigmask(signal.SIG_BLOCK, _CALLER_SIGNALS)
    try:
        child = _flushed_fork()
        if child == 0:
            try:
                os.setpgid(0, 0)
                for number in _CALLER_SIGNALS:
                    signal.signal(number, signal.SIG_DFL)
                # A background group keeps writing to a terminal that stops its background writers.
                signal.signal(signal.SIGTTOU, signal.SIG_IGN)
                signal.pthread_sigmask(signal.SIG_SETMASK, held)
                run()
            finally:
                os._exit(1)
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, held)
    with contextlib.suppress(OSError):  # the child set it first, or is already gone
        os.setpgid(child, child)
    return child


def map_shards_in_fork_tree(
    dataset: Dataset, fn: Callable, num_proc: int, cache_file_name: str, map_kwargs: dict
) -> bool:
    """Write the shard cache files ``dataset.map(fn, num_proc=num_proc, cache_file_name=cache_file_name)`` reads back,
    and return whether every shard kept its rows unchanged (the callable returned None). A shard's exception raises
    here, and whatever ends the wait early stops the whole tree first. Any cache file of this map an earlier run left
    stays for ``datasets`` to reuse or complete."""
    num_proc = min(num_proc, len(dataset))
    prefix, extension = os.path.splitext(cache_file_name)
    if num_proc < 2 or glob.glob(f"{glob.escape(prefix)}*{extension}"):
        return False

    def cache_name(rank: int) -> str:
        return prefix + _SHARD_CACHE_SUFFIX.format(rank=rank, num_proc=num_proc) + extension

    with tempfile.TemporaryDirectory() as records:
        root = _fork_into_own_group(
            functools.partial(_map_tree_shards, dataset, fn, num_proc, cache_name, map_kwargs, records)
        )
        try:
            os.waitpid(root, 0)
            outcomes = sorted(os.listdir(records))
            failed = [name for name in outcomes if name.endswith(".failed")]
            if failed:
                _raise_recorded_failure(os.path.join(records, failed[0]), num_proc)
            unchanged = {int(name.partition(".")[0]) for name in outcomes if name.endswith(".unchanged")}
            written = {rank for rank in range(num_proc) if os.path.exists(cache_name(rank))}
            missing = sorted(set(range(num_proc)) - written - unchanged)
            if missing:
                raise RuntimeError(
                    f"Map shards {missing} of {num_proc} ended with neither a cache file nor an error record: their "
                    f"forked processes were killed, most often by the kernel out of memory, or could not write to a "
                    f"full disk. Lower the worker count with HALO_DATASET_NUM_PROC, or free space."
                )
        except BaseException:
            # A killed process leaves its children running, and nothing may outlive the wait.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(root, signal.SIGKILL)
            with contextlib.suppress(ChildProcessError):
                os.waitpid(root, 0)
            raise
    return len(unchanged) == num_proc
