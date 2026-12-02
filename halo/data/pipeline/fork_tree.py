"""A multi-worker ``Dataset.map``'s shard cache files, written by processes forked in a doubling tree that each map
their shard once they have forked their own children, for ``datasets`` to load as its own pool's output. ``datasets``
forks every pool worker from the parent in turn and starts a manager process before any worker maps a row."""

import contextlib
import ctypes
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

# prctl(2)'s option that has the kernel signal a process when the thread that forked it ends.
_PR_SET_PDEATHSIG = 1


def _flushed_fork() -> int:
    """``os.fork`` after flushing Python's output buffers, which the child would otherwise write a second time."""
    sys.stdout.flush()
    sys.stderr.flush()
    return os.fork()


def _die_with(parent: int) -> None:
    """Have the kernel kill this freshly forked process when ``parent`` ends, or end it now if ``parent`` already has."""
    if ctypes.CDLL(None, use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL):
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")
    if os.getppid() != parent:
        os._exit(1)


def _failure_record(error: BaseException, shard: str) -> bytes:
    """``error`` pickled for the parent, its traceback as a note. One that would end the caller (``SystemExit``,
    ``KeyboardInterrupt``) or cannot come back from a pickle goes as a RuntimeError holding its summary."""
    note = f"Raised by map {shard} in a forked process:\n{traceback.format_exc()}"
    if isinstance(error, Exception):
        try:
            error.add_note(note)
            record = pickle.dumps(error)
            pickle.loads(record)
            return record
        except Exception:
            pass
    summary = RuntimeError(f"{type(error).__name__}: {error}")
    summary.add_note(note)
    return pickle.dumps(summary)


def _record_outcome(records: str, rank: int, outcome: str, payload: bytes = b"") -> None:
    """Leave how a shard ended for the parent, which an exit status cannot carry; renamed into place once written."""
    path = os.path.join(records, f"{rank:05d}.{outcome}")
    with open(f"{path}.partial", "wb") as handle:
        handle.write(payload)
    os.replace(f"{path}.partial", path)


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
            middle, parent = (lowest + highest) // 2, os.getpid()
            child = _flushed_fork()
            if child == 0:
                lowest, children = middle, []
                _die_with(parent)
            else:
                children.append(child)
                highest = middle
        dataset.shard(num_shards=num_proc, index=lowest, contiguous=True).map(
            fn, cache_file_name=cache_name(lowest), **map_kwargs
        )
        if not os.path.exists(cache_name(lowest)):  # the callable returned None: datasets keeps the shard as it was
            _record_outcome(records, lowest, "unchanged")
    except BaseException as error:
        _record_outcome(records, lowest, "failed", _failure_record(error, f"shard {lowest} of {num_proc}"))
    finally:
        try:
            for child in children:
                os.waitpid(child, 0)
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(0)


def _fork_root(run: Callable[[], NoReturn], held: set[signal.Signals]) -> int:
    """Fork the tree's root to ``run`` while the caller holds its signals blocked, and return its pid. The root takes
    them and SIGCHLD at their defaults, reads no terminal, as a pool worker does not, and dies with the caller; it
    resumes the signal mask ``held``."""
    caller = os.getpid()
    root = _flushed_fork()
    if root == 0:
        try:
            _die_with(caller)
            for number in (*_CALLER_SIGNALS, signal.SIGCHLD):
                signal.signal(number, signal.SIG_DFL)
            os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
            sys.stdin = open(0, closefd=False)  # noqa: SIM115 - the process's stdin until it exits
            signal.pthread_sigmask(signal.SIG_SETMASK, held)
            run()
        finally:
            os._exit(1)
    return root


def map_shards_in_fork_tree(
    dataset: Dataset, fn: Callable, num_proc: int, cache_file_name: str, map_kwargs: dict
) -> bool:
    """Write the shard cache files ``dataset.map(fn, num_proc=num_proc, cache_file_name=cache_file_name)`` reads back,
    and return whether every shard kept its rows unchanged (the callable returned None). A shard's exception raises
    here. Every tree process dies with the one that forked it, so the tree never outlives the caller, and whatever ends
    the wait early kills its root. Any cache file of this map an earlier run left stays for ``datasets`` to reuse or
    complete."""
    num_proc = min(num_proc, len(dataset))
    prefix, extension = os.path.splitext(cache_file_name)
    if num_proc < 2 or glob.glob(f"{glob.escape(prefix)}*{extension}"):
        return False

    def cache_name(rank: int) -> str:
        return prefix + _SHARD_CACHE_SUFFIX.format(rank=rank, num_proc=num_proc) + extension

    with tempfile.TemporaryDirectory() as records:
        held = signal.pthread_sigmask(signal.SIG_BLOCK, _CALLER_SIGNALS)
        root = 0
        try:
            root = _fork_root(
                functools.partial(_map_tree_shards, dataset, fn, num_proc, cache_name, map_kwargs, records), held
            )
            # A signal that landed during the fork raises here, where the root is known and is killed.
            signal.pthread_sigmask(signal.SIG_SETMASK, held)
            with contextlib.suppress(ChildProcessError):  # a caller ignoring SIGCHLD has the kernel reap the root
                os.waitpid(root, 0)
        except BaseException:
            if root:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(root, signal.SIGKILL)
                with contextlib.suppress(ChildProcessError):
                    os.waitpid(root, 0)
            raise
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, held)
        outcomes = sorted(os.listdir(records))
        failed = [name for name in outcomes if name.endswith(".failed")]
        if failed:
            with open(os.path.join(records, failed[0]), "rb") as handle:
                raise pickle.load(handle)
    unchanged = {int(name.partition(".")[0]) for name in outcomes if name.endswith(".unchanged")}
    missing = [rank for rank in range(num_proc) if rank not in unchanged and not os.path.exists(cache_name(rank))]
    if missing:
        raise RuntimeError(
            f"Map shards {missing} of {num_proc} ended with neither a cache file nor an error record: their forked "
            f"processes were killed, most often by the kernel out of memory, or could not write to a full disk. Lower "
            f"the worker count with HALO_DATASET_NUM_PROC, or free space."
        )
    return len(unchanged) == num_proc
