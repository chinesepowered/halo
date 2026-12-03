"""A multi-worker ``Dataset.map``'s shard cache files, written by processes forked in a doubling tree that each map
their shard once they have forked their own children, for ``datasets`` to load as its own pool's output. ``datasets``
forks every pool worker from the parent in turn and starts a manager process before any worker maps a row."""

import contextlib
import ctypes
import glob
import inspect
import os
import pickle
import signal
import sys
import tempfile
import threading
import traceback
from collections.abc import Callable
from typing import NoReturn

import datasets
from datasets import Dataset

# How ``Dataset.map`` names each worker's shard cache file, which it loads back instead of mapping that shard again.
_SHARD_CACHE_SUFFIX = inspect.signature(Dataset.map).parameters["suffix_template"].default

# The signals a scheduler or a terminal sends to stop a whole process group. A tree process ignores each the caller
# handles in Python, since the handler would run the caller's code in a forked copy, except Ctrl-C under Python's
# default handler, which only raises KeyboardInterrupt and so ends a tree process as it ends a pool worker. Every other
# signal keeps the caller's handler: a timer's, for one, comes only from the shard's own timer, as a fork inherits none.
_CALLER_SIGNALS = frozenset({signal.SIGINT, signal.SIGTERM})

# prctl(2)'s option that has the kernel signal a process when the thread that forked it ends.
_PR_SET_PDEATHSIG = 1


def _flushed_fork() -> int:
    """``os.fork`` after flushing Python's output buffers, which the child would otherwise write a second time."""
    sys.stdout.flush()
    sys.stderr.flush()
    return os.fork()


def die_with(parent: int) -> None:
    """Have the kernel kill this freshly forked process once ``parent`` ends, or end it now if ``parent`` has."""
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


def _await_child(child: int, shard: int, num_proc: int, records: str) -> None:
    """Reap ``child``, which maps from ``shard``, and end this process too unless the child exited cleanly, so the
    tree stops at once, as datasets' pool does, instead of after every other shard. Status 1 is a descendant's that
    left its record already; any other end is recorded here, beside the shard's own record of an exception."""
    code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
    try:
        if code < 0 or code > 1:
            how = (
                f"was killed by signal {-code} ({signal.strsignal(-code)})"
                if code < 0
                else f"exited with status {code}"
            )
            ended = RuntimeError(f"Map shard {shard} of {num_proc} {how} before recording how its map ended.")
            if code == -signal.SIGKILL:
                ended.add_note("SIGKILL most often comes from the kernel out of memory: lower HALO_DATASET_NUM_PROC.")
            _record_outcome(records, shard, "ended", pickle.dumps(ended))
    finally:
        if code:
            os._exit(1)


def _map_tree_shards(
    dataset: Dataset,
    fn: Callable,
    num_proc: int,
    cache_name: Callable[[int], str],
    map_kwargs: dict,
    records: str,
    caller: int,
    held: set[signal.Signals],
) -> NoReturn:
    """The tree's root, forked by ``caller`` with every signal blocked, which ``held`` restores: maps shards
    ``[0, num_proc)`` into their cache files, one process per shard, each forking the upper half of its range on, and
    records in ``records`` how each shard that wrote no cache file ended. Every tree process reads ``/dev/null`` as
    stdin, as a pool worker does, and exits whatever is raised."""
    lowest, highest, children, watchers = 0, num_proc, [], []
    try:
        die_with(caller)
        for number in _CALLER_SIGNALS:
            handler = signal.getsignal(number)
            if handler is signal.default_int_handler:
                signal.signal(number, signal.SIG_DFL)
            elif callable(handler):
                signal.signal(number, signal.SIG_IGN)
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)
        devnull = os.open(os.devnull, os.O_RDONLY)
        os.dup2(devnull, 0)
        if devnull:  # a caller that closed its stdin gets /dev/null as fd 0 itself
            os.close(devnull)
        sys.stdin = open(0, closefd=False)  # noqa: SIM115 - the process's stdin until it exits
        signal.pthread_sigmask(signal.SIG_SETMASK, held)
        # As datasets sets for its own workers: an HF tokenizer's thread pool does not survive a fork.
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        while highest - lowest > 1:
            middle, parent = (lowest + highest) // 2, os.getpid()
            child = _flushed_fork()
            if child == 0:
                lowest, children = middle, []
                die_with(parent)
            else:
                children.append((child, middle))
                highest = middle
        # Started once this process forks no more, as a fork copies no thread but the one calling it.
        watchers = [threading.Thread(target=_await_child, args=(*child, num_proc, records)) for child in children]
        for watcher in watchers:
            watcher.start()
        if lowest:  # shard 0's progress bar stands for the map: one per shard would interleave on the terminal
            datasets.disable_progress_bars()
        dataset.shard(num_shards=num_proc, index=lowest, contiguous=True).map(
            fn, cache_file_name=cache_name(lowest), **map_kwargs
        )
        if not os.path.exists(cache_name(lowest)):  # the callable returned None: datasets keeps the shard as it was
            _record_outcome(records, lowest, "unchanged")
    except BaseException as error:
        _record_outcome(records, lowest, "failed", _failure_record(error, f"shard {lowest} of {num_proc}"))
    finally:
        try:
            for watcher in watchers:
                watcher.join()
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(0)


def map_shards_in_fork_tree(
    dataset: Dataset, fn: Callable, num_proc: int, cache_file_name: str, map_kwargs: dict
) -> bool:
    """Write the shard cache files ``dataset.map(fn, num_proc=num_proc, cache_file_name=cache_file_name)`` reads back,
    and return whether every shard kept its rows unchanged (the callable returned None). A shard's exception raises
    here. Every tree process dies with the one that forked it, so the tree never outlives the caller, and whatever ends
    the wait early kills its root, the rest of the tree following it. Any cache file of this map an earlier run left
    stays for ``datasets`` to reuse or complete."""
    num_proc = min(num_proc, len(dataset))
    prefix, extension = os.path.splitext(cache_file_name)
    if num_proc < 2 or glob.glob(f"{glob.escape(prefix)}*{extension}"):
        return False

    def cache_name(rank: int) -> str:
        return prefix + _SHARD_CACHE_SUFFIX.format(rank=rank, num_proc=num_proc) + extension

    # A killed root's shards die a moment after it, so one may still write a record while the directory goes.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as records:
        caller, held = os.getpid(), signal.pthread_sigmask(signal.SIG_BLOCK, ())
        # The root starts once this process holds its pid. Another thread can take a signal this one blocks, and the
        # handler then raises here as the fork returns, before the pid is kept: the gate closes unopened, and the root
        # exits unstarted.
        gate_out, gate_in = os.pipe()
        root = 0
        try:
            # Every signal waits out the fork. A handler may run as the mask changes and raise, so this sits in the try.
            signal.pthread_sigmask(signal.SIG_BLOCK, signal.valid_signals())
            root = _flushed_fork()
            if root == 0:
                try:
                    os.close(gate_in)
                    if os.read(gate_out, 1):
                        os.close(gate_out)
                        _map_tree_shards(dataset, fn, num_proc, cache_name, map_kwargs, records, caller, held)
                finally:
                    os._exit(1)
            os.write(gate_in, b"1")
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
            # The write end first: the mask change can run handlers due during the fork, and a root still at the gate
            # must read EOF whichever of them raises.
            try:
                os.close(gate_in)
            finally:
                try:
                    os.close(gate_out)
                finally:
                    signal.pthread_sigmask(signal.SIG_SETMASK, held)
        outcomes = sorted(os.listdir(records))
        # A shard's own exception says more than its parent's record that it ended.
        failed = [name for suffix in (".failed", ".ended") for name in outcomes if name.endswith(suffix)]
        if failed:
            with open(os.path.join(records, failed[0]), "rb") as handle:
                raise pickle.load(handle)
    unchanged = {int(name.partition(".")[0]) for name in outcomes if name.endswith(".unchanged")}
    missing = [rank for rank in range(num_proc) if rank not in unchanged and not os.path.exists(cache_name(rank))]
    if missing:
        raise RuntimeError(
            f"Map shards {missing} of {num_proc} ended with neither a cache file nor an error record: their forked "
            f"processes were killed, most often by the kernel out of memory or else by a signal, or could not write "
            f"to a full disk. Lower the worker count with HALO_DATASET_NUM_PROC, or free space."
        )
    return len(unchanged) == num_proc
