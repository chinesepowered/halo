#!/usr/bin/env python
"""A plain multi-worker coordinated map writes its shards from a fork tree that ``datasets`` loads in place of its own
pool. A shard's exception reaches the caller, a killed shard stops the map at once, the tree dies with its caller
without running any of the caller's code, and a callable returning None keeps the rows, as the pool does."""

import glob
import os
import pathlib
import signal
import subprocess
import sys
import time

import datasets
import pytest
from datasets import Dataset

from halo.data.pipeline import fork_tree
from halo.data.pipeline.coordinated_map import coordinated_map
from tests.common.repo import REPO_ROOT

_ROWS = Dataset.from_dict({"x": list(range(32))})

_WORKERS = 4


class _RowRefused(Exception):
    """Pickles, but its two required arguments do not come back from the pickle."""

    def __init__(self, row: int, reason: str):
        super().__init__(f"row {row} refused: {reason}")


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))


def _added(row):
    return {"y": row["x"] + 7}


def _refusing(row):
    if row["x"] == 9:
        raise ValueError("row refused")
    return {"y": row["x"]}


def _refusing_unpicklably(row):
    if row["x"] == 9:
        raise _RowRefused(row["x"], "no assistant turn")
    return {"y": row["x"]}


def _kept(row):
    return None


def _root_killed(row):
    """The root maps shard 0, so killing it at row 2 orphans the shards it forked, which each take 1.6 s."""
    if row["x"] == 2:
        os.kill(os.getpid(), signal.SIGKILL)
    if row["x"] >= 8:
        time.sleep(0.2)
    return {"y": row["x"]}


def _shard_ended(row, how):
    """Shard 1 opens at row 8 and ends there unrecorded; every other shard takes 8 s."""
    if row["x"] == 8 and how == "killed":
        os.kill(os.getpid(), signal.SIGKILL)
    elif row["x"] == 8:
        os._exit(3)
    time.sleep(1)
    return {"y": row["x"]}


def _exiting(row):
    if row["x"] == 9:
        sys.exit(0)
    return {"y": row["x"]}


def _reading_stdin(row):
    if row["x"] == 9:
        input()
    return {"y": row["x"]}


def _signalled(row, number):
    if row["x"] == 9:
        os.kill(os.getpid(), number)
    return {"y": row["x"]}


def _interrupt(number, frame):
    raise KeyboardInterrupt


def _recording_pids(row, pids):
    """Eight seconds a shard, so a process left running is still mapping well after its caller died."""
    pathlib.Path(pids, str(os.getpid())).touch()
    time.sleep(1)
    return {"y": row["x"]}


def _ended(pid: int) -> bool:
    """Gone, or a zombie nobody reaps: a container's init may not."""
    try:
        return pathlib.Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


def _await_tree(caller: subprocess.Popen, pids: pathlib.Path) -> None:
    deadline = time.monotonic() + 120
    while len(os.listdir(pids)) < _WORKERS:
        assert time.monotonic() < deadline and caller.poll() is None, "the tree never started"
        time.sleep(0.05)


def _refused(*args, **kwargs):
    raise AssertionError("this map was to start no worker pool and fork nothing")


def test_a_plain_map_forks_its_shards_without_a_pool_and_reuses_them(monkeypatch):
    """Forked processes write the shard files ``datasets`` loads in place of its own pool, and a second run reuses them
    without forking."""
    monkeypatch.setattr(datasets.arrow_dataset.mp, "Pool", _refused)
    assert coordinated_map(_ROWS, _added, desc="tree", num_proc=_WORKERS)["y"] == [x + 7 for x in _ROWS["x"]]
    monkeypatch.setattr(os, "fork", _refused)
    assert coordinated_map(_ROWS, _added, desc="tree", num_proc=_WORKERS)["y"] == [x + 7 for x in _ROWS["x"]]


def test_a_shard_error_raises_in_the_caller_with_its_type():
    with pytest.raises(ValueError, match="row refused") as raised:
        coordinated_map(_ROWS, _refusing, desc="tree", num_proc=_WORKERS)
    assert "in a forked process" in raised.value.__notes__[0]


def test_an_error_that_cannot_unpickle_comes_back_as_its_summary():
    with pytest.raises(RuntimeError, match="_RowRefused: row 9 refused: no assistant turn") as raised:
        coordinated_map(_ROWS, _refusing_unpicklably, desc="tree", num_proc=_WORKERS)
    assert "_refusing_unpicklably" in raised.value.__notes__[0]


def test_a_callable_returning_none_keeps_the_rows(monkeypatch):
    monkeypatch.setattr(datasets.arrow_dataset.mp, "Pool", _refused)
    assert coordinated_map(_ROWS, _kept, desc="tree", num_proc=_WORKERS)["x"] == _ROWS["x"]


def test_a_killed_root_takes_its_shards_with_it(tmp_path):
    """The orphaned shards would otherwise write their files after the caller already holds the error."""
    with pytest.raises(RuntimeError, match="neither a cache file nor an error record"):
        coordinated_map(_ROWS, _root_killed, desc="tree", num_proc=_WORKERS)
    time.sleep(2.5)
    assert glob.glob(str(tmp_path / "**" / "*_of_*.arrow"), recursive=True) == []


@pytest.mark.parametrize(("fn", "expected"), [(_exiting, "RuntimeError: SystemExit"), (_reading_stdin, "EOFError")])
def test_a_shard_can_neither_end_nor_stall_the_caller(fn, expected):
    """A shard's SystemExit comes back as an error, and its stdin is /dev/null as a pool worker's is."""
    with pytest.raises(BaseException) as raised:
        coordinated_map(_ROWS, fn, desc="tree", num_proc=_WORKERS)
    assert f"{type(raised.value).__name__}: {raised.value}".startswith(expected)


@pytest.mark.parametrize(
    ("how", "message"), [("killed", "was killed by signal 9 "), ("exited", "exited with status 3 ")]
)
def test_a_shard_that_ends_early_stops_the_map_at_once(how, message):
    """A shard the kernel kills out of memory is reported as the pool reports it, not after the other shards finish."""
    started = time.monotonic()
    with pytest.raises(RuntimeError, match=f"shard 1 of 4 {message}"):
        coordinated_map(_ROWS, _shard_ended, desc="tree", num_proc=_WORKERS, fn_kwargs={"how": how})
    assert time.monotonic() - started < 6


def test_a_shards_exception_outranks_its_recorded_end(monkeypatch):
    """A shard that records its exception and is then killed, out of memory say, reports the exception."""
    record = fork_tree._record_outcome

    def record_then_die(records, rank, outcome, payload=b""):
        record(records, rank, outcome, payload)
        if outcome == "failed":
            os.kill(os.getpid(), signal.SIGKILL)

    monkeypatch.setattr(fork_tree, "_record_outcome", record_then_die)
    with pytest.raises(ValueError, match="row refused"):
        coordinated_map(_ROWS, _refusing, desc="tree", num_proc=_WORKERS)


def test_a_shard_ignores_a_stop_signal_its_caller_handles_in_python():
    """The caller's handler would run the caller's code in a forked copy: the caller decides, and the map completes."""
    held = signal.signal(signal.SIGTERM, _interrupt)
    try:
        rows = coordinated_map(_ROWS, _signalled, desc="tree", num_proc=_WORKERS, fn_kwargs={"number": signal.SIGTERM})
    finally:
        signal.signal(signal.SIGTERM, held)
    assert rows["y"] == _ROWS["x"]


def test_a_shard_keeps_its_callers_timer_handler():
    """A fork inherits no timer, so a timer's signal comes from the shard's own, and the caller's handler serves it."""
    held = signal.signal(signal.SIGALRM, _interrupt)
    try:
        with pytest.raises(RuntimeError, match="KeyboardInterrupt"):
            coordinated_map(_ROWS, _signalled, desc="tree", num_proc=_WORKERS, fn_kwargs={"number": signal.SIGALRM})
    finally:
        signal.signal(signal.SIGALRM, held)


def test_a_shard_dies_of_ctrl_c_as_a_pool_worker_does():
    """Python's default SIGINT handler only raises KeyboardInterrupt, so a map running off the main thread stops too."""
    held = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(RuntimeError, match=r"shard 1 of 4 was killed by signal 2 "):
            coordinated_map(_ROWS, _signalled, desc="tree", num_proc=_WORKERS, fn_kwargs={"number": signal.SIGINT})
    finally:
        signal.signal(signal.SIGINT, held)


@pytest.mark.parametrize(("target", "number"), [("pid", signal.SIGKILL), ("group", signal.SIGTERM)])
def test_the_tree_dies_with_its_caller(tmp_path, target, number):
    """torchrun tears a rank down with SIGTERM to its process group, then SIGKILL: no shard may outlive it."""
    pids = tmp_path / "pids"
    pids.mkdir()
    script = (
        "import sys; from datasets import Dataset; from halo.data.pipeline.coordinated_map import coordinated_map; "
        "from tests.cpu.data.test_fork_tree import _recording_pids; "
        "coordinated_map(Dataset.from_dict({'x': list(range(32))}), _recording_pids, desc='tree', num_proc=4, "
        "fn_kwargs={'pids': sys.argv[1]})"
    )
    with subprocess.Popen([sys.executable, "-c", script, str(pids)], cwd=REPO_ROOT, start_new_session=True) as caller:
        _await_tree(caller, pids)
        (os.killpg if target == "group" else os.kill)(caller.pid, number)
    deadline = time.monotonic() + 2
    while not all(_ended(int(pid)) for pid in os.listdir(pids)):
        assert time.monotonic() < deadline, "a tree process outlived its caller"
        time.sleep(0.05)


def test_a_caller_that_outlives_a_group_signal_gets_its_shards(tmp_path):
    """A scheduler's SIGTERM to the whole group, which a caller only logs, leaves the map running."""
    pids = tmp_path / "pids"
    pids.mkdir()
    script = (
        "import signal, sys; from datasets import Dataset; from halo.data.pipeline.coordinated_map import "
        "coordinated_map; from tests.cpu.data.test_fork_tree import _recording_pids; "
        "signal.signal(signal.SIGTERM, lambda number, frame: print('logged', flush=True)); "
        "rows = coordinated_map(Dataset.from_dict({'x': list(range(8))}), _recording_pids, desc='tree', num_proc=4, "
        "fn_kwargs={'pids': sys.argv[1]}); print(len(rows))"
    )
    with subprocess.Popen(
        [sys.executable, "-c", script, str(pids)],
        cwd=REPO_ROOT,
        start_new_session=True,
        stdout=subprocess.PIPE,
        text=True,
    ) as caller:
        _await_tree(caller, pids)
        os.killpg(caller.pid, signal.SIGTERM)
        output, _ = caller.communicate(timeout=120)
    assert caller.returncode == 0 and output.split() == ["logged", "8"], output


@pytest.mark.parametrize(
    ("number", "handler"), [(signal.SIGINT, signal.default_int_handler), (signal.SIGUSR1, _interrupt)]
)
def test_a_signal_during_the_fork_stops_the_tree(monkeypatch, tmp_path, number, handler):
    """A raising handler due while the caller forks the root runs once the fork returns, and the root dies with the
    raise, whichever signal it answers."""
    caller, fork = os.getpid(), fork_tree._flushed_fork

    def interrupted_fork():
        child = fork()
        if child and os.getpid() == caller:
            os.kill(caller, number)
        return child

    monkeypatch.setattr(fork_tree, "_flushed_fork", interrupted_fork)
    held = signal.signal(number, handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            coordinated_map(_ROWS, _added, desc="tree", num_proc=_WORKERS)
    finally:
        signal.signal(number, held)
    time.sleep(1)  # left running, the tree would write every shard in a fraction of that
    assert glob.glob(str(tmp_path / "**" / "*_of_*.arrow"), recursive=True) == []


def test_a_signal_as_the_caller_blocks_its_signals_leaves_its_mask(monkeypatch):
    """CPython runs a pending handler right after it changes the mask, so a Ctrl-C then raises from the block itself."""
    before, block = signal.pthread_sigmask(signal.SIG_BLOCK, ()), signal.pthread_sigmask

    def interrupted_block(how, signals):
        held = block(how, signals)
        if how == signal.SIG_BLOCK and signals:
            raise KeyboardInterrupt
        return held

    monkeypatch.setattr(signal, "pthread_sigmask", interrupted_block)
    try:
        with pytest.raises(KeyboardInterrupt):
            coordinated_map(_ROWS, _added, desc="tree", num_proc=_WORKERS)
        after = block(signal.SIG_BLOCK, ())
    finally:
        block(signal.SIG_SETMASK, before)
    assert after == before


def test_a_caller_ignoring_sigchld_gets_its_shards():
    """The kernel reaps the root of such a caller, so the wait ends in ChildProcessError once the tree is done."""
    held = signal.signal(signal.SIGCHLD, signal.SIG_IGN)
    try:
        assert coordinated_map(_ROWS, _added, desc="tree", num_proc=_WORKERS)["y"] == [x + 7 for x in _ROWS["x"]]
    finally:
        signal.signal(signal.SIGCHLD, held)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
