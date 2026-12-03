#!/usr/bin/env python
"""A plain multi-worker coordinated map writes its shards from a fork tree that ``datasets`` loads in place of its own
pool. A shard's exception reaches the caller, a killed shard stops the map at once, the tree dies with its caller
without running any of the caller's code, and a callable returning None keeps the rows, as the pool does."""

import contextlib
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


def _ending(row, how, at=9, pause=0.0, slow_from=0):
    """At row ``at`` (9 sits in shard 1) raise, exit, read stdin or signal this process, as ``how`` says; every other
    row from ``slow_from`` on takes ``pause`` seconds."""
    if row["x"] == at:
        if how == "refused":
            raise ValueError("row refused")
        if how == "unpicklable":
            raise _RowRefused(row["x"], "no assistant turn")
        if how == "exited":
            sys.exit(0)
        if how == "status 3":
            os._exit(3)
        if how == "stdin":
            input()
        os.kill(os.getpid(), how)
    if row["x"] >= slow_from:
        time.sleep(pause)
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


@contextlib.contextmanager
def _mapping_caller(tmp_path, rows, setup=""):
    """A session leader mapping ``rows`` rows on four shards after ``setup``, with the directory its tree records its
    pids in, once every shard has started."""
    pids = tmp_path / "pids"
    pids.mkdir()
    script = (
        "import signal, sys; from datasets import Dataset; from halo.data.pipeline.coordinated_map import "
        f"coordinated_map; from tests.cpu.data.test_fork_tree import _recording_pids; {setup}"
        f"rows = coordinated_map(Dataset.from_dict({{'x': list(range({rows}))}}), _recording_pids, desc='tree', "
        "num_proc=4, fn_kwargs={'pids': sys.argv[1]}); print(len(rows))"
    )
    command = [sys.executable, "-c", script, str(pids)]
    with subprocess.Popen(command, cwd=REPO_ROOT, start_new_session=True, stdout=subprocess.PIPE, text=True) as caller:
        deadline = time.monotonic() + 120
        while len(os.listdir(pids)) < _WORKERS:
            assert time.monotonic() < deadline and caller.poll() is None, "the tree never started"
            time.sleep(0.05)
        yield caller, pids


def test_a_plain_map_forks_its_shards_without_a_pool_and_reuses_them(monkeypatch):
    """Forked processes write the shard files ``datasets`` loads in place of its own pool, and a second run reuses them
    without forking."""
    monkeypatch.delattr(datasets.arrow_dataset.mp, "Pool")
    assert coordinated_map(_ROWS, _added, desc="tree", num_proc=_WORKERS)["y"] == [x + 7 for x in _ROWS["x"]]
    monkeypatch.delattr(os, "fork")
    assert coordinated_map(_ROWS, _added, desc="tree", num_proc=_WORKERS)["y"] == [x + 7 for x in _ROWS["x"]]


@pytest.mark.parametrize(
    ("how", "error", "message"),
    [
        ("refused", ValueError, "^row refused"),
        ("unpicklable", RuntimeError, "^_RowRefused: row 9 refused: no assistant turn"),
        ("exited", RuntimeError, "^SystemExit"),
        ("stdin", EOFError, "^EOF when reading"),
    ],
)
def test_a_shard_error_raises_in_the_caller(how, error, message):
    """With its type, or as its summary where it cannot unpickle or would end the caller as SystemExit would; a shard's
    stdin is /dev/null as a pool worker's is."""
    with pytest.raises(error, match=message) as raised:
        coordinated_map(_ROWS, _ending, desc="tree", num_proc=_WORKERS, fn_kwargs={"how": how})
    assert "in a forked process" in raised.value.__notes__[0] and "_ending" in raised.value.__notes__[0]


def test_a_caller_without_stdin_maps_its_shards():
    """A caller that closed its stdin leaves fd 0 free, so the tree's /dev/null opens as fd 0 itself and stays."""
    script = (
        "import os, sys; from datasets import Dataset; from halo.data.pipeline.coordinated_map import coordinated_map; "
        "from tests.cpu.data.test_fork_tree import _added\n"
        "try:\n    os.fstat(0)\nexcept OSError:\n    pass\nelse:\n    sys.exit('fd 0 is open, so this test proves nothing')\n"
        f"print(list(coordinated_map(Dataset.from_dict({{'x': list(range(32))}}), _added, desc='tree', num_proc={_WORKERS})['y']))"
    )
    done = subprocess.run(
        ["sh", "-c", 'exec "$0" -c "$1" 0<&-', sys.executable, script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == str([x + 7 for x in range(32)])


def test_a_callable_returning_none_keeps_the_rows(monkeypatch):
    monkeypatch.delattr(datasets.arrow_dataset.mp, "Pool")
    assert coordinated_map(_ROWS, lambda row: None, desc="tree", num_proc=_WORKERS)["x"] == _ROWS["x"]


def test_a_killed_root_takes_its_shards_with_it(tmp_path):
    """The root maps shard 0, so killing it at row 2 orphans the shards it forked, which each take 1.6 s and would
    otherwise write their files after the caller already holds the error."""
    killed_root = {"how": signal.SIGKILL, "at": 2, "pause": 0.2, "slow_from": 8}
    with pytest.raises(RuntimeError, match="neither a cache file nor an error record"):
        coordinated_map(_ROWS, _ending, desc="tree", num_proc=_WORKERS, fn_kwargs=killed_root)
    time.sleep(2.5)
    assert glob.glob(str(tmp_path / "**" / "*_of_*.arrow"), recursive=True) == []


@pytest.mark.parametrize(
    ("how", "message"), [(signal.SIGKILL, "was killed by signal 9 "), ("status 3", "exited with status 3 ")]
)
def test_a_shard_that_ends_early_stops_the_map_at_once(how, message):
    """A shard the kernel kills out of memory is reported as the pool reports it, not after the other shards finish:
    shard 1 opens at row 8 and ends there unrecorded, and every other shard takes 16 s."""
    started = time.monotonic()
    with pytest.raises(RuntimeError, match=f"shard 1 of 4 {message}"):
        coordinated_map(_ROWS, _ending, desc="tree", num_proc=_WORKERS, fn_kwargs={"how": how, "at": 8, "pause": 2})
    assert time.monotonic() - started < 10  # wide of a loaded host's startup, well short of the other shards'


def test_a_shards_exception_outranks_its_recorded_end(monkeypatch):
    """A shard that records its exception and is then killed, out of memory say, reports the exception."""
    record = fork_tree._record_outcome

    def record_then_die(records, rank, outcome, payload=b""):
        record(records, rank, outcome, payload)
        if outcome == "failed":
            os.kill(os.getpid(), signal.SIGKILL)

    monkeypatch.setattr(fork_tree, "_record_outcome", record_then_die)
    with pytest.raises(ValueError, match="row refused"):
        coordinated_map(_ROWS, _ending, desc="tree", num_proc=_WORKERS, fn_kwargs={"how": "refused"})


@pytest.mark.parametrize(
    ("number", "handler", "error"),
    [
        (signal.SIGTERM, _interrupt, None),
        (signal.SIGALRM, _interrupt, "KeyboardInterrupt"),
        (signal.SIGINT, signal.default_int_handler, "shard 1 of 4 was killed by signal 2 "),
        (signal.SIGCHLD, signal.SIG_IGN, None),
    ],
    ids=["handled-stop", "timer", "default-ctrl-c", "ignored-sigchld"],
)
def test_the_tree_follows_its_callers_signal_handling(number, handler, error):
    """It ignores a stop signal the caller handles in Python, whose handler would run the caller's code in a forked
    copy, so the map completes. It keeps the caller's handler of a timer, which a fork does not inherit, so that signal
    is the shard's own. Under Python's default SIGINT handler, which only raises KeyboardInterrupt, it dies of Ctrl-C,
    so a map running off the main thread stops too. A caller ignoring SIGCHLD has the kernel reap the root, so its wait
    ends in ChildProcessError once the tree is done, and it gets its shards."""
    held = signal.signal(number, handler)
    try:
        with pytest.raises(RuntimeError, match=error) if error else contextlib.nullcontext():
            rows = coordinated_map(_ROWS, _ending, desc="tree", num_proc=_WORKERS, fn_kwargs={"how": number})
    finally:
        signal.signal(number, held)
    assert error or rows["y"] == _ROWS["x"]


@pytest.mark.parametrize(("target", "number"), [("pid", signal.SIGKILL), ("group", signal.SIGTERM)])
def test_the_tree_dies_with_its_caller(tmp_path, target, number):
    """torchrun tears a rank down with SIGTERM to its process group, then SIGKILL: no shard may outlive it."""
    with _mapping_caller(tmp_path, rows=32) as (caller, pids):
        (os.killpg if target == "group" else os.kill)(caller.pid, number)
    deadline = time.monotonic() + 2
    while not all(_ended(int(pid)) for pid in os.listdir(pids)):
        assert time.monotonic() < deadline, "a tree process outlived its caller"
        time.sleep(0.05)


def test_a_raise_before_the_caller_holds_the_root_leaves_it_unstarted(monkeypatch, tmp_path):
    """Another thread can take a signal the caller blocks, so its handler may raise in the caller as the fork returns,
    before the root's pid is kept and with nothing to kill: the root must exit unstarted, not map and not wait."""
    caller, fork, roots = os.getpid(), fork_tree._flushed_fork, []

    def fork_then_raise():
        child = fork()
        if child and os.getpid() == caller:
            roots.append(child)
            raise KeyboardInterrupt
        return child

    monkeypatch.setattr(fork_tree, "_flushed_fork", fork_then_raise)
    with pytest.raises(KeyboardInterrupt):
        # A quarter second a row: a root left to run writes its first shard two seconds in.
        coordinated_map(
            _ROWS, _ending, desc="tree", num_proc=_WORKERS, fn_kwargs={"how": None, "at": -1, "pause": 0.25}
        )
    deadline = time.monotonic() + 2
    while not _ended(roots[0]) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _ended(roots[0]), "the root is still waiting at the gate"
    assert os.waitstatus_to_exitcode(os.waitpid(roots[0], 0)[1]) == 1
    time.sleep(3)
    assert glob.glob(str(tmp_path / "**" / "*_of_*.arrow"), recursive=True) == []


def test_a_caller_that_outlives_a_group_signal_gets_its_shards(tmp_path):
    """A scheduler's SIGTERM to the whole group, which a caller only logs, leaves the map running."""
    logging = "signal.signal(signal.SIGTERM, lambda number, frame: print('logged', flush=True)); "
    with _mapping_caller(tmp_path, rows=8, setup=logging) as (caller, _):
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
    # A quarter second a row, so a tree left running writes its first shard two seconds in: the check below waits for
    # that, not for the race between the caller's kill and a shard finishing first on a loaded host.
    paced = {"how": None, "at": -1, "pause": 0.25}
    try:
        with pytest.raises(KeyboardInterrupt):
            coordinated_map(_ROWS, _ending, desc="tree", num_proc=_WORKERS, fn_kwargs=paced)
    finally:
        signal.signal(number, held)
    time.sleep(3)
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
