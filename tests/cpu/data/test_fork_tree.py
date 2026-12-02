#!/usr/bin/env python
"""A plain multi-worker coordinated map writes its shards from a fork tree that ``datasets`` loads in place of its own
pool. A shard's exception reaches the caller, a killed or signalled tree dies whole without running any of the
caller's code, and a callable returning None keeps the rows, as the pool does."""

import glob
import os
import signal
import time

import datasets
import pytest
from datasets import Dataset

from halo.data.pipeline.coordinated_map import coordinated_map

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


def _signalling_the_tree(row, caller_group):
    if row["x"] == 9:
        assert os.getpgid(0) != caller_group, "the tree shares the caller's process group"
        os.killpg(os.getpgid(0), signal.SIGINT)
    return {"y": row["x"]}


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


def test_a_callable_returning_none_keeps_the_rows():
    assert coordinated_map(_ROWS, _kept, desc="tree", num_proc=_WORKERS)["x"] == _ROWS["x"]


def test_a_killed_shard_stops_the_tree_before_the_caller_raises(tmp_path):
    """The orphaned shards would otherwise write their files after the caller already holds the error."""
    with pytest.raises(RuntimeError, match="neither a cache file nor an error record"):
        coordinated_map(_ROWS, _root_killed, desc="tree", num_proc=_WORKERS)
    time.sleep(2.5)
    assert glob.glob(str(tmp_path / "**" / "*_of_*.arrow"), recursive=True) == []


def test_a_signal_to_the_tree_kills_it_and_nothing_else():
    """A tree process takes SIGINT at its default, in a group of its own: an exception there would run the caller's
    code in a forked copy, and a shared group would interrupt the caller too."""
    raised = None
    try:
        coordinated_map(
            _ROWS, _signalling_the_tree, desc="tree", num_proc=_WORKERS, fn_kwargs={"caller_group": os.getpgid(0)}
        )
    except BaseException as error:  # a KeyboardInterrupt here would mean the signal raised inside the tree
        raised = error
    assert isinstance(raised, RuntimeError) and "neither a cache file nor an error record" in str(raised)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
