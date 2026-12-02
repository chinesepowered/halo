#!/usr/bin/env python
"""Ranks holding different rows agree whether to skip the rejected-row filter, so a rank with nothing to drop cannot
leave a peer alone in the filter's collectives."""

import datetime
import json
import pathlib

import pytest
import torch.distributed as dist
from accelerate import PartialState
from datasets import Dataset

from halo.data.pipeline import coordinated_map
from halo.data.pipeline.coordinated_map import coordinated_filter_rejected_rows
from tests.common.gloo import run_gloo_ranks

# A presharded corpus: rank 0 holds a row with an all-zero mask, rank 1 none, so alone rank 1 would skip the filter.
_ROWS = {0: ([[1, 2], [3], [4]], [[1, 1], [1], [0]]), 1: ([[5, 6], [7]], [[1, 1], [1]])}


def _filter_rank(rank: int, out_dir: str) -> None:
    PartialState()
    ids, masks = _ROWS[rank]
    kept = coordinated_filter_rejected_rows(Dataset.from_dict({"input_ids": ids, "attention_mask": masks}), num_proc=1)
    dist.barrier()  # the run's next collective, which a rank that skipped alone would reach while its peer filters
    with open(f"{out_dir}/rank{rank}.json", "w") as handle:
        json.dump(kept[:]["input_ids"], handle)


def _unreadable(*args, **kwargs):
    raise OSError("rank 1 cannot read its rows")


def _judging_raises_on_rank_one(rank: int, out_dir: str) -> None:
    PartialState()
    if rank == 1:
        coordinated_map.has_rejected_rows = _unreadable
    ids, masks = _ROWS[rank]
    try:
        coordinated_filter_rejected_rows(Dataset.from_dict({"input_ids": ids, "attention_mask": masks}), num_proc=1)
    except BaseException as error:
        pathlib.Path(out_dir, f"rank{rank}.txt").write_text(f"{type(error).__name__}: {error}")
        raise


def test_a_rank_whose_judgment_raises_takes_its_peers_down(tmp_path):
    """Its peers raise its cause with it, where NCCL would leave them waiting in the reduce of the verdicts and gloo
    reports only a closed connection."""
    with pytest.raises(Exception):  # noqa: B017 - which rank's exception the harness raises is its own choice
        run_gloo_ranks(
            _judging_raises_on_rank_one,
            2,
            str(tmp_path),
            pg_timeout=datetime.timedelta(seconds=30),
            env={"HF_DATASETS_CACHE": str(tmp_path / "cache")},
        )
    assert "rank 1 cannot read its rows" in (tmp_path / "rank0.txt").read_text()
    assert (tmp_path / "rank1.txt").read_text() == "OSError: rank 1 cannot read its rows"


def test_ranks_with_different_rows_filter_together(tmp_path):
    run_gloo_ranks(
        _filter_rank,
        2,
        str(tmp_path),
        pg_timeout=datetime.timedelta(seconds=30),
        env={"HF_DATASETS_CACHE": str(tmp_path / "cache")},
    )

    assert json.loads((tmp_path / "rank0.json").read_text()) == [[1, 2], [3]]
    assert json.loads((tmp_path / "rank1.json").read_text()) == [[5, 6], [7]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
