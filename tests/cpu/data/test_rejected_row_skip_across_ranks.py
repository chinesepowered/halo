#!/usr/bin/env python
"""Ranks holding different rows agree whether to skip the rejected-row filter, so a rank with nothing to drop cannot
leave a peer alone in the filter's collectives."""

import datetime
import json

import pytest
import torch.distributed as dist
from accelerate import PartialState
from datasets import Dataset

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
