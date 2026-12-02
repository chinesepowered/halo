#!/usr/bin/env python
"""The batched Arrow judgment of rejected rows keeps exactly the rows :func:`is_valid_example` keeps, in order, at every
integer width and list layout, the coordinated filter returns them in the caller's format, and a dataset with nothing
to drop skips the filter."""

import pyarrow as pa
import pytest
from datasets import Dataset, DatasetDict

from halo.data.pipeline import rejected_rows
from halo.data.pipeline.coordinated_map import coordinated_filter_rejected_rows
from halo.data.pipeline.rejected_rows import (
    has_rejected_rows,
    is_batch_judgeable,
    is_valid_example,
    valid_example_mask,
)


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the filter under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


# Every rejection shape beside kept rows: empty and null ids, all-zero, empty and null masks, masks whose zeros sit
# before, after and around their nonzero, an all-zero mask between rows that end and start nonzero, and null values
# inside a list.
_IDS = [[5, 6], [], None, [7], [8, 9, 10], [11], [12], [13, None], [14], [15, 16], [17, 18, 19], [20, 21], [22], [23]]
_MASKS = [[1, 1], [], [1], [0], [0, 0, 1], None, [], [1, 1], [None], [0, 0], [0, 1, 0], [1, 0], [0, 0], [1]]
_KEPT = [0, 4, 5, 7, 10, 11, 13]


def _table(value_type: pa.DataType, list_type=pa.list_, with_mask: bool = True) -> pa.Table:
    columns = {"input_ids": pa.array(_IDS, type=list_type(value_type))}
    if with_mask:
        columns["attention_mask"] = pa.array(_MASKS, type=list_type(value_type))
    return pa.table(columns)


def _row_by_row(table: pa.Table) -> list[bool]:
    return [is_valid_example(row) for row in table.to_pylist()]


@pytest.mark.parametrize("value_type", [pa.int8(), pa.int32(), pa.int64(), pa.uint8()])
@pytest.mark.parametrize("list_type", [pa.list_, pa.large_list])
@pytest.mark.parametrize("with_mask", [True, False])
def test_batch_judgment_matches_the_row_predicate(value_type, list_type, with_mask):
    table = _table(value_type, list_type, with_mask)
    assert valid_example_mask(table).tolist() == _row_by_row(table)


def test_batch_judgment_reads_sliced_and_chunked_columns():
    """A batch is a slice of a multi-chunk table: its list offsets start mid-buffer."""
    table = _table(pa.int32())
    chunked = pa.concat_tables([table.slice(3), table.slice(0, 3), table.slice(2, 5)])
    assert chunked.column("input_ids").num_chunks == 3
    assert valid_example_mask(chunked).tolist() == _row_by_row(chunked)
    assert valid_example_mask(chunked.slice(4, 7)).tolist() == _row_by_row(chunked.slice(4, 7))


def test_filter_keeps_the_row_predicates_rows_in_the_callers_format():
    dataset = Dataset.from_dict({"input_ids": _IDS, "attention_mask": _MASKS, "row": list(range(len(_IDS)))})
    dataset = dataset.with_format("numpy", columns=["input_ids"], output_all_columns=True)

    filtered = coordinated_filter_rejected_rows(dataset, num_proc=4)

    assert filtered.format == dataset.format
    assert filtered.with_format(None)["row"] == _KEPT
    assert filtered.with_format(None)[:] == dataset.with_format(None).filter(is_valid_example)[:]


def test_filter_judges_every_split():
    dataset = Dataset.from_dict({"input_ids": _IDS, "attention_mask": _MASKS, "row": list(range(len(_IDS)))})
    splits = DatasetDict({"train": dataset, "test": dataset.select(range(5))})

    filtered = coordinated_filter_rejected_rows(splits)

    assert filtered["train"]["row"] == _KEPT
    assert filtered["test"]["row"] == [row for row in _KEPT if row < 5]


def test_rejected_row_check_reads_the_datasets_own_rows():
    """Each row as :func:`is_valid_example` judges it, through an indices mapping and across splits."""
    dataset = Dataset.from_dict({"input_ids": _IDS, "attention_mask": _MASKS})

    for row in range(len(_IDS)):
        assert has_rejected_rows(dataset.select([row])) == (row not in _KEPT)
    assert not has_rejected_rows(DatasetDict({"train": dataset.select(_KEPT), "test": dataset.select(_KEPT[:2])}))
    assert has_rejected_rows(DatasetDict({"train": dataset.select(_KEPT), "test": dataset.select([1])}))


def test_rejected_row_check_reads_every_batch(monkeypatch):
    """A split longer than one judged batch is read to its end: a rejected row in a later batch still counts."""
    monkeypatch.setattr(rejected_rows, "_JUDGED_BATCH_ROWS", 2)
    dataset = Dataset.from_dict({"input_ids": _IDS, "attention_mask": _MASKS})

    for row in range(len(_IDS)):
        clean_but_one = dataset.select([*_KEPT, row])
        assert has_rejected_rows(clean_but_one) == (row not in _KEPT)


def test_filter_returns_a_dataset_with_nothing_to_drop_as_it_was():
    """No filter pass, so no cache file and no indices mapping for the later stages to read through."""
    dataset = Dataset.from_dict({"input_ids": _IDS, "attention_mask": _MASKS}).select(_KEPT)
    splits = DatasetDict({"train": dataset, "test": dataset})

    assert coordinated_filter_rejected_rows(dataset) is dataset
    assert coordinated_filter_rejected_rows(splits) is splits


def test_other_row_types_keep_the_row_predicate():
    """Text and message columns carry content tests an offset cannot read, so they stay on the per-row predicate."""
    prompts = Dataset.from_dict({"prompt": ["Say hi", "   ", "", "Count to 3"]})
    assert not is_batch_judgeable(prompts, filter_field="prompt")
    assert not is_batch_judgeable(prompts, filter_field="input_ids")  # a missing column is not an integer list

    filtered = coordinated_filter_rejected_rows(prompts, filter_field="prompt", num_proc=1)

    assert filtered["prompt"] == ["Say hi", "Count to 3"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
