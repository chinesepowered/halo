#!/usr/bin/env python
"""A raw-text map cuts its worker shards at near-equal text bytes into a directory of their own, holding the rows the
plain map holds in its format. A complete set cut at the map's weights loads at any worker count, ahead of
``datasets``' own shard files of the map; those win over a partial set, which is completed only at its own count and
cuts, so no set is ever completed at bounds it was not cut at."""

import glob
import os

import numpy as np
import pytest
from datasets import Dataset, DatasetDict

from halo.data.pipeline import fork_tree
from halo.data.pipeline.coordinated_map import coordinated_map
from halo.data.pipeline.text_rows import text_byte_lengths
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.models import QWEN3_0_6B
from tests.common.tokenizers import load_cached_tokenizer

_WORKERS = 4

# A heavy first quarter: equal-row shards would leave shard 0 with nearly all the text.
_TEXTS = ["é" * 400] * 100 + ["ab"] * 300

_WEIGHTS = np.array([len(text.encode()) for text in _TEXTS])


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))


def _counted(batch):
    return {"n": [len(text) for text in batch["text"]]}


def _map(dataset, num_proc=_WORKERS, row_weights=_WEIGHTS, fn=_counted):
    return coordinated_map(
        dataset, fn, desc="weighted", num_proc=num_proc, batched=True, remove_columns=["text"], row_weights=row_weights
    )


def _weighted_files(tmp_path) -> list[str]:
    return sorted(glob.glob(str(tmp_path / "**" / "*.weighted" / "*.arrow"), recursive=True))


def _cache_files(dataset: Dataset) -> list[str]:
    return [cache_file["filename"] for cache_file in dataset.cache_files]


@pytest.mark.parametrize(
    ("weights", "num_proc"),
    [
        (np.random.default_rng(0).integers(0, 5000, 1000), 16),
        (np.zeros(50, dtype=np.int64), 8),
        (np.array([10**9] + [1] * 20), 4),
        (np.array([1] * 20 + [10**9]), 4),
        (np.array([7, 0, 3, 9]), 4),
        (_WEIGHTS, _WORKERS),
    ],
    ids=["random", "weightless", "heavy-first", "heavy-last", "a-row-each", "heavy-quarter"],
)
def test_the_cuts_hold_a_row_each_at_near_equal_weight(weights, num_proc):
    bounds = fork_tree._weighted_bounds(weights, num_proc)

    assert bounds[0] == 0 and bounds[-1] == len(weights) and len(bounds) == num_proc + 1
    assert all(low < high for low, high in zip(bounds, bounds[1:], strict=False)), "a shard holds no row"
    # Each row counts its weight plus one; no shard passes its share by more than the heaviest row.
    costs = np.asarray(weights, dtype=np.int64) + 1
    shard_costs = [costs[low:high].sum() for low, high in zip(bounds, bounds[1:], strict=False)]
    assert max(shard_costs) <= costs.sum() / num_proc + costs.max()


def test_a_weighted_map_holds_the_plain_rows_in_shards_of_near_equal_text(tmp_path):
    rows = Dataset.from_dict({"text": _TEXTS})
    plain = coordinated_map(rows, _counted, desc="plain", num_proc=_WORKERS, batched=True, remove_columns=["text"])

    weighted = _map(rows)

    assert weighted["n"] == plain["n"]
    files = _weighted_files(tmp_path)
    assert _cache_files(weighted) == files
    sizes = [Dataset.from_file(path).num_rows for path in files]
    assert len(sizes) == _WORKERS and sum(sizes) == len(_TEXTS)
    bounds = np.cumsum([0, *sizes])
    text = [_WEIGHTS[low:high].sum() for low, high in zip(bounds, bounds[1:], strict=False)]
    assert max(text) <= _WEIGHTS.sum() / _WORKERS + _WEIGHTS.max(), f"shards of unequal text: {text}"


def test_a_weighted_map_keeps_the_format_the_plain_map_keeps():
    rows = Dataset.from_dict({"text": _TEXTS}).with_format("numpy")
    plain = coordinated_map(rows, _counted, desc="plain", num_proc=_WORKERS, batched=True, remove_columns=["text"])

    weighted = _map(rows)

    assert weighted.format == plain.format and weighted.format["type"] == "numpy"
    assert weighted["n"] == plain["n"]


def test_a_complete_set_loads_at_any_worker_count_without_forking(monkeypatch, tmp_path):
    rows = Dataset.from_dict({"text": _TEXTS})
    expected = _map(rows)["n"]
    files = _weighted_files(tmp_path)
    monkeypatch.delattr(os, "fork")

    for num_proc in (_WORKERS, 2, 1, None):
        loaded = _map(rows, num_proc=num_proc)
        assert loaded["n"] == expected
        assert _cache_files(loaded) == files, f"num_proc={num_proc} mapped instead of loading the set"


def test_a_partial_set_is_completed_at_its_own_cuts(tmp_path):
    rows = Dataset.from_dict({"text": _TEXTS})
    expected = _map(rows)["n"]
    files = _weighted_files(tmp_path)
    kept = {path: os.stat(path).st_ino for path in files[:1] + files[2:]}
    os.remove(files[1])

    completed = _map(rows)

    assert completed["n"] == expected
    assert _weighted_files(tmp_path) == files and _cache_files(completed) == files
    assert {path: os.stat(path).st_ino for path in kept} == kept, "a shard the earlier run wrote was mapped again"


@pytest.mark.parametrize("partial", [False, True], ids=["complete", "partial"])
def test_a_set_cut_at_other_weights_is_neither_loaded_nor_completed(tmp_path, partial):
    rows = Dataset.from_dict({"text": _TEXTS})
    expected = _map(rows)["n"]
    other_cuts = _weighted_files(tmp_path)
    if partial:
        os.remove(other_cuts[1])

    mapped = _map(rows, row_weights=np.ones(len(_TEXTS), dtype=np.int64))

    assert mapped["n"] == expected
    assert len(_cache_files(mapped)) == _WORKERS and not set(_cache_files(mapped)) & set(other_cuts)


@pytest.mark.parametrize("partial", [False, True], ids=["complete", "partial"])
def test_datasets_own_shard_files_of_the_map_win_only_over_a_partial_set(tmp_path, partial):
    rows = Dataset.from_dict({"text": _TEXTS})
    expected = _map(rows)["n"]
    weighted = _weighted_files(tmp_path)
    if partial:
        os.remove(weighted.pop(1))
    own = _map(rows, row_weights=None)

    mapped = _map(rows)

    assert mapped["n"] == expected
    assert _cache_files(mapped) == (_cache_files(own) if partial else weighted)
    assert _weighted_files(tmp_path) == weighted, "a weighted set was written beside datasets' own"


def test_weights_are_refused_for_a_map_returning_no_rows():
    with pytest.raises(ValueError, match="weights are for a map that returns its rows"):
        _map(Dataset.from_dict({"text": _TEXTS}), fn=lambda batch: None)


def test_weights_are_one_per_row():
    with pytest.raises(ValueError, match="got 3 row weights"):
        _map(Dataset.from_dict({"text": _TEXTS}), row_weights=_WEIGHTS[:3])


def test_weights_are_refused_over_a_dataset_dict():
    splits = DatasetDict({"train": Dataset.from_dict({"text": _TEXTS})})
    with pytest.raises(TypeError, match="row_weights over a DatasetDict"):
        _map(splits)


def test_a_rows_weight_is_its_text_in_utf8_bytes():
    rows = Dataset.from_dict({"text": ["é" * 3, None, "", "abc", "日本"]})

    assert text_byte_lengths(rows, "text").tolist() == [6, 0, 0, 3, 6]
    assert text_byte_lengths(rows.select([4, 0]), "text").tolist() == [6, 6]
    assert text_byte_lengths(rows.select([4, 0, 3]).select(range(1, 3)), "text").tolist() == [6, 3]
    assert text_byte_lengths(rows.shard(num_shards=2, index=1, contiguous=True), "text").tolist() == [3, 6]
    assert text_byte_lengths(rows, "missing").tolist() == [0] * 5
    assert text_byte_lengths(Dataset.from_dict({"text": [1, 2]}), "text").tolist() == [0, 0]
    assert text_byte_lengths(rows.select([]), "text").tolist() == []


def test_a_raw_text_bake_maps_weighted_shards(monkeypatch, tmp_path):
    rows = Dataset.from_dict({"text": _TEXTS})
    tokenizer = load_cached_tokenizer(QWEN3_0_6B)
    baked = {}
    for num_proc in (_WORKERS, 1):  # each in a cache of its own, so neither loads the other's rows
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / str(num_proc)))
        config = PreprocessingConfig(model_name_or_path=QWEN3_0_6B, mode="text", max_length=64, num_proc=num_proc)
        baked[num_proc] = tokenize_dataset(rows, tokenizer, config)["input_ids"]

    assert baked[_WORKERS] == baked[1]
    assert len(_weighted_files(tmp_path / str(_WORKERS))) == _WORKERS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
