"""A local parquet file loads as ``datasets`` loads it (rows, order, features, storage types, memory-mapped), under a
fingerprint and a cache directory every process derives alike, and a failed conversion publishes nothing. Given
work to overlap, the conversion runs in a child while that work runs here, as the bake's offered encoder build does."""

import errno
import multiprocessing
import os
import shutil
import signal
import threading
import time
import uuid

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import ClassLabel, Dataset, Features, Value, load_dataset

from halo.data.pipeline.map_cache_key import rank_stable_dataset_id
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, load_input_dataset
from halo.data.sources import parquet_file
from halo.data.sources.loading import load_dataset_from_source
from halo.data.sources.parquet_file import load_parquet_file

ROWS = 2_500


@pytest.fixture(autouse=True)
def datasets_cache(tmp_path, monkeypatch):
    cache = tmp_path / "hf-cache"
    monkeypatch.setenv("HF_DATASETS_CACHE", str(cache))
    return cache


def _table() -> pa.Table:
    """Strings, nulls, a nested list and a struct, a 64-bit offset string and a narrow integer."""
    return pa.table(
        {
            "id": pa.array([f"row-{i}" for i in range(ROWS)]),
            "text": pa.array([None if i % 97 == 0 else "é" * (i % 13) + str(i) for i in range(ROWS)]),
            "long": pa.array([str(i) * 3 for i in range(ROWS)], type=pa.large_string()),
            "small": pa.array([i % 100 for i in range(ROWS)], type=pa.int8()),
            "turns": pa.array([[{"role": "user", "content": str(i)}] * (i % 3) for i in range(ROWS)]),
        }
    )


def _write(path, table: pa.Table | None = None, **kwargs) -> str:
    # Row groups that end off a multiple of the writer's batch, so a batch cut across a group would show.
    pq.write_table(_table() if table is None else table, path, **({"row_group_size": 700} | kwargs))
    return str(path)


def _write_groups(path, sizes: list[int]) -> str:
    """One row group per entry of ``sizes``, in order."""
    table, start = _table(), 0
    with pq.ParquetWriter(str(path), table.schema) as writer:
        for size in sizes:
            writer.write_table(table.slice(start, size), row_group_size=size)
            start += size
    return str(path)


def _reference(path: str, tmp_path) -> Dataset:
    return load_dataset("parquet", data_files=path, cache_dir=str(tmp_path / "reference-cache"))["train"]


def _cache_entries(cache) -> list[str]:
    """What the cache holds besides the lock files: published directories and any publish temp left behind."""
    directory = cache / "halo-parquet"
    return sorted(name for name in os.listdir(directory) if not name.endswith(".lock")) if directory.is_dir() else []


@pytest.mark.parametrize(
    "groups",
    [[700, 700, 700, 400], [300, 2200], [ROWS]],
    ids=["even-groups", "first-group-smaller", "one-group"],
)
def test_rows_features_and_storage_match_datasets_own_load(tmp_path, groups):
    path = _write_groups(tmp_path / "sample.parquet", groups)
    reference = _reference(path, tmp_path)

    loaded = load_dataset_from_source(path)

    assert list(loaded) == ["train"]
    train = loaded["train"]
    assert train.features == reference.features
    assert train.data.schema == reference.data.schema, "a column's storage type or the schema metadata differs"
    assert train.data.table.equals(reference.data.table), "a row, a null or the row order differs"
    assert train.split == reference.split


def test_features_stored_in_the_parquet_schema_are_kept(tmp_path):
    features = Features({"label": ClassLabel(names=["no", "yes"]), "text": Value("string")})
    path = str(tmp_path / "labelled.parquet")
    Dataset.from_dict({"label": [0, 1, 1], "text": ["a", "b", "c"]}, features=features).to_parquet(path)

    train = load_parquet_file(path)["train"]

    assert train.features == _reference(path, tmp_path).features == features


def test_a_parquet_file_without_rows_is_refused(tmp_path, datasets_cache):
    """``datasets`` fails on it too; an empty split published here would reach the bake as a dataset to train on."""
    path = _write(tmp_path / "empty.parquet", _table().slice(0, 0))

    with pytest.raises(FileNotFoundError, match="parquet file without rows"):
        load_dataset_from_source(path)

    assert _cache_entries(datasets_cache) == []


def test_the_split_is_memory_mapped_from_the_datasets_cache(tmp_path, datasets_cache):
    path = _write(tmp_path / "sample.parquet")

    train = load_parquet_file(path)["train"]

    files = [entry["filename"] for entry in train.cache_files]
    published = os.path.dirname(files[0])
    assert len(files) == 1 and os.path.dirname(published) == str(datasets_cache / "halo-parquet")
    assert pa.total_allocated_bytes() < _table().nbytes, "the rows were read into memory"
    assert _cache_entries(datasets_cache) == [os.path.basename(published)], "a publish temp was left behind"


def test_fingerprint_and_cache_name_are_the_same_in_every_cache(tmp_path, monkeypatch):
    """Two nodes with their own caches, or two launches: one fingerprint and one cache file name."""
    path = _write(tmp_path / "sample.parquet")

    first = load_parquet_file(path)["train"]
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "another-node-cache"))
    second = load_parquet_file(path)["train"]

    assert first._fingerprint == second._fingerprint
    published = [os.path.basename(os.path.dirname(train.cache_files[0]["filename"])) for train in (first, second)]
    assert published[0] == published[1]


def test_a_second_load_reads_the_published_file_and_keys_alike(tmp_path, monkeypatch):
    """What a peer rank does after the load rank: no second conversion, and one coordinated-map key."""
    path = _write(tmp_path / "sample.parquet")
    first = load_parquet_file(path)["train"]

    def refuse(*args, **kwargs):
        raise AssertionError("the published cache file was converted again")

    monkeypatch.setattr(parquet_file, "_convert_to_arrow", refuse)
    second = load_parquet_file(path)["train"]

    assert second.data.table.equals(first.data.table)
    assert rank_stable_dataset_id(second) == rank_stable_dataset_id(first)
    assert second._fingerprint == first._fingerprint


def test_a_rewritten_file_gets_a_new_fingerprint_and_its_own_rows(tmp_path):
    """A stale cache file served under the old key would train on the old rows and reuse their maps."""
    path = _write(tmp_path / "sample.parquet")
    first = load_parquet_file(path)["train"]
    changed = _table().set_column(0, "id", pa.array([f"new-{i}" for i in range(ROWS)]))
    _write(path, changed)
    os.utime(path, ns=(os.stat(path).st_atime_ns, os.stat(path).st_mtime_ns + 1_000_000))

    second = load_parquet_file(path)["train"]

    assert second._fingerprint != first._fingerprint
    assert rank_stable_dataset_id(second) != rank_stable_dataset_id(first)
    assert second["id"][:2] == ["new-0", "new-1"]


def test_a_file_rewritten_to_another_size_under_its_old_mtime_gets_its_own_rows(tmp_path):
    """A copy tool that restores the modification time leaves the size to tell the two states apart."""
    path = _write(tmp_path / "sample.parquet")
    first = load_parquet_file(path)["train"]
    stamp = os.stat(path)
    _write(path, _table().slice(0, ROWS // 2))
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

    second = load_parquet_file(path)["train"]

    assert second._fingerprint != first._fingerprint
    assert len(second) == ROWS // 2


def test_a_copy_at_another_path_is_its_own_source_and_a_symlink_is_its_target(tmp_path):
    path = _write(tmp_path / "sample.parquet")
    copy = shutil.copy2(path, tmp_path / "copy.parquet")
    link = tmp_path / "link.parquet"
    link.symlink_to(path)

    fingerprints = [load_parquet_file(str(source))["train"]._fingerprint for source in (path, copy, link)]

    assert fingerprints[0] != fingerprints[1], "two files that differ only in their path share one cache"
    assert fingerprints[0] == fingerprints[2], "a symlink converts its target a second time"


def test_a_large_row_group_decodes_a_bounded_batch_at_a_time(tmp_path, monkeypatch):
    """Two batches in memory at most: a row group is never decoded whole."""
    path = _write_groups(tmp_path / "sample.parquet", [ROWS])
    decoded = []
    decode = pq.ParquetFile.iter_batches

    def recording(self, *args, **kwargs):
        for batch in decode(self, *args, **kwargs):
            decoded.append(batch.num_rows)
            yield batch

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", recording)

    load_parquet_file(path)

    assert sum(decoded) == ROWS
    assert max(decoded) <= datasets.config.DEFAULT_MAX_BATCH_SIZE < ROWS


def test_a_crashed_conversion_is_swept_and_never_served(tmp_path, datasets_cache):
    """A writer killed mid-conversion leaves its publish temp; the next load converts afresh and reaps it."""
    path = _write(tmp_path / "sample.parquet")
    version = parquet_file._file_version(path)
    orphan = datasets_cache / "halo-parquet" / f"{version}.tmp-{uuid.uuid4().hex}"
    orphan.mkdir(parents=True)
    (orphan / "train.arrow").write_bytes(b"half a file")
    day_ago = time.time() - 2 * 24 * 60 * 60
    os.utime(orphan, (day_ago, day_ago))

    train = load_parquet_file(path)["train"]

    assert len(train) == ROWS
    assert _cache_entries(datasets_cache) == [version]


def test_a_truncated_file_raises_and_publishes_nothing(tmp_path, datasets_cache):
    path = _write(tmp_path / "sample.parquet")
    with open(path, "r+b") as handle:
        handle.truncate(os.path.getsize(path) // 2)

    with pytest.raises(FileNotFoundError, match="Could not load dataset from local path"):
        load_dataset_from_source(path)

    assert _cache_entries(datasets_cache) == []


def test_a_failed_decode_stops_the_conversion_and_its_thread(tmp_path, datasets_cache, monkeypatch):
    """A batch that fails to decode must surface, not leave a short cache file a later load would memory-map."""
    path = _write(tmp_path / "sample.parquet")
    threads_before = threading.active_count()
    decode = pq.ParquetFile.iter_batches

    def fail_on_second_batch(self, *args, **kwargs):
        batches = decode(self, *args, **kwargs)
        yield next(batches)
        raise OSError("decode failed")

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", fail_on_second_batch)

    with pytest.raises(OSError, match="decode failed"):
        load_parquet_file(path)

    assert _cache_entries(datasets_cache) == []
    assert threading.active_count() == threads_before


def _await(marker, what: str) -> None:
    deadline = time.monotonic() + 30
    while not marker.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(what)
        time.sleep(0.01)


@pytest.fixture
def overlapped(tmp_path, monkeypatch):
    """Work that waits for the conversion to start, and a conversion that waits for that work to end, recording its
    process: each side finishes only if both run at once. Returns the work and the file naming the converter."""
    started, done, converter = tmp_path / "started", tmp_path / "done", tmp_path / "converter"
    convert = parquet_file._convert_to_arrow

    def convert_once_done(*args):
        started.touch()
        _await(done, "the work did not run while the conversion ran")
        converter.write_text(str(os.getpid()))
        convert(*args)

    def work():
        _await(started, "the conversion did not start before the work ended")
        done.touch()

    monkeypatch.setattr(parquet_file, "_convert_to_arrow", convert_once_done)
    return work, converter


def test_work_alongside_runs_here_while_a_child_converts(tmp_path, datasets_cache, overlapped):
    path = _write(tmp_path / "sample.parquet")
    reference = _reference(path, tmp_path)
    work, converter = overlapped

    train = load_parquet_file(path, alongside=work)["train"]

    assert int(converter.read_text()) != os.getpid(), "the conversion ran in the process that ran the work"
    assert train.data.table.equals(reference.data.table)
    assert len(_cache_entries(datasets_cache)) == 1, "a publish temp was left behind"
    assert multiprocessing.active_children() == []


def test_the_bake_builds_its_offered_encoder_while_its_parquet_input_converts(tmp_path, overlapped, monkeypatch):
    """The preparation tool's own load: the tokenizer load offered the build, the input load runs it beside the
    conversion."""
    path = _write(tmp_path / "sample.parquet")
    work, converter = overlapped
    monkeypatch.setattr(prepare_dataset_tool, "has_offered_encoder_build", lambda: True)
    monkeypatch.setattr(prepare_dataset_tool, "build_offered_encoder", work)

    loaded = load_input_dataset(PrepareDatasetArguments(input=path, output=str(tmp_path / "out")))

    assert int(converter.read_text()) != os.getpid()
    assert len(loaded["train"]) == ROWS


def test_a_bake_with_no_offered_encoder_converts_in_its_own_process(tmp_path, monkeypatch):
    path = _write(tmp_path / "sample.parquet")
    monkeypatch.setattr(prepare_dataset_tool, "has_offered_encoder_build", lambda: False)

    def refuse(*args, **kwargs):
        raise AssertionError("a bake with nothing to overlap asked for a process context")

    monkeypatch.setattr(parquet_file.multiprocessing, "get_context", refuse)

    loaded = load_input_dataset(PrepareDatasetArguments(input=path, output=str(tmp_path / "out")))

    assert len(loaded["train"]) == ROWS


def test_a_conversion_that_fails_in_the_child_raises_its_own_error_here(tmp_path, datasets_cache, monkeypatch):
    """The child can only print what it raised; the caller is owed the error a conversion in its process raises."""
    path = _write(tmp_path / "sample.parquet")
    decode = pq.ParquetFile.iter_batches

    def fail_on_second_batch(self, *args, **kwargs):
        batches = decode(self, *args, **kwargs)
        yield next(batches)
        raise OSError("decode failed")

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", fail_on_second_batch)

    with pytest.raises(OSError, match="decode failed"):
        load_parquet_file(path, alongside=lambda: None)

    assert _cache_entries(datasets_cache) == []
    assert multiprocessing.active_children() == []


def test_interrupted_work_alongside_leaves_no_child_and_no_file(tmp_path, datasets_cache, monkeypatch):
    path = _write(tmp_path / "sample.parquet")

    def interrupt():
        raise KeyboardInterrupt

    monkeypatch.setattr(parquet_file, "_convert_to_arrow", lambda *args: time.sleep(20))
    began = time.monotonic()

    with pytest.raises(KeyboardInterrupt):
        load_parquet_file(path, alongside=interrupt)

    assert time.monotonic() - began < 10, "the work waited for the conversion to end"

    assert multiprocessing.active_children() == []
    assert _cache_entries(datasets_cache) == []


def test_a_child_killed_by_a_signal_is_converted_again_here(tmp_path, datasets_cache, monkeypatch):
    """The kernel's SIGKILL out of memory leaves a partial file: this process converts again rather than publish it."""
    path, here = _write(tmp_path / "sample.parquet"), os.getpid()
    decode, decoded = pq.ParquetFile.iter_batches, []

    def die_in_the_child(self, *args, **kwargs):
        for batch in decode(self, *args, **kwargs):
            decoded.append(batch.num_rows)
            if os.getpid() != here and len(decoded) == 2:
                os.kill(os.getpid(), signal.SIGKILL)
            yield batch

    monkeypatch.setattr(pq.ParquetFile, "iter_batches", die_in_the_child)

    assert len(load_parquet_file(path, alongside=lambda: None)["train"]) == ROWS
    assert len(load_parquet_file(path)["train"]) == ROWS, "the cache holds a partial conversion"


def test_the_work_alongside_runs_in_the_calling_process(tmp_path):
    ran_in = []

    load_parquet_file(_write(tmp_path / "sample.parquet"), alongside=lambda: ran_in.append(os.getpid()))

    assert ran_in == [os.getpid()]


def test_the_shared_source_loader_never_forks(tmp_path, monkeypatch):
    """Training ranks load through it: a fork there would copy a process that holds a GPU context."""

    def refuse(*args, **kwargs):
        raise AssertionError("the shared loader asked for a process context")

    monkeypatch.setattr(parquet_file.multiprocessing, "get_context", refuse)

    assert len(load_dataset_from_source(_write(tmp_path / "sample.parquet"))["train"]) == ROWS


def test_the_converting_child_dies_with_this_process(tmp_path, monkeypatch):
    """Killed here, by SIGKILL or the kernel out of memory, this process must not leave a conversion running."""
    path = _write(tmp_path / "sample.parquet")
    tied = tmp_path / "tied"
    monkeypatch.setattr(parquet_file, "die_with", lambda parent: tied.write_text(str(parent)))

    load_parquet_file(path, alongside=lambda: None)

    assert tied.read_text() == str(os.getpid())


def test_a_failed_fork_converts_here_and_leaves_the_work(tmp_path, monkeypatch, caplog):
    """A pids limit can refuse the fork: the load still returns its rows, and the work stays its caller's."""
    path = _write(tmp_path / "sample.parquet")
    ran = []

    def refuse(self):
        raise OSError(errno.EAGAIN, "Resource temporarily unavailable")

    monkeypatch.setattr(multiprocessing.context.ForkProcess, "start", refuse)

    with caplog.at_level("WARNING", logger=parquet_file.__name__):
        train = load_parquet_file(path, alongside=lambda: ran.append(True))["train"]

    assert train.data.table.equals(_reference(path, tmp_path).data.table)
    assert ran == []
    assert "converting in this process" in caplog.text


def test_nothing_forks_without_work_alongside(tmp_path, monkeypatch):
    """A training rank converts in its own process: a fork there would copy a process that holds a GPU context."""
    path = _write(tmp_path / "sample.parquet")

    def refuse(*args, **kwargs):
        raise AssertionError("a load with no work alongside asked for a process context")

    monkeypatch.setattr(parquet_file.multiprocessing, "get_context", refuse)

    assert len(load_parquet_file(path)["train"]) == ROWS


def test_test_size_cuts_the_same_split_on_every_load(tmp_path, monkeypatch):
    path = _write(tmp_path / "sample.parquet")
    args = PrepareDatasetArguments(input=path, output=str(tmp_path / "out"), test_size=0.1)

    first = load_input_dataset(args)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "another-node-cache"))
    second = load_input_dataset(args)

    assert (len(first["train"]), len(first["test"])) == (ROWS - ROWS // 10, ROWS // 10)
    assert first["test"]["id"] == second["test"]["id"]
    assert first["train"]["id"] == second["train"]["id"]


def test_a_parquet_glob_still_loads_through_datasets(tmp_path):
    """Only one existing file takes the conversion here; a pattern over several keeps ``datasets``' own resolution."""
    for part in ("a", "b"):
        _write(tmp_path / f"part-{part}.parquet")

    loaded = load_dataset_from_source(str(tmp_path / "part-*.parquet"))

    assert len(loaded["train"]) == 2 * ROWS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
