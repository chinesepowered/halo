"""One local parquet file as the memory-mapped ``train`` split ``datasets`` loads it as, converted once to an Arrow
file with each batch decoded while the one before it is written, and published through the dataset cache protocol."""

import hashlib
import itertools
import logging
import multiprocessing
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict, DatasetInfo, Features, Split
from datasets.arrow_writer import ArrowWriter
from datasets.table import MemoryMappedTable

from halo.data.pipeline.coordinated_map import datasets_cache_dir
from halo.data.pipeline.fork_tree import die_with
from halo.data.sources.dataset_cache import publish_cached_download

logger = logging.getLogger(__name__)

# Under the datasets cache, beside the directories ``datasets`` names after its own builders.
_CACHE_SUBDIR = "halo-parquet"
_TRAIN_FILE = "train.arrow"


def _file_version(path: str) -> str:
    """What names one state of the file at ``path`` in every process that reads it: its resolved path and modification
    time, which ``datasets`` keys a local data file's cache on, and its size."""
    stat = os.stat(path)
    identity = f"{os.path.realpath(path)}|{stat.st_size}|{stat.st_mtime_ns}"
    return hashlib.md5(identity.encode()).hexdigest()[:16]


def _convert_to_arrow(path: str, features: Features, destination: str) -> None:
    """Write ``path``'s rows to ``destination``, holding only the batch being written and the one being decoded. The
    parquet decode and the Arrow write both release the GIL, so the next batch decodes on a second thread while this
    one is written."""
    with (
        pq.ParquetFile(path) as parquet,
        ArrowWriter(features=features, path=destination) as writer,
        ThreadPoolExecutor(max_workers=1) as decoder,
    ):
        # Arrow's own pool stays out: handing a batch this small to it costs more than decoding its columns in turn.
        batches = itertools.chain.from_iterable(
            parquet.iter_batches(
                batch_size=datasets.config.DEFAULT_MAX_BATCH_SIZE, row_groups=[group], use_threads=False
            )
            for group in range(parquet.num_row_groups)
        )
        decoding = decoder.submit(next, batches, None)
        while (batch := decoding.result()) is not None:
            decoding = decoder.submit(next, batches, None)
            writer.write_table(pa.Table.from_batches([batch]))
        writer.finalize()


def _convert_in_child(parent: int, path: str, features: Features, destination: str) -> None:
    """:func:`_convert_to_arrow` in a forked child that dies with ``parent``, as a fork tree's processes do."""
    die_with(parent)
    _convert_to_arrow(path, features, destination)


def _convert_beside(path: str, features: Features, destination: str, alongside: Callable[[], None]) -> None:
    """:func:`_convert_to_arrow` in a forked child while this process runs ``alongside``, work that may hold the GIL
    the conversion's threads would wait for. A child that fails has printed its traceback; the conversion then runs
    again here, to raise what a conversion in this process raises. With no process to fork, it converts here and
    leaves ``alongside`` to whoever needs its result."""
    child = multiprocessing.get_context("fork").Process(
        target=_convert_in_child, args=(os.getpid(), path, features, destination), daemon=True
    )
    try:
        child.start()
    except OSError as error:
        logger.warning("Could not fork a process to convert %s (%s); converting in this process.", path, error)
        _convert_to_arrow(path, features, destination)
        return
    try:
        alongside()
        child.join()
    finally:
        if child.is_alive():
            child.kill()
            child.join()
    if child.exitcode:
        logger.warning(
            "The child converting %s ended with status %s; converting in this process.", path, child.exitcode
        )
        _convert_to_arrow(path, features, destination)


def load_parquet_file(path: str, alongside: Callable[[], None] | None = None) -> DatasetDict:
    """``path`` as ``load_dataset("parquet", data_files=path)`` returns it: the same rows, features and schema in a
    memory-mapped ``train`` split; a file without rows raises. The converted file is published once per state of the
    source, in a directory and under a fingerprint named after :func:`_file_version`, so every rank and every rerun
    reads one file under one fingerprint until the source changes. ``alongside``, when given, runs in this process
    while a forked child converts the file; a load that finds the file converted runs nothing, and without it nothing
    forks."""
    with pq.ParquetFile(path) as parquet:
        if parquet.metadata.num_rows == 0:
            raise ValueError(f"{path} is a parquet file without rows; point the source at one that holds the dataset.")
        features = Features.from_arrow_schema(parquet.schema_arrow)
    version = _file_version(path)
    target = os.path.join(datasets_cache_dir(), _CACHE_SUBDIR, version)
    os.makedirs(os.path.dirname(target), exist_ok=True)

    def convert_into(directory: str) -> None:
        os.makedirs(directory)
        destination = os.path.join(directory, _TRAIN_FILE)
        if alongside is None:
            _convert_to_arrow(path, features, destination)
        else:
            _convert_beside(path, features, destination, alongside)

    publish_cached_download(
        target, f"{target}.lock", path, convert_into, live_fingerprint=None, fresh_fingerprint=lambda: None
    )
    train = Dataset(
        arrow_table=MemoryMappedTable.from_file(os.path.join(target, _TRAIN_FILE)),
        info=DatasetInfo(features=features),
        split=Split.TRAIN,
        fingerprint=version,
    )
    return DatasetDict({"train": train})
