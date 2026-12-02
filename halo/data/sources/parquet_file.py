"""One local parquet file as the memory-mapped ``train`` split ``datasets`` loads it as, converted to its Arrow cache
file with each batch decoded while the one before it is written."""

import hashlib
import itertools
import os
from concurrent.futures import ThreadPoolExecutor

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict, DatasetInfo, Features, Split
from datasets.arrow_writer import ArrowWriter
from datasets.table import MemoryMappedTable

from halo.checkpoint.atomic import staged_file
from halo.data.pipeline.coordinated_map import datasets_cache_dir

# Under the datasets cache, beside the directories ``datasets`` names after its own builders.
_CACHE_SUBDIR = "halo-parquet"


def _file_version(path: str) -> str:
    """What names one state of the file at ``path`` in every process that reads it: its resolved path, size and
    modification time, the identity ``datasets`` keys a local data file's cache on."""
    stat = os.stat(path)
    identity = f"{os.path.realpath(path)}|{stat.st_size}|{stat.st_mtime_ns}"
    return hashlib.md5(identity.encode()).hexdigest()[:16]


def _convert_to_arrow(path: str, features: Features, destination: str) -> None:
    """Write ``path``'s rows to ``destination`` in the record batches ``datasets`` cuts, holding only the batch being
    written and the one being decoded. The parquet decode and the Arrow write both release the GIL, so the next batch
    decodes on a second thread while this one is written."""
    with (
        pq.ParquetFile(path) as parquet,
        ArrowWriter(features=features, path=destination) as writer,
        ThreadPoolExecutor(max_workers=1) as decoder,
    ):
        # One row group at a time: a batch read across two would cut the rows where ``datasets`` does not. Arrow's own
        # pool stays out: handing a batch this small to it costs more than decoding its columns in turn.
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


def load_parquet_file(path: str) -> DatasetDict:
    """``path`` as ``load_dataset("parquet", data_files=path)`` returns it: the same rows, features and record batches
    in a memory-mapped ``train`` split; a file without rows raises. The cache file and the fingerprint are named after
    :func:`_file_version`, so every rank and every rerun reads one file under one fingerprint until the source changes;
    the file is published by a rename, so a process that finds it never reads a partial one."""
    with pq.ParquetFile(path) as parquet:
        if parquet.metadata.num_rows == 0:
            raise ValueError(f"{path} is a parquet file without rows; point the source at one that holds the dataset.")
        features = Features.from_arrow_schema(parquet.schema_arrow)
    version = _file_version(path)
    cache_dir = os.path.join(datasets_cache_dir(), _CACHE_SUBDIR)
    cache_file = os.path.join(cache_dir, f"{version}-train.arrow")
    if not os.path.exists(cache_file):
        os.makedirs(cache_dir, exist_ok=True)
        with staged_file(cache_dir, os.path.basename(cache_file), durable=False) as staged:
            _convert_to_arrow(path, features, str(staged))
    train = Dataset(
        arrow_table=MemoryMappedTable.from_file(cache_file),
        info=DatasetInfo(features=features),
        split=Split.TRAIN,
        fingerprint=version,
    )
    return DatasetDict({"train": train})
