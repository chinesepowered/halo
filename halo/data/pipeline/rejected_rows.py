"""The rows a row map emits for a dropped row, the predicate dropping them, and the report of what a filter dropped."""

import logging
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict

from halo.runtime.ranks import is_local_main_process

logger = logging.getLogger(__name__)

# The dropped share of a corpus past which the drop is a likely config bug, reported as a WARNING.
_HIGH_REJECTION_WARN_FRACTION = 0.5

# Rows judged at once while checking a whole split, which bounds the memory one judgment takes.
_JUDGED_BATCH_ROWS = 100_000


def build_rejection_row(tokenizer=None, **tokenizer_kwargs) -> dict[str, list]:
    """The typed row a tokenizing map emits for a dropped row, each column a one-element list of the real type. Never
    ``None`` or ``[]``: a worker whose first batch is all rejected would infer a ``null`` column and fail casting the
    real batches. :func:`is_valid_example` drops it on the ``[0]`` attention mask."""
    if tokenizer is None:
        return {"input_ids": [0], "attention_mask": [0]}
    sample = tokenizer("sample", **tokenizer_kwargs)
    return {key: [0] if key == "attention_mask" else (list(values[:1]) or [0]) for key, values in sample.items()}


def _blank_text(content: Any) -> Any:
    """``content`` with its text emptied, in its own shape; a non-text part stays content-bearing, so is refused."""
    if not isinstance(content, list):
        return ""
    if any(part.get("type") != "text" for part in content):
        raise ValueError(f"Only text content can be blanked, got parts of type {[p.get('type') for p in content]}.")
    return [{**part, "text": ""} for part in content]


def blank_conversation(messages: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """``messages`` with all text blanked, or one blank user turn. Keys and shapes stay, matching the Arrow struct."""
    if not messages:
        return [{"role": "user", "content": ""}]
    return [{**message, "content": _blank_text(message.get("content"))} for message in messages]


def is_content_bearing(value: Any) -> bool:
    """Not ``None``, a blank string or an empty list; a message or text-part list only when some text is non-blank."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        if not value:
            return False
        if all(isinstance(item, dict) and ("role" in item or "content" in item) for item in value):
            return any(is_content_bearing(item.get("content")) for item in value)
        if all(isinstance(item, dict) and item.get("type") == "text" for item in value):
            return any(is_content_bearing(item.get("text")) for item in value)
    return True


def is_valid_example(row: dict[str, Any], filter_field: str = "input_ids") -> bool:
    """A content-bearing ``filter_field`` and an ``attention_mask``, where present, that is not all zero."""
    if not is_content_bearing(row.get(filter_field)):
        return False
    mask = row.get("attention_mask")
    return mask is None or any(mask)


def _is_integer_list_column(split: Dataset, column: str) -> bool:
    schema = split.data.schema
    if schema.get_field_index(column) < 0:
        return False
    column_type = schema.field(column).type
    return (pa.types.is_list(column_type) or pa.types.is_large_list(column_type)) and pa.types.is_integer(
        column_type.value_type
    )


def _splits(dataset: Dataset | DatasetDict) -> list[Dataset]:
    return list(dataset.values()) if isinstance(dataset, DatasetDict) else [dataset]


def is_batch_judgeable(dataset: Dataset | DatasetDict, filter_field: str = "input_ids") -> bool:
    """Whether :func:`valid_example_mask` judges ``dataset`` as :func:`is_valid_example` does: in every split
    ``filter_field`` and any ``attention_mask`` are integer lists, whose content-bearing test is a non-empty list."""
    return all(
        _is_integer_list_column(split, filter_field)
        and ("attention_mask" not in split.column_names or _is_integer_list_column(split, "attention_mask"))
        for split in _splits(dataset)
    )


def _holds_nonzero_counted(lists: pa.ChunkedArray, lengths: np.ndarray) -> np.ndarray:
    """Per row of ``lengths`` values, whether fewer of them are zero than it holds, a null value counting as zero."""
    values = pc.fill_null(pc.list_flatten(lists), 0).to_numpy(zero_copy_only=False)
    zero_rows = np.searchsorted(np.cumsum(lengths), np.flatnonzero(values == 0), side="right")
    return np.bincount(zero_rows, minlength=len(lengths)) < lengths


def _holds_nonzero(lists: pa.ChunkedArray) -> np.ndarray:
    """Per row, ``any(row)``: ``False`` for an empty or null list, and a null value counts as zero. A row whose first
    value is nonzero holds one, so only the rows that open on a zero are read value by value."""
    lengths = pc.fill_null(pc.list_value_length(lists), 0).to_numpy()
    opened = lengths > 0
    holds = np.zeros(len(lengths), dtype=bool)
    holds[opened] = pc.fill_null(pc.list_flatten(pc.list_slice(lists, 0, 1)), 0).to_numpy(zero_copy_only=False) != 0
    unsure = np.flatnonzero(opened & ~holds)
    if unsure.size:  # an empty take still costs a few Arrow calls per batch
        holds[unsure] = _holds_nonzero_counted(lists.take(unsure), lengths[unsure])
    return holds


def valid_example_mask(batch: pa.Table, filter_field: str = "input_ids") -> np.ndarray:
    """:func:`is_valid_example` for each row of a batch :func:`is_batch_judgeable` accepts, read off its Arrow list
    offsets."""
    lengths = pc.list_value_length(batch.column(filter_field))
    keep = pc.fill_null(pc.greater(lengths, 0), False).to_numpy(zero_copy_only=False)
    if "attention_mask" in batch.column_names:
        mask = batch.column("attention_mask")
        keep &= pc.is_null(mask).to_numpy(zero_copy_only=False) | _holds_nonzero(mask)
    return keep


def has_rejected_rows(dataset: Dataset | DatasetDict, filter_field: str = "input_ids") -> bool:
    """Whether :func:`is_valid_example` rejects any row of a dataset :func:`is_batch_judgeable` accepts, judged
    :data:`_JUDGED_BATCH_ROWS` rows at a time up to the first it rejects."""
    for split in _splits(dataset):
        columns = [column for column in (filter_field, "attention_mask") if column in split.column_names]
        batches = split.select_columns(columns).with_format("arrow").iter(batch_size=_JUDGED_BATCH_ROWS)
        if not all(valid_example_mask(batch, filter_field).all() for batch in batches):
            return True
    return False


def dataset_total_size(dataset: Dataset | DatasetDict) -> int:
    if isinstance(dataset, Dataset):
        return len(dataset)
    return sum(len(ds) for ds in dataset.values())


def report_rejected_rows(original_size: int, kept_size: int, context: str) -> None:
    """A WARNING past :data:`_HIGH_REJECTION_WARN_FRACTION`, as a vanishing corpus is a config bug; INFO below."""
    if not is_local_main_process():
        return
    rejected = original_size - kept_size
    fraction = rejected / original_size if original_size > 0 else 0.0
    message = f"Filtered out {rejected}/{original_size} examples ({100 * fraction:.1f}%) rejected during {context}"
    if fraction >= _HIGH_REJECTION_WARN_FRACTION:
        logger.warning(
            f"{message}. A rejection rate this high usually means a config bug — an "
            f"assistant_message_template that never matches the rendered turns, a wrong "
            f"conversation/text field, or a max_length below the typical sequence length."
        )
    else:
        logger.info(message)
