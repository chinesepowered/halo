"""The rows a row map emits for a dropped row, the predicate dropping them, and the report of what a filter dropped."""

import logging
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, DatasetDict

from halo.data.conversation import TEXT_PART_TYPES
from halo.runtime.ranks import is_local_main_process

logger = logging.getLogger(__name__)

# The dropped share of a corpus past which the drop is a likely config bug, reported as a WARNING.
_HIGH_REJECTION_WARN_FRACTION = 0.5
# The fields of a content part that hold what a template writes as text.
_PART_TEXT_FIELDS = ("text", "thinking")

# Rows judged at once while checking a whole split, which bounds the memory one judgment takes.
_JUDGED_BATCH_ROWS = 10_000


def build_rejection_row(tokenizer=None, **tokenizer_kwargs) -> dict[str, list]:
    """The typed row a tokenizing map emits for a dropped row, each column a one-element list of the real type. Never
    ``None`` or ``[]``: a worker whose first batch is all rejected would infer a ``null`` column and fail casting the
    real batches. :func:`is_valid_example` drops it on the ``[0]`` attention mask."""
    if tokenizer is None:
        return {"input_ids": [0], "attention_mask": [0]}
    sample = tokenizer("sample", **tokenizer_kwargs)
    return {key: [0] if key == "attention_mask" else (list(values[:1]) or [0]) for key, values in sample.items()}


def _is_text_part(part: Any) -> bool:
    """A content part a template writes as text: its text a str, missing, or itself a list of such parts, as a
    ``thinking`` part holds its chunks. A dict with no type is one only when it holds a text field."""
    if not isinstance(part, dict) or part.get("type") not in TEXT_PART_TYPES:
        return False
    if part.get("type") is None and not any(field in part for field in _PART_TEXT_FIELDS):
        return False
    return all(
        text is None
        or isinstance(text, str)
        or (isinstance(text, list) and all(_is_text_part(chunk) for chunk in text))
        for text in map(part.get, _PART_TEXT_FIELDS)
    )


def _blank_text(content: Any) -> Any:
    """``content`` with its text emptied, in its own shape, a missing one left missing: ``""`` does not fit a column
    typed as a list of parts. Any other part stays content-bearing, so is refused."""
    if content is None:
        return None
    if not isinstance(content, list):
        return ""
    refused = [
        part.get("type") if isinstance(part, dict) else type(part).__name__
        for part in content
        if not _is_text_part(part)
    ]
    if refused:
        raise ValueError(
            f"Only text content can be blanked, and parts of type {refused} hold something else. A row over "
            "max_prompt_length is dropped through a blank copy of its conversation, in which a text or thinking part "
            "keeps its shape around empty text. Shorten the row, raise max_prompt_length, or leave the row out of the "
            "dataset."
        )
    return [
        {**part, **{field: _blank_text(part[field]) for field in _PART_TEXT_FIELDS if part.get(field) is not None}}
        for part in content
    ]


def blank_conversation(messages: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """``messages`` with all text blanked, or one blank user turn. Keys and shapes stay, matching the Arrow struct."""
    if not messages:
        return [{"role": "user", "content": ""}]
    return [{**message, "content": _blank_text(message.get("content"))} for message in messages]


def is_content_bearing(value: Any) -> bool:
    """Not ``None``, a blank string or an empty list; a message or text-part list only when some text is non-blank,
    a ``thinking`` part's included."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        if not value:
            return False
        if all(isinstance(item, dict) and ("role" in item or "content" in item) for item in value):
            return any(is_content_bearing(item.get("content")) for item in value)
        if all(_is_text_part(item) for item in value):
            return any(is_content_bearing(item.get(field)) for item in value for field in _PART_TEXT_FIELDS)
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


def _holds_nonzero(lists: pa.ChunkedArray) -> np.ndarray:
    """Per row, ``any(row)``: ``False`` for an empty or null list, and a null value counts as zero. A row whose first
    value is nonzero holds one, so only the rows that open on a zero are read value by value."""
    lengths = pc.fill_null(pc.list_value_length(lists), 0).to_numpy()
    opened = lengths > 0
    holds = np.zeros(len(lengths), dtype=bool)
    holds[opened] = pc.fill_null(pc.list_flatten(pc.list_slice(lists, 0, 1)), 0).to_numpy(zero_copy_only=False) != 0
    unsure = np.flatnonzero(opened & ~holds)
    if unsure.size:  # an empty take still costs a few Arrow calls per batch: a row holds one if not all are zero
        values = pc.fill_null(pc.list_flatten(lists.take(unsure)), 0).to_numpy(zero_copy_only=False)
        zero_rows = np.searchsorted(np.cumsum(lengths[unsure]), np.flatnonzero(values == 0), side="right")
        holds[unsure] = np.bincount(zero_rows, minlength=unsure.size) < lengths[unsure]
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
