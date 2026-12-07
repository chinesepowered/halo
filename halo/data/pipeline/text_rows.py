"""Text row processors: the chat render and tokenization a coordinated map runs over a text corpus, a row per call
for a conversation and a batch per call for raw text."""

import functools
import itertools
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, Value
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase, TokenizersBackend
from transformers.tokenization_utils_base import TruncationStrategy
from transformers.utils import PaddingStrategy

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def _is_plain_fast_tokenizer(tokenizer: PreTrainedTokenizerBase) -> bool:
    """Whether a call of ``tokenizer`` is transformers' own fast call on a ``tokenizers.Tokenizer``: it sets the
    backend's truncation, padding and special-token splitting, then encodes the batch on the backend, with no step of
    the tokenizer's class or instance."""
    # What the call runs that a batch encode on the backend does not, and the backend that encode reads in place of the
    # call's. A literal here, not a module constant, so the map cache key folds it in with the guard.
    call_path = (
        "__call__",
        "_get_padding_truncation_strategies",
        "_encode_plus",
        "_convert_encoding",
        "backend_tokenizer",
    )
    tokenizer_class = type(tokenizer)
    return (
        isinstance(tokenizer, TokenizersBackend)
        and not hasattr(tokenizer, "_switch_to_input_mode")
        and all(getattr(tokenizer_class, name) is getattr(TokenizersBackend, name) for name in call_path)
        and not set(call_path).intersection(vars(tokenizer))
        and type(tokenizer.backend_tokenizer) is Tokenizer
        and not vars(tokenizer.backend_tokenizer)
    )


def _encode_document_ids(tokenizer: PreTrainedTokenizer, documents: list[str]) -> list[list[int]]:
    """Each document's ids without special tokens, as one tokenizer call returns them. A plain fast tokenizer encodes
    on its backend under the state that call sets, without the offsets the call has the backend track."""
    if not _is_plain_fast_tokenizer(tokenizer):
        return tokenizer(documents, add_special_tokens=False, truncation=False)["input_ids"]
    tokenizer.set_truncation_and_padding(
        padding_strategy=PaddingStrategy.DO_NOT_PAD,
        truncation_strategy=TruncationStrategy.DO_NOT_TRUNCATE,
        max_length=None,
        stride=0,
        pad_to_multiple_of=None,
        padding_side=None,
    )
    backend = tokenizer.backend_tokenizer
    backend.encode_special_tokens = tokenizer.split_special_tokens
    return [encoding.ids for encoding in backend.encode_batch_fast(documents, add_special_tokens=False)]


def _encode_documents(tokenizer: PreTrainedTokenizer, documents: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Every document's ids without special tokens, as the ``len(documents) + 1`` row offsets and the flat ids: from
    the tokenizer's per-document encoder (``encode_batch_offsets``) where it has one, else from one batch encode,
    which a fast tokenizer encodes as it would each document alone."""
    if not documents:
        return np.zeros(1, np.int64), np.zeros(0, np.int64)
    encode_batch_offsets = getattr(tokenizer, "encode_batch_offsets", None)
    if encode_batch_offsets is not None:
        return encode_batch_offsets(documents)
    encoded = _encode_document_ids(tokenizer, documents)
    offsets = np.concatenate(([0], np.cumsum([len(ids) for ids in encoded])))
    return offsets, np.fromiter(itertools.chain.from_iterable(encoded), dtype=np.int64, count=offsets[-1])


def _build_text_rows(
    offsets: np.ndarray,
    ids: np.ndarray,
    documents_at: np.ndarray,
    num_rows: int,
    cap: int | None,
    eos_id: int | None,
) -> pa.Table:
    """A batch's ``input_ids`` and ``attention_mask`` from its documents' row ``offsets`` and flat ``ids``: the
    document at row ``documents_at[i]`` capped at ``cap`` (``None`` keeps it whole) and closed by ``eos_id`` (``None``
    appends nothing), every other row the rejection row. Typed as a list map stores those columns: ``int32`` ids and an
    ``int8`` mask."""
    rejection = build_rejection_row()
    lengths = np.diff(offsets)
    kept = lengths if cap is None else np.minimum(lengths, cap)
    row_lengths = np.full(num_rows, len(rejection["input_ids"]), dtype=np.int64)
    row_lengths[documents_at] = kept + (eos_id is not None)
    row_offsets = np.concatenate(([0], np.cumsum(row_lengths)))
    input_ids = np.empty(row_offsets[-1], dtype=np.int32)
    attention_mask = np.ones(row_offsets[-1], dtype=np.int8)
    starts = row_offsets[documents_at]
    rejected_starts = np.delete(row_offsets[:-1], documents_at)
    # The kept ids fill every slot that is neither an EOS nor a rejection row's, in order: one pass, no index arrays.
    holds_document = np.ones(row_offsets[-1], dtype=bool)
    for index in range(len(rejection["input_ids"])):
        holds_document[rejected_starts + index] = False
    if eos_id is not None:
        holds_document[starts + kept] = False
    capped = np.flatnonzero(kept < lengths)
    if len(capped):
        keep = np.ones(len(ids), dtype=bool)
        for start, stop in zip(offsets[capped] + kept[capped], offsets[capped + 1], strict=True):
            keep[start:stop] = False
        ids = ids[keep]
    input_ids[holds_document] = ids
    if eos_id is not None:
        input_ids[starts + kept] = eos_id
    for index, (token, mask) in enumerate(zip(rejection["input_ids"], rejection["attention_mask"], strict=True)):
        input_ids[rejected_starts + index] = token
        attention_mask[rejected_starts + index] = mask
    list_offsets = pa.array(row_offsets, type=pa.int32())
    return pa.table(
        {
            "input_ids": pa.ListArray.from_arrays(list_offsets, pa.array(input_ids)),
            "attention_mask": pa.ListArray.from_arrays(list_offsets, pa.array(attention_mask)),
        }
    )


def text_byte_lengths(dataset: Dataset, text_field: str) -> np.ndarray:
    """Each row's ``text_field`` in UTF-8 bytes, read off the Arrow offsets of the dataset's table and taken through its
    indices mapping: the work its encode costs. A row holding no string counts 0, as it tokenizes to the rejection
    row."""
    feature = dataset.features.get(text_field)
    if not (isinstance(feature, Value) and feature.dtype in ("string", "large_string")):
        return np.zeros(len(dataset), dtype=np.int64)
    lengths = pc.fill_null(pc.binary_length(dataset.data.column(text_field)), 0).to_numpy().astype(np.int64)
    # A select or shuffle keeps its rows as indices into the table: index the lengths, as taking the rows copies text.
    return lengths if dataset._indices is None else lengths[dataset._indices.column(0).to_numpy()]


def build_text_batch_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
) -> Callable[[dict[str, list]], pa.Table]:
    """Batched map for raw-text (pretraining) documents, a batch's ids built straight into the Arrow columns: a
    trailing EOS per document so packing keeps boundaries, the typed rejection row for empty text.
    ``truncate=False`` when packing leaves the overflow to the strategy (``bfd_split`` keeps it, ``bfd`` drops it)."""
    eos_id = tokenizer.eos_token_id
    add_eos = append_eos and eos_id is not None
    # Reserve the last slot for EOS before appending, so an at/over-max_length doc keeps its EOS.
    cap = max_length - 1 if add_eos else max_length

    def process_batch(batch: dict[str, list]) -> pa.Table:
        texts = batch.get(text_field) or [None] * len(next(iter(batch.values())))
        documents_at = [row for row, text in enumerate(texts) if isinstance(text, str) and text]
        offsets, ids = _encode_documents(tokenizer, [texts[row] for row in documents_at])
        return _build_text_rows(
            offsets,
            ids,
            np.asarray(documents_at, dtype=np.int64),
            len(texts),
            cap if truncate else None,
            eos_id if add_eos else None,
        )

    return process_batch
