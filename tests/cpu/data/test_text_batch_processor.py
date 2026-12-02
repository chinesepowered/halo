#!/usr/bin/env python
"""The batched raw-text processor emits, document for document, what tokenizing each text alone gives under the
truncation and EOS rules: one tokenizer call per batch changes no id, on either tokenizer backend."""

import pytest

from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.model_loading.tokenizer_backend import resolve_tokenizer_backend
from tests.common.tokenizers import load_cached_tokenizer

_TOKENIZER = "Qwen/Qwen3-0.6B"

_MAX_LENGTH = 64

# Short, long, unicode, whitespace-led and code documents beside the empty and non-text values that reject.
_TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    "",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    None,
    "   leading spaces and\ttabs\nand newlines\n\n",
    "def f(x):\n    return x * 2  # comment",
    " ".join(["token"] * 300),
    "x",
]


def _one_at_a_time(tokenizer, texts: list, append_eos: bool, truncate: bool) -> dict[str, list]:
    """The per-document contract: each text tokenized alone, capped to leave room for EOS, then EOS appended."""
    columns = {"input_ids": [], "attention_mask": []}
    add_eos = append_eos and tokenizer.eos_token_id is not None
    cap = _MAX_LENGTH - 1 if add_eos else _MAX_LENGTH
    for text in texts:
        if not isinstance(text, str) or not text:
            row = build_rejection_row()
        else:
            ids = list(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])
            if truncate:
                ids = ids[:cap]
            if add_eos:
                ids = ids + [tokenizer.eos_token_id]
            row = {"input_ids": ids, "attention_mask": [1] * len(ids)}
        for key in columns:
            columns[key].append(row[key])
    return columns


@pytest.mark.parametrize("backend", ["hf", "gigatoken"])
@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("truncate", [True, False])
def test_a_batch_matches_each_document_tokenized_alone(backend, append_eos, truncate):
    if backend == "gigatoken":
        pytest.importorskip("gigatoken")
    hf_tokenizer = load_cached_tokenizer(_TOKENIZER)
    tokenizer = resolve_tokenizer_backend(hf_tokenizer, backend)
    process = build_text_batch_processor(tokenizer, _MAX_LENGTH, append_eos=append_eos, truncate=truncate)

    batch = process({"text": _TEXTS, "id": list(range(len(_TEXTS)))})

    assert batch == _one_at_a_time(hf_tokenizer, _TEXTS, append_eos, truncate)


def test_a_batch_without_its_text_field_rejects_every_row():
    process = build_text_batch_processor(load_cached_tokenizer(_TOKENIZER), _MAX_LENGTH, text_field="content")
    rejection = build_rejection_row()
    assert process({"text": ["hello", "world"]}) == {
        "input_ids": [rejection["input_ids"]] * 2,
        "attention_mask": [rejection["attention_mask"]] * 2,
    }


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
