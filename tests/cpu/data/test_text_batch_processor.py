#!/usr/bin/env python
"""The batched raw-text processor emits, document for document, what tokenizing each text alone gives under the
truncation and EOS rules: encoding a batch in one call changes no id, on either tokenizer backend. A plain fast
tokenizer encodes on its backend without transformers' call, under the state that call would set and leave."""

import copy
import sys

import pyarrow as pa
import pytest
from tokenizers import Tokenizer, normalizers, processors
from tokenizers.implementations import ByteLevelBPETokenizer
from transformers import PreTrainedTokenizerFast
from transformers.tokenization_utils_base import TruncationStrategy

from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.model_loading.tokenizer_backend import resolve_tokenizer_backend
from tests.common.models import (
    GEMMA4_26B_A4B,
    GPT_OSS_20B_OPENAI,
    INKLING_SMALL,
    MISTRAL3_119B_MOE,
    MUSE_GLIMMER_30B,
    NEMOTRON_3_5_LIGHTNING,
)
from tests.common.models import QWEN3_0_6B as _TOKENIZER
from tests.common.tokenizers import load_cached_tokenizer

_MAX_LENGTH = 64

# The column types a list map infers for these columns, which every batch holds on either backend.
_TEXT_SCHEMA = pa.schema([("input_ids", pa.list_(pa.int32())), ("attention_mask", pa.list_(pa.int8()))])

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

# Special-token text, which a tokenizer set to split special tokens encodes as plain text.
_SPECIAL_TEXTS = [*_TEXTS, "<|im_start|>user\nhello<|im_end|>", "a<|endoftext|>b"]


def _columns(batch: pa.Table) -> dict[str, list]:
    assert batch.schema == _TEXT_SCHEMA
    return batch.to_pydict()


def _one_at_a_time(tokenizer, texts: list, append_eos: bool, truncate: bool) -> dict[str, list]:
    """The per-document contract: each text tokenized alone, capped to leave room for EOS, then EOS appended where the
    tokenizer has one."""
    eos = [tokenizer.eos_token_id] if append_eos and tokenizer.eos_token_id is not None else []
    rows = []
    for text in texts:
        if not isinstance(text, str) or not text:
            rows.append(build_rejection_row())
            continue
        ids = list(tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"])
        ids = ids[: _MAX_LENGTH - len(eos) if truncate else None] + eos
        rows.append({"input_ids": ids, "attention_mask": [1] * len(ids)})
    return {key: [row[key] for row in rows] for key in ("input_ids", "attention_mask")}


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

    assert _columns(batch) == _one_at_a_time(hf_tokenizer, _TEXTS, append_eos, truncate)


def test_a_batch_adds_no_special_token_a_tokenizer_would_add():
    """Each document tokenizes without the tokenizer's own specials, as one did alone: Gemma's, for one, adds a BOS."""
    tokenizer = copy.deepcopy(load_cached_tokenizer(_TOKENIZER))
    bos = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    tokenizer.backend_tokenizer.post_processor = processors.TemplateProcessing(
        single="<|endoftext|> $A", special_tokens=[("<|endoftext|>", bos)]
    )
    assert tokenizer("text")["input_ids"][0] == bos, "control: the tokenizer must add a special token"
    process = build_text_batch_processor(tokenizer, _MAX_LENGTH, append_eos=True, truncate=True)

    assert _columns(process({"text": _TEXTS})) == _one_at_a_time(tokenizer, _TEXTS, append_eos=True, truncate=True)


def _set_truncation(tokenizer):
    tokenizer.backend_tokenizer.enable_truncation(4)


def _set_padding(tokenizer):
    tokenizer.backend_tokenizer.enable_padding(length=96)


def _split_special_tokens(tokenizer):
    tokenizer.split_special_tokens = True


def _backend_splits_special_tokens(tokenizer):
    tokenizer.backend_tokenizer.encode_special_tokens = True


@pytest.mark.parametrize(
    "set_state", [_set_truncation, _set_padding, _split_special_tokens, _backend_splits_special_tokens]
)
def test_a_batch_encodes_under_the_state_a_call_sets(set_state):
    """A call clears the backend's truncation and padding and splits special tokens as the tokenizer says, whatever
    the backend held before: the batch's encode does the same, and leaves the backend as the call does."""
    tokenizer, called = (
        copy.deepcopy(load_cached_tokenizer(_TOKENIZER)),
        copy.deepcopy(load_cached_tokenizer(_TOKENIZER)),
    )
    set_state(tokenizer)
    set_state(called)
    process = build_text_batch_processor(tokenizer, _MAX_LENGTH, append_eos=True, truncate=False)

    batch = process({"text": _SPECIAL_TEXTS})

    assert _columns(batch) == _one_at_a_time(called, _SPECIAL_TEXTS, append_eos=True, truncate=False)
    assert tokenizer.backend_tokenizer.to_str() == called.backend_tokenizer.to_str()
    assert tokenizer.backend_tokenizer.encode_special_tokens == called.backend_tokenizer.encode_special_tokens


def _wrap_text(text):
    return [f"«{item}»" for item in text] if isinstance(text, list) else f"«{text}»"


class _WrapsTextInEncodePlus:
    def _encode_plus(self, text, *args, **kwargs):
        return super()._encode_plus(_wrap_text(text), *args, **kwargs)


class _WrapsTextInCall:
    def __call__(self, text=None, *args, **kwargs):
        return super().__call__(_wrap_text(text), *args, **kwargs)


class _LowercasesInInputMode:
    def _switch_to_input_mode(self):
        self.backend_tokenizer.normalizer = normalizers.Sequence([normalizers.NFC(), normalizers.Lowercase()])


class _TruncatesInItsStrategies:
    def _get_padding_truncation_strategies(self, *args, **kwargs):
        padding, _, _, kwargs = super()._get_padding_truncation_strategies(*args, **kwargs)
        return padding, TruncationStrategy.LONGEST_FIRST, 4, kwargs


class _DropsTheFirstIdOnConversion:
    def _convert_encoding(self, *args, **kwargs):
        encoding_dict, encodings = super()._convert_encoding(*args, **kwargs)
        encoding_dict["input_ids"] = [ids[1:] for ids in encoding_dict["input_ids"]]
        return encoding_dict, encodings


@pytest.mark.parametrize(
    "step",
    [
        _WrapsTextInEncodePlus,
        _WrapsTextInCall,
        _LowercasesInInputMode,
        _TruncatesInItsStrategies,
        _DropsTheFirstIdOnConversion,
    ],
)
def test_a_class_that_adds_a_step_to_the_call_encodes_through_it(step):
    """A tokenizer class that adds its own step to transformers' call is encoded by that call, step included."""
    loaded = load_cached_tokenizer(_TOKENIZER)
    stepped = type("Stepped", (step, type(loaded)), {})
    tokenizer, called = copy.deepcopy(loaded), copy.deepcopy(loaded)
    tokenizer.__class__ = called.__class__ = stepped
    process = build_text_batch_processor(tokenizer, _MAX_LENGTH, append_eos=True, truncate=True)

    batch = process({"text": _TEXTS})

    expected = _one_at_a_time(called, _TEXTS, append_eos=True, truncate=True)
    assert expected != _one_at_a_time(loaded, _TEXTS, append_eos=True, truncate=True), "control: the step changes ids"
    assert _columns(batch) == expected


def test_an_instance_that_adds_a_step_to_the_call_encodes_through_it():
    loaded = load_cached_tokenizer(_TOKENIZER)
    tokenizer, called = copy.deepcopy(loaded), copy.deepcopy(loaded)
    for instance in (tokenizer, called):
        instance._encode_plus = lambda text, *args, encode=instance._encode_plus, **kwargs: encode(
            _wrap_text(text), *args, **kwargs
        )
    process = build_text_batch_processor(tokenizer, _MAX_LENGTH, append_eos=True, truncate=True)

    batch = process({"text": _TEXTS})

    expected = _one_at_a_time(called, _TEXTS, append_eos=True, truncate=True)
    assert expected != _one_at_a_time(loaded, _TEXTS, append_eos=True, truncate=True), "control: the step changes ids"
    assert _columns(batch) == expected


def test_a_backend_with_a_batch_encode_of_its_own_encodes_through_the_call():
    """An attribute set on the backend itself, such as its own batch encode, is one the call runs."""
    loaded = load_cached_tokenizer(_TOKENIZER)
    tokenizer, called = copy.deepcopy(loaded), copy.deepcopy(loaded)
    for instance in (tokenizer, called):
        backend = instance.backend_tokenizer
        backend.encode_batch = lambda batch, *args, encode=backend.encode_batch, **kwargs: encode(
            _wrap_text(list(batch)), *args, **kwargs
        )
    process = build_text_batch_processor(tokenizer, _MAX_LENGTH, append_eos=True, truncate=True)

    batch = process({"text": _TEXTS})

    expected = _one_at_a_time(called, _TEXTS, append_eos=True, truncate=True)
    assert expected != _one_at_a_time(loaded, _TEXTS, append_eos=True, truncate=True), "control: the step changes ids"
    assert _columns(batch) == expected


class _NamesAnotherBackend:
    @property
    def backend_tokenizer(self):
        other = Tokenizer.from_str(self._tokenizer.to_str())
        other.normalizer = normalizers.Lowercase()
        return other


def test_a_class_naming_another_backend_than_its_call_encodes_through_the_call():
    """The call encodes on the backend the tokenizer holds, whatever ``backend_tokenizer`` names."""
    loaded = load_cached_tokenizer(_TOKENIZER)
    tokenizer = copy.deepcopy(loaded)
    tokenizer.__class__ = type("Named", (_NamesAnotherBackend, type(loaded)), {})
    process = build_text_batch_processor(tokenizer, _MAX_LENGTH, append_eos=False, truncate=False)

    batch = process({"text": _TEXTS})

    expected = _one_at_a_time(tokenizer, _TEXTS, append_eos=False, truncate=False)
    named = tokenizer.backend_tokenizer.encode_batch_fast([text for text in _TEXTS if text], add_special_tokens=False)
    assert [encoding.ids for encoding in named] != [ids for ids in expected["input_ids"] if ids], "control"
    assert _columns(batch) == expected


def test_a_tokenizer_on_a_wrapped_backend_encodes_through_the_call():
    """A backend given as one of ``tokenizers``' wrapper classes has no batch encode of its own to call."""
    wrapped = ByteLevelBPETokenizer()
    wrapped.train_from_iterator([text for text in _TEXTS if text], vocab_size=300, show_progress=False)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=wrapped)
    process = build_text_batch_processor(tokenizer, _MAX_LENGTH, append_eos=True, truncate=True)

    batch = process({"text": _TEXTS})

    assert _columns(batch) == _one_at_a_time(tokenizer, _TEXTS, append_eos=True, truncate=True)


def test_a_plain_fast_tokenizer_encodes_without_offsets():
    """The call has the backend track every token's offsets, which the batch never reads: a plain fast tokenizer's
    batch encodes on the backend's encode that tracks none."""
    tokenizer = load_cached_tokenizer(_TOKENIZER)
    process = build_text_batch_processor(tokenizer, _MAX_LENGTH, append_eos=True, truncate=True)
    called, profile = [], sys.getprofile()

    def record(frame, event, arg):
        if event == "c_call":
            called.append(getattr(arg, "__qualname__", ""))

    sys.setprofile(record)
    try:
        batch = process({"text": _TEXTS})
    finally:
        sys.setprofile(profile)

    assert "Tokenizer.encode_batch_fast" in called and "Tokenizer.encode_batch" not in called
    assert _columns(batch) == _one_at_a_time(tokenizer, _TEXTS, append_eos=True, truncate=True)


@pytest.mark.parametrize(
    "model",
    [GPT_OSS_20B_OPENAI, GEMMA4_26B_A4B, MISTRAL3_119B_MOE, NEMOTRON_3_5_LIGHTNING, INKLING_SMALL, MUSE_GLIMMER_30B],
)
def test_each_tokenizer_family_encodes_a_batch_as_its_call_does(model):
    tokenizer = load_cached_tokenizer(model)
    process = build_text_batch_processor(tokenizer, _MAX_LENGTH, append_eos=True, truncate=False)

    batch = process({"text": _SPECIAL_TEXTS})

    assert _columns(batch) == _one_at_a_time(tokenizer, _SPECIAL_TEXTS, append_eos=True, truncate=False)


def test_a_batch_without_its_text_field_rejects_every_row():
    tokenizer = load_cached_tokenizer(_TOKENIZER)
    process = build_text_batch_processor(tokenizer, _MAX_LENGTH, text_field="content")
    assert _columns(process({"text": ["hello", "world"]})) == _one_at_a_time(tokenizer, [None, None], True, True)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
