#!/usr/bin/env python3
"""The gigatoken tokenizer backend. Equivalence-probe tests drive a fake backend, so the guard is pinned without the
optional extra. An encoder offered ahead is built once, by the wait or by the resolve, and fails where the resolve
does."""

import copy
import pickle
from collections import deque

import numpy as np
import pytest
import tokenizers
from datasets import Dataset, DatasetDict
from PIL import Image
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from halo.data.pipeline import map_cache_key
from halo.data.pipeline.text_rows import build_text_batch_processor
from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.distributed.tensor_parallel.hf_plan import is_input_embedding_tp_sharded
from halo.model_loading import tokenizer_backend as tb
from halo.model_loading.tokenizer_backend import (
    TOKENIZER_BACKENDS,
    GigatokenTokenizerProxy,
    install_processor_backend,
    resolve_tokenizer_backend,
)
from halo.model_loading.tokenizer_setup import configure_run_tokenizer
from tests.common.models import PINNED_REVISIONS, QWEN2_5_VL_3B, QWEN3_0_6B
from tests.common.tokenizers import load_cached_processor, load_cached_tokenizer

MODEL_NAME = QWEN3_0_6B
VLM_MODEL_NAME = QWEN2_5_VL_3B
VLM_MODEL_REVISION = PINNED_REVISIONS[QWEN2_5_VL_3B]


class PreprocessingArgsStub:
    pad_token = bos_token = eos_token = chat_template = added_special_tokens = reasoning_effort_field = None
    force_chat_template = False

    def __init__(self, tokenizer_backend: str) -> None:
        self.tokenizer_backend = tokenizer_backend


CONVERSATIONS = [
    [
        {"role": "user", "content": "Hello, how are you?"},
        {"role": "assistant", "content": "I'm doing well, thank you! Ünïcodé 🚀"},
    ],
    [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "2+2 equals 4."},
    ],
]


def test_unknown_backend_rejected():
    with pytest.raises(ValueError, match="tokenizer_backend"):
        resolve_tokenizer_backend(object(), "typo")


def test_hf_backend_is_passthrough():
    """No wrapping, no probes."""
    sentinel = object()
    assert resolve_tokenizer_backend(sentinel, "hf") is sentinel


def test_vlm_processor_backend_parity():
    """Image pads included, with pixel_values and grid identical."""
    pytest.importorskip("gigatoken")

    processor = load_cached_processor(VLM_MODEL_NAME, revision=VLM_MODEL_REVISION)

    img = Image.fromarray(np.full((64, 64, 3), [100, 150, 200], dtype=np.uint8))
    conv = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What color? Ünïcodé 🚀"}]},
        {"role": "assistant", "content": "Blue-ish."},
    ]
    text = processor.apply_chat_template(conv, tokenize=False)
    base = processor(text=[text], images=[img], return_tensors="pt")

    install_processor_backend(processor, "gigatoken")
    swapped = processor(text=[text], images=[img], return_tensors="pt")

    assert swapped["input_ids"].tolist() == base["input_ids"].tolist()
    assert (swapped["pixel_values"] == base["pixel_values"]).all()
    assert swapped["image_grid_thw"].tolist() == base["image_grid_thw"].tolist()


def test_proxy_matches_hf_tokenizer():
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")

    rendered = tokenizer.apply_chat_template(CONVERSATIONS[0], tokenize=False)
    for text in (rendered, "plain text with numbers 12345", "Ünïcodé — em—dash… 🚀🔥"):
        for add_special_tokens in (False, True):
            expected = tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]
            actual = list(proxy(text, add_special_tokens=add_special_tokens)["input_ids"])
            assert actual == expected, f"proxy diverges on {text[:40]!r}"

    expected = tokenizer(rendered, truncation=True, max_length=16)["input_ids"]
    actual = list(proxy(rendered, truncation=True, max_length=16)["input_ids"])
    assert actual == expected, "proxy diverges under truncation"

    # The dataset cache fingerprint reads these off the tokenizer.
    assert proxy.name_or_path == tokenizer.name_or_path
    assert proxy.vocab_size == tokenizer.vocab_size
    assert len(proxy) == len(tokenizer)
    assert proxy.chat_template == tokenizer.chat_template
    assert proxy.eos_token_id == tokenizer.eos_token_id


def test_proxy_pickle_roundtrip():
    """datasets.map workers pickle the processor closure; the Rust backend is dropped and rebuilt lazily."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")

    restored = pickle.loads(pickle.dumps(proxy))
    text = tokenizer.apply_chat_template(CONVERSATIONS[1], tokenize=False)
    assert list(restored(text)["input_ids"]) == tokenizer(text)["input_ids"]


def test_proxy_transparency():
    """Attribute writes must reach the wrapped tokenizer so its bound methods see them."""
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    proxy = resolve_tokenizer_backend(tokenizer, "gigatoken")

    assert isinstance(proxy, type(tokenizer))

    original_side = tokenizer.padding_side
    proxy.padding_side = "left"
    assert tokenizer.padding_side == "left"
    tokenizer.padding_side = original_side

    assert resolve_tokenizer_backend(proxy, "gigatoken") is proxy


def test_configure_run_tokenizer_resolves_backend():
    """The single seam through which every training script gets the proxy."""
    pytest.importorskip("gigatoken")

    tokenizer = load_cached_tokenizer(MODEL_NAME)
    hf_args = PreprocessingArgsStub("hf")
    assert (
        configure_run_tokenizer(hf_args, None, tokenizer, 512, embeddings_sharded=is_input_embedding_tp_sharded)
        is tokenizer
    )

    proxy = configure_run_tokenizer(
        PreprocessingArgsStub("gigatoken"), None, tokenizer, 512, embeddings_sharded=is_input_embedding_tp_sharded
    )
    assert type(proxy) is GigatokenTokenizerProxy
    text = tokenizer.apply_chat_template(CONVERSATIONS[0], tokenize=False)
    assert list(proxy(text)["input_ids"]) == tokenizer(text)["input_ids"]


@pytest.mark.parametrize("mode", ["chat", "text"])
def test_tokenize_dataset_backend_parity(mode):
    pytest.importorskip("gigatoken")
    tokenizer = load_cached_tokenizer(MODEL_NAME)

    if mode == "chat":
        dataset = Dataset.from_dict({"conversation": CONVERSATIONS})
        # The config default is the training-side "prompt"; this fixture names its column otherwise.
        extra = {"conversation_field": "conversation"}
    else:
        dataset = Dataset.from_dict({"text": ["A raw pretraining document.\n\nWith newlines.", "Another one. 🚀"]})
        extra = {"mode": "text"}

    results = {}
    for backend in TOKENIZER_BACKENDS:
        config = PreprocessingConfig(
            model_name_or_path=MODEL_NAME,
            max_length=512,
            tokenizer_backend=backend,
            **extra,
        )
        tokenized = tokenize_dataset(dataset, tokenizer, config)
        results[backend] = (tokenized.features, tokenized[:])

    assert results["gigatoken"][1]["input_ids"] == results["hf"][1]["input_ids"]
    assert results["gigatoken"] == results["hf"], "the backends baked different columns or column types"


class _FakeGigatoken:
    """``corrupt=None`` and ``corrupt_encode=None`` are a faithful backend: its HF-compatible call and its
    per-document encoder, which returns ``uint32`` ids as gigatoken's does."""

    def __init__(self, corrupt=None, corrupt_encode=None):
        self._corrupt = corrupt
        self._corrupt_encode = corrupt_encode
        self.as_hf_calls = 0
        self.from_json_calls = 0
        outer = self

        class Tokenizer:
            def __init__(self, hf):
                # Its own copy, as gigatoken's encoders never touch the HF tokenizer's truncation or padding.
                self._hf = copy.deepcopy(hf)

            @classmethod
            def from_json(cls, data):
                outer.from_json_calls += 1
                return cls(PreTrainedTokenizerFast(tokenizer_object=tokenizers.Tokenizer.from_str(data)))

            def as_hf(self):
                outer.as_hf_calls += 1

                def _encode(text, **kwargs):
                    out = dict(self._hf(text, **kwargs))
                    if outer._corrupt is not None:
                        out["input_ids"] = outer._corrupt(list(out["input_ids"]), kwargs)
                    return out

                return _encode

            def encode(self, text):
                ids = self._hf(text, add_special_tokens=False)["input_ids"]
                if outer._corrupt_encode is not None:
                    ids = outer._corrupt_encode(list(ids))
                return np.array(ids, dtype=np.uint32)

        self.Tokenizer = Tokenizer


def test_a_faithful_backend_is_accepted_without_the_package(monkeypatch):
    """Anti-vacuity: a verifier rejecting everything could not pass both tests."""
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken())
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    resolved = tb.resolve_tokenizer_backend(tokenizer, "gigatoken")
    assert type(resolved) is tb.GigatokenTokenizerProxy


def test_a_backend_that_diverges_only_under_truncation_is_rejected(monkeypatch):
    """One token off at the ``max_length`` boundary silently shifts every label in a packed dataset."""
    monkeypatch.setattr(
        tb, "gigatoken", _FakeGigatoken(corrupt=lambda ids, kw: ids[:-1] if kw.get("truncation") and ids else ids)
    )
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    with pytest.raises(ValueError, match="diverges"):
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken")


def test_a_backend_that_diverges_on_special_tokens_is_rejected(monkeypatch):
    """Mishandled BOS/EOS shifts every sequence by one token."""
    monkeypatch.setattr(
        tb,
        "gigatoken",
        _FakeGigatoken(corrupt=lambda ids, kw: ([0] + ids) if kw.get("add_special_tokens") else ids),
    )
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    with pytest.raises(ValueError, match="diverges"):
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken")


def test_a_deferred_hf_call_is_built_and_verified_at_its_first_call(monkeypatch):
    """Batches alone never build it, and a raw-text bake's resolve renders no conversation, so it compiles no chat
    template; the first call builds and verifies it once, on a rendered conversation too, and a divergence raises
    there."""
    backend = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", backend)
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    renders, apply_chat_template = [], type(tokenizer).apply_chat_template

    def counted(self, conversation, **kwargs):
        renders.append(conversation)
        return apply_chat_template(self, conversation, **kwargs)

    monkeypatch.setattr(type(tokenizer), "apply_chat_template", counted)
    proxy = tb.resolve_tokenizer_backend(tokenizer, "gigatoken", hf_call=False)
    build_text_batch_processor(proxy, max_length=64)({"text": ["A raw pretraining document.", "Another one."]})
    assert backend.as_hf_calls == 0 and not renders

    proxy("first call")
    proxy("second call")
    assert backend.as_hf_calls == 1 and len(renders) == 1

    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken(corrupt=lambda ids, kw: ids[:-1] if ids else ids))
    deferred = tb.resolve_tokenizer_backend(tokenizer, "gigatoken", hf_call=False)
    with pytest.raises(ValueError, match="diverges"):
        deferred("any text")


def test_a_raw_text_bake_serializes_the_tokenizer_once(monkeypatch):
    """The per-document encoder and the map cache key read one serialization of the tokenizer. Neither would know a
    token the tokenizer gains afterwards, so the next read refuses."""
    serializations, serialized_tokenizer = [], tb.serialized_tokenizer

    def counted(tokenizer):
        if type(tokenizer) is not tb.GigatokenTokenizerProxy:  # the proxy hands back the one it took
            serializations.append(tokenizer)
        return serialized_tokenizer(tokenizer)

    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken())
    tokenizer = copy.deepcopy(load_cached_tokenizer(MODEL_NAME))
    expected = map_cache_key.kwargs_fingerprint({"tokenizer": tb.GigatokenTokenizerProxy(tokenizer)})
    monkeypatch.setattr(tb, "serialized_tokenizer", counted)
    monkeypatch.setattr(map_cache_key, "serialized_tokenizer", counted)
    proxy = tb.resolve_tokenizer_backend(tokenizer, "gigatoken", hf_call=False)
    assert map_cache_key.kwargs_fingerprint({"tokenizer": proxy}) == expected
    assert len(serializations) == 1
    tokenizer.add_tokens(["<halo_late_token>"])
    with pytest.raises(RuntimeError, match="gained tokens after its gigatoken backend was resolved"):
        tb.serialized_tokenizer(proxy)


def test_a_token_gained_after_the_resolve_refuses_every_encode(monkeypatch):
    """Neither encoder knows a token the tokenizer gains once they are built, so each call refuses rather than encode
    without it, and the map cache key still tells two such tokenizers apart."""
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken())
    keys = set()
    for late in (["<halo_late_a>"], ["<halo_late_a>", "<halo_late_b>"]):
        tokenizer = copy.deepcopy(load_cached_tokenizer(MODEL_NAME))
        proxy = tb.resolve_tokenizer_backend(tokenizer, "gigatoken", hf_call=False)
        process = build_text_batch_processor(proxy, max_length=64)
        process({"text": ["Encoded before the token."]})
        proxy("Called before the token.")

        tokenizer.add_tokens(late)
        with pytest.raises(RuntimeError, match="gained tokens after its gigatoken backend was resolved"):
            process({"text": ["A <halo_late_a> document."]})
        with pytest.raises(RuntimeError, match="gained tokens after its gigatoken backend was resolved"):
            proxy("A <halo_late_a> call.")
        keys.add(map_cache_key.kwargs_fingerprint({"tokenizer": proxy}))
    assert len(keys) == 2, "the map cache key dropped the tokenizer"


def test_a_bake_builds_one_encoder_for_both_splits(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    monkeypatch.setattr(tb, "_encoder_offers", deque(maxlen=1))
    backend = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", backend)
    splits = DatasetDict(
        {"train": Dataset.from_dict({"text": ["One.", "Two."]}), "test": Dataset.from_dict({"text": ["Three."]})}
    )
    config = PreprocessingConfig(
        model_name_or_path=MODEL_NAME, mode="text", text_field="text", max_length=64, tokenizer_backend="gigatoken"
    )

    baked = preprocess_dataset(splits, load_cached_tokenizer(MODEL_NAME), config)

    assert (baked["train"].num_rows, baked["test"].num_rows) == (2, 1)
    assert backend.from_json_calls == 1, "each split built and verified an encoder of its own"


class _PythonBacked:
    """An HF tokenizer as a Python-backed one presents itself: no ``backend_tokenizer`` to serialize."""

    def __init__(self, tokenizer):
        self._tokenizer, self.name_or_path = tokenizer, tokenizer.name_or_path
        self.all_special_tokens = tokenizer.all_special_tokens

    def __call__(self, *args, **kwargs):
        return self._tokenizer(*args, **kwargs)


def test_a_python_backed_tokenizer_builds_its_encoder_through_gigatoken(monkeypatch):
    """It has no serialization of its own, so gigatoken converts it."""
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken())
    tokenizer = _PythonBacked(load_cached_tokenizer(MODEL_NAME))
    proxy = tb.resolve_tokenizer_backend(tokenizer, "gigatoken", hf_call=False)
    _, ids = proxy.encode_batch_offsets(["A Python-backed tokenizer's document."])
    assert ids.tolist() == tokenizer("A Python-backed tokenizer's document.", add_special_tokens=False)["input_ids"]


def test_a_backend_whose_per_document_encoder_diverges_is_rejected(monkeypatch):
    """The text bake encodes through the per-document encoder, so it is probed as the HF-compatible call is."""
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken(corrupt_encode=lambda ids: ids[:-1]))
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    with pytest.raises(ValueError, match="per-document encoder diverges"):
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken", hf_call=False)
    with pytest.raises(ValueError, match="per-document encoder diverges"):
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken").encode_batch_offsets(["read at its first use"])


@pytest.mark.parametrize("backend", ["gigatoken", "fake"])
def test_verification_leaves_the_tokenizer_as_it_found_it(monkeypatch, backend):
    """The probes truncate, and the caller's tokenizer must come back encoding as it did, on either verification."""
    if backend == "gigatoken":
        pytest.importorskip("gigatoken")
    else:
        monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken())
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    backend_tokenizer = tokenizer.backend_tokenizer
    for configure in (lambda: backend_tokenizer.enable_truncation(max_length=1024), backend_tokenizer.no_truncation):
        configure()
        before = backend_tokenizer.to_str()
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken")
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken", hf_call=False)("verifies the HF-compatible call here")
        assert backend_tokenizer.to_str() == before


@pytest.fixture
def no_offer(monkeypatch):
    """No encoder offer from an earlier test, and none left for a later one."""
    monkeypatch.setattr(tb, "_encoder_offers", deque(maxlen=1))


def test_an_offered_encoder_is_built_once_and_resolved_as_built(monkeypatch, no_offer):
    """The offer itself builds nothing; the wait's build is the one the resolve returns, keyed as one the resolve
    builds."""
    backend = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", backend)
    tokenizer = load_cached_tokenizer(MODEL_NAME)

    tb.offer_encoder_build(tokenizer, "gigatoken", hf_call=False)
    assert tb.has_offered_encoder_build() and backend.from_json_calls == 0

    tb.build_offered_encoder()
    assert not tb.has_offered_encoder_build() and backend.from_json_calls == 1
    tb.build_offered_encoder()
    proxy = tb.resolve_tokenizer_backend(tokenizer, "gigatoken", hf_call=False)

    assert backend.from_json_calls == 1, "the encoder built ahead was built again"
    assert type(proxy) is tb.GigatokenTokenizerProxy
    assert map_cache_key.kwargs_fingerprint({"tokenizer": proxy}) == map_cache_key.kwargs_fingerprint(
        {"tokenizer": tb.GigatokenTokenizerProxy(tokenizer)}
    ), "the encoder built ahead keys the map cache otherwise than one built at the resolve"
    _, ids = proxy.encode_batch_offsets(["Built ahead. 🚀"])
    assert ids.tolist() == tokenizer("Built ahead. 🚀", add_special_tokens=False)["input_ids"]


def test_an_offered_hf_call_is_the_one_built_ahead(monkeypatch, no_offer):
    backend = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", backend)
    tokenizer = load_cached_tokenizer(MODEL_NAME)

    tb.offer_encoder_build(tokenizer, "gigatoken")
    tb.build_offered_encoder()
    assert (backend.as_hf_calls, backend.from_json_calls) == (1, 0)
    tb.resolve_tokenizer_backend(tokenizer, "gigatoken")("resolved")

    assert backend.as_hf_calls == 1


def test_an_offered_build_that_diverges_raises_at_the_resolve(monkeypatch, no_offer):
    """The wait loads a dataset: the backend's error belongs to the resolve, where a run without the offer gets it."""
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken(corrupt_encode=lambda ids: ids[:-1]))
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    tb.offer_encoder_build(tokenizer, "gigatoken", hf_call=False)

    tb.build_offered_encoder()

    with pytest.raises(ValueError, match="per-document encoder diverges"):
        tb.resolve_tokenizer_backend(tokenizer, "gigatoken", hf_call=False)


def test_an_offer_no_wait_took_is_built_by_the_resolve_alone(monkeypatch, no_offer):
    """An input that needs no conversion waits on nothing; a later wait must not build for a resolved tokenizer."""
    backend = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", backend)
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    tb.offer_encoder_build(tokenizer, "gigatoken", hf_call=False)

    tb.resolve_tokenizer_backend(tokenizer, "gigatoken", hf_call=False)
    assert not tb.has_offered_encoder_build()
    tb.build_offered_encoder()

    assert backend.from_json_calls == 1


def test_a_token_gained_after_the_offer_drops_the_encoder_built_ahead(monkeypatch, no_offer):
    """The encoder built ahead does not know the token, so the resolve builds from the tokenizer as it is now."""
    backend = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", backend)
    tokenizer = copy.deepcopy(load_cached_tokenizer(MODEL_NAME))
    tb.offer_encoder_build(tokenizer, "gigatoken", hf_call=False)
    tb.build_offered_encoder()
    tokenizer.add_tokens(["<halo_late_token>"])

    proxy = tb.resolve_tokenizer_backend(tokenizer, "gigatoken", hf_call=False)

    assert backend.from_json_calls == 2
    _, ids = proxy.encode_batch_offsets(["a <halo_late_token> b"])
    assert ids.tolist() == tokenizer("a <halo_late_token> b", add_special_tokens=False)["input_ids"]


def test_an_offer_is_taken_by_its_own_tokenizer_only(monkeypatch, no_offer):
    """Another tokenizer, here one that knows a token the offered one does not, resolves to an encoder of its own."""
    backend = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", backend)
    offered, other = load_cached_tokenizer(MODEL_NAME), copy.deepcopy(load_cached_tokenizer(MODEL_NAME))
    other.add_tokens(["<halo_other_token>"])
    tb.offer_encoder_build(offered, "gigatoken", hf_call=False)
    tb.build_offered_encoder()

    _, ids = tb.resolve_tokenizer_backend(other, "gigatoken", hf_call=False).encode_batch_offsets(
        ["a <halo_other_token> b"]
    )

    assert ids.tolist() == other("a <halo_other_token> b", add_special_tokens=False)["input_ids"]
    assert backend.from_json_calls == 2


@pytest.mark.parametrize(("mode", "builds"), [("text", (0, 1)), ("chat", (1, 0))])
def test_the_bake_offers_the_encoder_its_mode_reads(monkeypatch, no_offer, mode, builds):
    """(HF-compatible call builds, per-document encoder builds): a raw-text bake reads the encoder, a chat bake the
    call."""
    backend = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", backend)
    tokenizer = load_cached_tokenizer(MODEL_NAME)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: copy.deepcopy(tokenizer))
    fields = (
        {"text_field": "text"}
        if mode == "text"
        else {"conversation_field": "conversation", "train_on_completions_only": False}
    )
    config = PreprocessingConfig(model_name_or_path=MODEL_NAME, mode=mode, tokenizer_backend="gigatoken", **fields)

    prepare_dataset_tool.load_tokenizer(config)
    assert (backend.as_hf_calls, backend.from_json_calls) == (0, 0), "the tokenizer load built an encoder"
    tb.build_offered_encoder()

    assert (backend.as_hf_calls, backend.from_json_calls) == builds


def test_a_later_offer_replaces_one_nobody_took(monkeypatch, no_offer):
    backend = _FakeGigatoken()
    monkeypatch.setattr(tb, "gigatoken", backend)
    first, second = load_cached_tokenizer(MODEL_NAME), copy.deepcopy(load_cached_tokenizer(MODEL_NAME))
    tb.offer_encoder_build(first, "gigatoken", hf_call=False)
    tb.offer_encoder_build(second, "gigatoken", hf_call=False)

    tb.build_offered_encoder()
    tb.resolve_tokenizer_backend(second, "gigatoken", hf_call=False)

    assert backend.from_json_calls == 1, "the build ahead served a tokenizer nobody resolves"


@pytest.mark.parametrize(("backend", "package"), [("hf", True), ("gigatoken", False)], ids=["hf", "package-missing"])
def test_nothing_is_offered_where_the_resolve_builds_no_encoder(monkeypatch, no_offer, backend, package):
    """A missing package stays the resolve's ImportError, not the tokenizer load's."""
    monkeypatch.setattr(tb, "gigatoken", _FakeGigatoken() if package else None)

    tb.offer_encoder_build(load_cached_tokenizer(MODEL_NAME), backend)

    assert not tb.has_offered_encoder_build()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
