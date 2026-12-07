"""The preparation tool's tokenizer load: the cyclic collector is held off for the load alone, the vocabulary is
counted only for a DEBUG log, and a gigatoken bake's encoder is offered, not built."""

import gc
import logging
from collections import deque

import pytest
from transformers import AutoProcessor, AutoTokenizer

from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.model_loading import tokenizer_backend
from halo.model_loading.tokenizer_setup import cyclic_collector_paused


class _Tokenizer:
    """Stands in for a loaded tokenizer; counting its vocabulary is recorded."""

    pad_token = "<pad>"
    eos_token = "<eos>"
    chat_template = None

    def __init__(self):
        self.counted = 0

    def __len__(self):
        self.counted += 1
        return 7


class _Processor:
    def __init__(self):
        self.tokenizer = _Tokenizer()
        self.chat_template = None


@pytest.fixture
def collector_during_load(monkeypatch):
    """Whether the collector was enabled while each ``from_pretrained`` ran."""
    seen = []

    def load_tokenizer(*args, **kwargs):
        seen.append(gc.isenabled())
        return _Tokenizer()

    def load_processor(*args, **kwargs):
        seen.append(gc.isenabled())
        return _Processor()

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", load_processor)
    return seen


def _config(**kwargs) -> PreprocessingConfig:
    return PreprocessingConfig(model_name_or_path="stub", mode="text", text_field="text", **kwargs)


def test_the_collector_is_off_inside_the_block_and_back_after():
    assert gc.isenabled()
    with cyclic_collector_paused():
        assert not gc.isenabled()
    assert gc.isenabled()


def test_the_collector_comes_back_when_the_load_raises():
    with pytest.raises(OSError), cyclic_collector_paused():
        raise OSError("no tokenizer file")
    assert gc.isenabled()


def test_a_collector_the_caller_disabled_stays_disabled():
    gc.disable()
    try:
        with cyclic_collector_paused():
            pass
        assert not gc.isenabled(), "the pause enabled a collector its caller had turned off"
    finally:
        gc.enable()


def test_the_tokenizer_loads_with_the_collector_off(collector_during_load):
    prepare_dataset_tool.load_tokenizer(_config())

    assert collector_during_load == [False]
    assert gc.isenabled()


def test_the_vlm_processor_loads_with_the_collector_off(collector_during_load, monkeypatch, caplog):
    monkeypatch.setattr(prepare_dataset_tool, "apply_image_pixel_bounds", lambda *args: None)

    with caplog.at_level(logging.INFO, logger=prepare_dataset_tool.__name__):
        processor = prepare_dataset_tool.load_vlm_processor(_config())

    assert collector_during_load == [False]
    assert gc.isenabled()
    assert processor.tokenizer.counted == 0, "an INFO run paid for the vocabulary count"


def test_the_vocabulary_is_counted_for_a_debug_log_only(collector_during_load, caplog):
    with caplog.at_level(logging.INFO, logger=prepare_dataset_tool.__name__):
        quiet = prepare_dataset_tool.load_tokenizer(_config())
    assert quiet.counted == 0, "an INFO run paid for the vocabulary count"
    assert "Pad token: <pad>" in caplog.text

    with caplog.at_level(logging.DEBUG, logger=prepare_dataset_tool.__name__):
        verbose = prepare_dataset_tool.load_tokenizer(_config())
    assert verbose.counted == 1
    assert "Tokenizer vocab size: 7" in caplog.text


@pytest.mark.parametrize(("backend", "offered"), [("gigatoken", True), ("hf", False)])
def test_the_load_offers_a_gigatoken_encoder_and_builds_nothing(collector_during_load, monkeypatch, backend, offered):
    """The build belongs to the input load's wait or the resolve: a caller that only loads the tokenizer pays none,
    and gets the tokenizer back as loaded."""

    class _Unbuildable:
        def __getattr__(self, name):
            raise AssertionError(f"the tokenizer load reached gigatoken.{name}")

    monkeypatch.setattr(tokenizer_backend, "gigatoken", _Unbuildable())
    monkeypatch.setattr(tokenizer_backend, "_encoder_offers", deque(maxlen=1))

    tokenizer = prepare_dataset_tool.load_tokenizer(_config(tokenizer_backend=backend))

    assert type(tokenizer) is _Tokenizer
    assert tokenizer_backend.has_offered_encoder_build() is offered


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
