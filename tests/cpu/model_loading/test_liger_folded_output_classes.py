"""After ``ensure_folded_output_classes`` every fused forward liger-kernel ships imports, constructs its output with
keywords the bound class takes, and runs on a family whose decoder output transformers folded into the generic one,
and Muse Glimmer's runs a batch with no image."""

import ast
import importlib
import inspect
import pkgutil
import sys
from dataclasses import fields

import pytest
import torch
from liger_kernel.transformers import model as upstream_models
from liger_kernel.transformers.model import output_classes
from liger_kernel.transformers.model.muse_glimmer import lce_forward as muse_glimmer_lce_forward
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration, Qwen3Config
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerModelOutputWithPast
from transformers.utils import ModelOutput

from halo.model_loading.liger import dispatch
from halo.model_loading.liger.upstream_outputs import ensure_folded_output_classes
from tests.common.models import TINY_MUSE_GLIMMER_CONFIG, TINY_QWEN3_CONFIG
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

FUSED_FORWARD_MODULES = sorted(
    f"{upstream_models.__name__}.{info.name}" for info in pkgutil.iter_modules(upstream_models.__path__)
)
# The fused forward upstream binds to a folded family's composite class, by the tiny model it is called on.
FOLDED_FAMILIES = {
    "qwen3_5_moe": ("liger_kernel.transformers.model.qwen3_5_moe", "lce_forward_conditional_generation")
}


def _output_constructions(module) -> list[tuple[type, set[str]]]:
    """``(output class, keywords)`` for each call in ``module``'s source that constructs a ``ModelOutput``."""
    constructions = []
    for node in ast.walk(ast.parse(inspect.getsource(module))):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            continue
        bound = getattr(module, node.func.id, None)
        if isinstance(bound, type) and issubclass(bound, ModelOutput):
            constructions.append((bound, {keyword.arg for keyword in node.keywords if keyword.arg}))
    return constructions


def _accepted(output_class: type, keyword: str) -> bool:
    """Whether the class takes ``keyword`` though no field carries it: transformers 5.24 renamed ``past_key_values`` to
    ``cache`` and still takes the old name, with a deprecation warning, as liger-kernel's forwards pass it."""
    try:
        output_class(**{keyword: None})
    except TypeError:
        return False
    return True


def test_the_roster_reads_modules_that_construct_outputs():
    ensure_folded_output_classes()
    constructing = [name for name in FUSED_FORWARD_MODULES if _output_constructions(importlib.import_module(name))]
    assert len(constructing) > 30, constructing


def test_a_fused_forward_imports_and_its_output_takes_what_it_passes(subtests):
    assert FUSED_FORWARD_MODULES, "the sweep found no liger fused-forward module"
    ensure_folded_output_classes()
    for module_name in FUSED_FORWARD_MODULES:
        with subtests.test(module_name):
            module = importlib.import_module(module_name)
            for output_class, keywords in _output_constructions(module):
                unknown = {
                    keyword
                    for keyword in keywords - {field.name for field in fields(output_class)}
                    if not _accepted(output_class, keyword)
                }
                assert not unknown, f"{module_name} passes {sorted(unknown)} to {output_class.__name__}"


@pytest.mark.parametrize("family", FOLDED_FAMILIES)
def test_a_folded_family_fused_forward_returns_the_stock_loss(family):
    """``skip_logits=False`` keeps the loss on the model's own function, so the forward runs without Triton."""
    ensure_folded_output_classes()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES[family]).eval()
    input_ids = torch.randint(3, model.config.text_config.vocab_size, (2, 8))
    stock = model(input_ids=input_ids, labels=input_ids)
    module_name, forward = FOLDED_FAMILIES[family]
    fused = getattr(importlib.import_module(module_name), forward)(
        model, input_ids=input_ids, labels=input_ids, skip_logits=False
    )
    assert fused.rope_deltas is None
    torch.testing.assert_close(fused.loss, stock.loss)
    torch.testing.assert_close(fused.logits, stock.logits)


def test_muse_glimmers_fused_forward_returns_the_stock_loss_on_a_batch_with_no_image():
    """``skip_logits=False`` as above: the path that skips the logits plane is the Triton kernel, which no CPU runs."""
    ensure_folded_output_classes()
    torch.manual_seed(0)
    config = MuseGlimmerConfig(**TINY_MUSE_GLIMMER_CONFIG)
    model = MuseGlimmerForConditionalGeneration(config).eval()
    input_ids = torch.randint(5, config.text_config.vocab_size, (2, 8))
    stock = model(input_ids=input_ids, labels=input_ids)
    fused = muse_glimmer_lce_forward(model, input_ids=input_ids, labels=input_ids, skip_logits=False)
    assert fused.image_hidden_states is None
    assert torch.equal(fused.loss, stock.loss) and torch.equal(fused.logits, stock.logits)
    pooled = torch.ones(1, 2)
    image_outputs = BaseModelOutputWithPooling(pooler_output=pooled)
    assert MuseGlimmerModelOutputWithPast(image_outputs=image_outputs).image_hidden_states is pooled


def test_transformers_still_raises_on_muse_glimmers_image_hidden_states_without_an_image():
    """The canary of ``patch_muse_glimmer_image_hidden_states``: once the stock property returns, the patch goes."""
    ensure_folded_output_classes()
    stock = MuseGlimmerModelOutputWithPast.image_hidden_states.fget.__wrapped__
    with pytest.raises(AttributeError, match="pooler_output"):
        stock(MuseGlimmerModelOutputWithPast())


def test_sanitizing_a_liger_config_supplies_the_classes_upstream_appliers_import(monkeypatch):
    """HF Trainer calls upstream's applier itself at ``train()``, after the trainer sanitized the config."""
    name = "LigerQwen3VLCausalLMOutputWithPast"
    module_name = "liger_kernel.transformers.model.qwen3_vl"
    monkeypatch.delattr(output_classes, name, raising=False)
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    with pytest.raises(ImportError, match=name):
        importlib.import_module(module_name)
    dispatch.sanitize_liger_config({}, needs_ep_layers=False, model_config=Qwen3Config(**TINY_QWEN3_CONFIG))
    importlib.import_module(module_name)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
