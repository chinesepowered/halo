"""Public auto fused-CE eligibility predicate derived from Liger's applier registry and head-transform contracts."""

from types import SimpleNamespace

import pytest
from transformers import AutoConfig

from halo.model_loading.liger.dispatch import supports_auto_fused_loss


@pytest.mark.parametrize("model_type", ["qwen3", "qwen2", "llama"])
def test_supports_auto_fused_loss_for_standard_causal_families(model_type):
    config = AutoConfig.for_model(model_type)
    assert supports_auto_fused_loss(config) is True


def test_rejects_non_identity_head_transforms_and_unknown_families():
    assert supports_auto_fused_loss(SimpleNamespace(model_type="unknown_family_xyz")) is False

    softcap = AutoConfig.for_model("qwen3")
    softcap.final_logit_softcapping = 30.0
    assert supports_auto_fused_loss(softcap) is False

    scaled = AutoConfig.for_model("qwen3")
    scaled.logits_scaling = 2.0
    assert supports_auto_fused_loss(scaled) is False

    granite = AutoConfig.for_model("granite")
    assert supports_auto_fused_loss(granite) is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
