"""Inkling 2's block attention residual patch: upstream's residual's outputs and input gradients under the eager
attention, from one block state to the full stack and for one and three queries, as plain matmuls; the weightless norm,
upstream's composite on CPU; ``apply_inkling2_patches`` installs both."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual, Inkling2UnweightedRMSNorm
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopUnweightedRMSNorm

from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD,
    _block_attention_residual_forward,
    _unweighted_rms_norm_forward,
    apply_inkling2_patches,
)

HIDDEN = 64
# Inkling-2-Small's 48 layers in blocks of 6: the final residual reads all eight finished blocks.
BLOCK_COUNTS = (0, 1, 8)


def _scored(forward, module, block_states, partial):
    block_states.grad = partial.grad = None
    outputs = torch.stack(forward(module, block_states, partial))
    weights = torch.linspace(-1.0, 1.0, HIDDEN)
    (outputs * weights).sum().backward()
    return outputs.detach(), block_states.grad.clone(), partial.grad.clone()


@pytest.mark.parametrize("num_queries", [1, 3])
@pytest.mark.parametrize("blocks", BLOCK_COUNTS)
def test_the_patch_is_the_upstream_residual(num_queries, blocks):
    torch.manual_seed(0)
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries)
    torch.nn.init.normal_(module.query, std=1.0)
    block_states = torch.randn(2, 7, blocks, HIDDEN, requires_grad=True)
    partial = torch.randn(2, 7, HIDDEN, requires_grad=True)
    expected = _scored(UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD, module, block_states, partial)
    actual = _scored(_block_attention_residual_forward, module, block_states, partial)
    assert actual[0].shape == (num_queries, 2, 7, HIDDEN)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-6)


def _normed(forward, module, states, probe):
    states.grad = None
    out = forward(module, states)
    (out.float() * probe).sum().backward()
    return out.detach(), states.grad.clone()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_weightless_norm_is_upstreams(dtype):
    """Off CUDA the patch is upstream's composite bit for bit; one position at 1e-4 scale, where the ``eps`` term
    dominates its mean square, would show a dropped or misplaced ``eps``."""
    generator = torch.Generator().manual_seed(4)
    values = torch.randn(2, 7, 3, HIDDEN, generator=generator) * 3
    values[0, 0] *= 1e-4
    states = values.to(dtype).requires_grad_()
    probe = torch.randn(2, 7, 3, HIDDEN, generator=generator)
    module = Inkling2UnweightedRMSNorm(eps=1e-6)
    expected = _normed(UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD, module, states, probe)
    actual = _normed(_unweighted_rms_norm_forward, module, states, probe)
    assert actual[0].dtype == dtype
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)


def test_apply_installs_the_residual_and_norm_patches():
    apply_inkling2_patches()
    assert Inkling2BlockAttentionResidual.forward is _block_attention_residual_forward
    assert Inkling2UnweightedRMSNorm.forward is _unweighted_rms_norm_forward
    assert Inkling2LoopUnweightedRMSNorm.forward is _unweighted_rms_norm_forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
