"""The attention-residual kernels against the eager residual, run under ``TRITON_INTERPRET=1``, which the caller sets
before Triton is imported: the outputs and both input gradients over the shapes Inkling 2 hands them."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from halo.kernels.attention_residual import attention_residual

_HIDDEN = 96
_EPS = 1e-6
# (blocks, queries, block-state dtype, partial dtype, block states a slice of a wider stack): the first layer's empty
# stack, the decoder's run-dtype blocks under an fp32 partial (the MLP input) and a run-dtype one (the attention
# input), and the message read's slice of the previous pass's blocks.
CASES = (
    (0, 1, torch.float32, torch.float32, False),
    (3, 3, torch.float32, torch.float32, False),
    (5, 1, torch.bfloat16, torch.float32, False),
    (2, 4, torch.bfloat16, torch.bfloat16, True),
)


def eager_attention_residual(states, partial, queries, eps):
    """The toolkit's eager form: the stacked states normalized in fp32, then two matmuls and a softmax over blocks."""
    stacked = F.rms_norm(torch.cat([states, partial.unsqueeze(-2)], dim=-2).float(), (states.shape[-1],), eps=eps)
    weights = (stacked @ queries.T * states.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def _inputs(blocks: int, queries: int, states_dtype, partial_dtype, sliced: bool, seed: int):
    generator = torch.Generator().manual_seed(seed)
    stack = (torch.randn(2, 5, blocks + 2, _HIDDEN, generator=generator) * 2).to(states_dtype).requires_grad_()
    states = stack[:, :, 2:] if sliced else stack[:, :, :blocks]
    partial = (torch.randn(2, 5, _HIDDEN, generator=generator) * 3).to(partial_dtype).requires_grad_()
    probe = torch.randn(2, 5, queries, _HIDDEN, generator=generator)
    return stack, states, partial, torch.randn(queries, _HIDDEN, generator=generator), probe


def interpreted_residual_findings() -> list[str]:
    """Empty when every case's output and its gradients toward the stack and the partial match the eager form."""
    findings = []
    for seed, (blocks, queries, states_dtype, partial_dtype, sliced) in enumerate(CASES):
        label = f"{blocks} blocks, {queries} queries, {states_dtype} states, {partial_dtype} partial, sliced={sliced}"
        results = []
        for forward in (eager_attention_residual, attention_residual):
            stack, states, partial, query, probe = _inputs(blocks, queries, states_dtype, partial_dtype, sliced, seed)
            out = forward(states, partial, query, _EPS)
            (out * probe).sum().backward()
            results.append((out.detach(), stack.grad.float(), partial.grad.float()))
        (expected, *expected_grads), (actual, *actual_grads) = results
        if actual.shape != (2, 5, queries, _HIDDEN) or actual.dtype != torch.float32:
            findings.append(f"{label}: output {tuple(actual.shape)} {actual.dtype}")
            continue
        # A bf16 gradient may round the other way off the eager form's fp32 sum: one bf16 ulp at these magnitudes.
        tolerance = 1e-2 if torch.bfloat16 in (states_dtype, partial_dtype) else 1e-5
        compared = (
            ("output", actual, expected),
            *zip(("d_stack", "d_partial"), actual_grads, expected_grads, strict=True),
        )
        for name, got, want in compared:
            error = (got - want).abs().max().item()
            if error > tolerance * max(want.abs().max().item(), 1.0):
                findings.append(f"{label}: {name} off by {error:.3g}")
    return findings
