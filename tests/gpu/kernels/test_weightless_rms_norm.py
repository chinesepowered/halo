#!/usr/bin/env python
"""Inkling 2's weightless norm on its Triton kernel is upstream's composite bit for bit, output and input gradient, in
fp32 and bf16, at Mini's width (2304), Small's (4608) and the smallest the kernel takes (256), from the fewest rows it
takes to 16,384, on a strided view, and with rows where ``eps`` dominates or the values are large, also where the input
feeds other ops before and after the norm, as Mini's message gate feeds its hidden state to the norm and the mix; a call
the kernel does not take falls back to upstream."""

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2UnweightedRMSNorm

from halo.kernels.weightless_rms_norm import uses_weightless_rms_norm_kernel
from halo.models.families.inkling2 import UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD, _unweighted_rms_norm_forward
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
# (rows, width, the input a strided slice of a [rows, 4, width] stack)
SHAPES = (
    (16, 2304, False),
    (1000, 2304, False),
    (16384, 2304, False),
    (4096, 2304, True),
    (512, 4608, False),
    (64, 256, False),
)


def _scored(forward, module, rows: int, width: int, strided: bool, dtype: torch.dtype, seed: int):
    """``forward``'s output and input gradient on the seed's input: a stack's slice when ``strided``, else a copy."""
    generator = torch.Generator(device=DEV).manual_seed(seed)
    stack = torch.randn(rows, 4, width, device=DEV, generator=generator) * 3
    stack[0] *= 1e-4
    stack[1] *= 1e3
    stack = stack.to(dtype).requires_grad_()
    probe = torch.randn(rows, width, device=DEV, generator=generator)
    leaf = stack if strided else stack[:, 0].detach().clone().requires_grad_()
    values = stack[:, 2] if strided else leaf
    assert uses_weightless_rms_norm_kernel(values), f"{rows} x {width}: the kernel does not take the call"
    out = forward(module, values)
    (out.float() * probe).sum().backward()
    return out.detach(), (stack.grad[:, 2] if strided else leaf.grad).clone()


def check_bit_for_bit(dtype: torch.dtype) -> None:
    module = Inkling2UnweightedRMSNorm(eps=1e-6)
    for seed, shape in enumerate(SHAPES):
        want_out, want_grad = _scored(UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD, module, *shape, dtype, seed)
        got_out, got_grad = _scored(_unweighted_rms_norm_forward, module, *shape, dtype, seed)
        assert got_out.dtype == dtype
        for name, got, want in (("output", got_out, want_out), ("d_input", got_grad, want_grad)):
            differing = (got != want).sum().item()
            assert differing == 0, f"{dtype} {shape}: {differing} of {want.numel()} {name} values differ"


def _shared_input_grad(forward, module, dtype: torch.dtype, seed: int) -> torch.Tensor:
    """The input gradient when ops made before and after the norm read the input too: an fp32 input's gradient then
    gathers the norm's two terms among theirs, in an order the kernel has to keep."""
    generator = torch.Generator(device=DEV).manual_seed(seed)
    values = (torch.randn(4096, 2304, device=DEV, generator=generator) * 3).to(dtype).requires_grad_()
    before, after, probe = (torch.randn(4096, 2304, device=DEV, generator=generator) for _ in range(3))
    early = values.float() * before
    out = forward(module, values)
    late = values.float() * after
    (early.sum() + (out.float() * probe).sum() + late.sum()).backward()
    return values.grad.clone()


def check_shared_input(dtype: torch.dtype) -> None:
    module = Inkling2UnweightedRMSNorm(eps=1e-6)
    want = _shared_input_grad(UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD, module, dtype, 7)
    got = _shared_input_grad(_unweighted_rms_norm_forward, module, dtype, 7)
    differing = (got != want).sum().item()
    assert differing == 0, f"{dtype}: {differing} of {want.numel()} input-gradient values differ"


def check_falls_back_to_upstream() -> None:
    module = Inkling2UnweightedRMSNorm(eps=1e-6)
    for rows, width in ((7, 2304), (64, 128), (64, 2300)):
        values = torch.randn(rows, width, device=DEV).requires_grad_()
        assert not uses_weightless_rms_norm_kernel(values), f"{rows} x {width}: the kernel took the call"
        assert torch.equal(
            _unweighted_rms_norm_forward(module, values), UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD(module, values)
        )


@gpu_test_main(exact_world_size=1, prefix="weightless_rms_norm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "fp32_bit_for_bit", lambda: check_bit_for_bit(torch.float32))
    record_check(checks, "bf16_bit_for_bit", lambda: check_bit_for_bit(torch.bfloat16))
    record_check(checks, "fp32_shared_input", lambda: check_shared_input(torch.float32))
    record_check(checks, "bf16_shared_input", lambda: check_shared_input(torch.bfloat16))
    record_check(checks, "falls_back_to_upstream", check_falls_back_to_upstream)
    return {"checks": checks}


if __name__ == "__main__":
    run()
