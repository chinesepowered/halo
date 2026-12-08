"""A weightless RMS norm, ``(x.float() * rsqrt(x.float().square().mean(-1) + eps)).to(x.dtype)``, as one Triton
kernel each way, bit for bit torch's eager composite and its autograd. A row's sums follow torch's reduction kernel
over a contiguous fp32 row of ``128 * k`` columns: one warp per row, each lane adding four consecutive floats per step,
at a stride of 128 columns, into four accumulators that it then adds in order, and the lanes folded in halves as the
warp's shuffle tree. Every product and sum rounds on its own, as torch's separate kernels round them."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import rsqrt

# The columns one step of a row's warp reads: 32 lanes of four floats.
_STEP_COLUMNS = 128
# torch splits a row across warps from 256 values a lane, and across two or four warps when a block holds fewer than
# 8 rows; those rows sum in another order, which the composite keeps.
_MAX_WIDTH = 32 * 256
_MIN_ROWS = 16
_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


@triton.jit
def _fold(lanes, WIDTH: tl.constexpr):
    """``lanes[i] + lanes[i + WIDTH // 2]``: one level of a warp's shuffle-down tree."""
    low, high = tl.split(tl.trans(tl.reshape(lanes, (2, WIDTH // 2))))
    return low + high


@triton.jit
def _torch_row_sum(acc):
    """A row's ``[32, 4]`` lane accumulators summed as torch's reduction combines them: each lane's four in order,
    then the lanes in halves at offsets 16, 8, 4, 2 and 1."""
    even, odd = tl.split(tl.reshape(acc, (32, 2, 2)))
    first, third = tl.split(even)
    second, fourth = tl.split(odd)
    lanes = ((first + second) + third) + fourth
    lanes = _fold(lanes, 32)
    lanes = _fold(lanes, 16)
    lanes = _fold(lanes, 8)
    lanes = _fold(lanes, 4)
    return tl.sum(_fold(lanes, 2), axis=0)


# The row stride and width change between calls; specialized, each class of them would compile its own binary mid-run.
@triton.jit(do_not_specialize=["row_stride", "steps"])
def _norm_fwd_kernel(x_ptr, y_ptr, rstd_ptr, row_stride, steps, eps, inv_width):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, 32)[:, None] * 4 + tl.arange(0, 4)[None, :]
    x_row = x_ptr + row * row_stride
    acc = tl.zeros((32, 4), dtype=tl.float32)
    for step in range(steps):
        x = tl.load(x_row + step * 128 + columns).to(tl.float32)
        acc = acc + x * x
    rstd = rsqrt(_torch_row_sum(acc) * inv_width + eps)
    tl.store(rstd_ptr + row, rstd)
    y_row = y_ptr + row * steps * 128
    for step in range(steps):
        x = tl.load(x_row + step * 128 + columns).to(tl.float32)
        tl.store(y_row + step * 128 + columns, (x * rstd).to(y_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["row_stride", "steps"])
def _norm_bwd_kernel(
    x_ptr, grad_ptr, rstd_ptr, dx_ptr, d_square_ptr, row_stride, steps, inv_width, SPLIT: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, 32)[:, None] * 4 + tl.arange(0, 4)[None, :]
    x_row = x_ptr + row * row_stride
    grad_row = grad_ptr + row * steps * 128
    rstd = tl.load(rstd_ptr + row)
    acc = tl.zeros((32, 4), dtype=tl.float32)
    for step in range(steps):
        x = tl.load(x_row + step * 128 + columns).to(tl.float32)
        grad = tl.load(grad_row + step * 128 + columns).to(tl.float32)
        acc = acc + grad * x
    # rsqrt's backward, (-0.5 * grad) * rstd ** 3 with the cube as two products, then the mean's, times 1 / width.
    square_grad = ((-0.5 * _torch_row_sum(acc)) * ((rstd * rstd) * rstd)) * inv_width
    out_offset = row * steps * 128
    for step in range(steps):
        x = tl.load(x_row + step * 128 + columns).to(tl.float32)
        grad = tl.load(grad_row + step * 128 + columns).to(tl.float32)
        through_scale = grad * rstd
        through_square = square_grad * (2.0 * x)
        offsets = out_offset + step * 128 + columns
        if SPLIT:
            tl.store(dx_ptr + offsets, through_scale)
            tl.store(d_square_ptr + offsets, through_square)
        else:
            tl.store(dx_ptr + offsets, (through_scale + through_square).to(dx_ptr.dtype.element_ty))


def _launch(kernel, rows: int, *args) -> None:
    """One warp per row, fused multiply-adds off: torch rounds each product and each sum on its own."""
    kernel[(rows,)](*args, num_warps=1, enable_fp_fusion=False)


@functools.cache
def _inverse_width(width: int) -> float:
    """``1 / width`` rounded once to fp32, the factor torch's mean multiplies a row's sum by."""
    return (torch.ones((), dtype=torch.float32) / width).item()


class _WeightlessRmsNorm(torch.autograd.Function):
    """Takes the input twice, as the composite's product and its square: an fp32 input is the composite's own tensor,
    so autograd adds the two terms of its gradient to whatever else that tensor's gradient gathers one at a time, the
    product's first. A narrower input's terms meet in the fp32 copy the composite casts back from, and return summed."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, x_squared: torch.Tensor, eps: float) -> torch.Tensor:
        rows = x.reshape(-1, x.shape[-1])
        rows = rows if rows.stride(-1) == 1 else rows.contiguous()
        n_rows, width = rows.shape
        y = torch.empty((n_rows, width), device=x.device, dtype=x.dtype)
        rstd = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        steps = width // _STEP_COLUMNS
        _launch(_norm_fwd_kernel, n_rows, rows, y, rstd, rows.stride(0), steps, eps, _inverse_width(width))
        ctx.save_for_backward(rows, rstd)
        return y.view(x.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        rows, rstd = ctx.saved_tensors
        n_rows, width = rows.shape
        grad = grad_out.reshape(n_rows, width).contiguous()
        split = rows.dtype == torch.float32
        dx = torch.empty((n_rows, width), device=rows.device, dtype=rows.dtype)
        d_square = torch.empty_like(dx) if split else dx
        steps = width // _STEP_COLUMNS
        _launch(
            _norm_bwd_kernel,
            n_rows,
            rows,
            grad,
            rstd,
            dx,
            d_square,
            rows.stride(0),
            steps,
            _inverse_width(width),
            split,
        )
        shape = grad_out.shape
        return dx.view(shape), (d_square.view(shape) if split else None), None


def uses_weightless_rms_norm_kernel(x: torch.Tensor) -> bool:
    """Whether :func:`weightless_rms_norm` serves ``x``: on CUDA, in fp32, bf16 or fp16, with a last axis of a multiple
    of 128 columns from 256 to 8,064 and at least 16 rows, the layouts whose order it reproduces."""
    width = x.shape[-1]
    return (
        x.is_cuda
        and x.dtype in _DTYPES
        and width % _STEP_COLUMNS == 0
        and _STEP_COLUMNS < width < _MAX_WIDTH
        and x.numel() >= _MIN_ROWS * width
    )


def weightless_rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """``(x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)).to(x.dtype)`` and its gradient,
    bit for bit, for an ``x`` that :func:`uses_weightless_rms_norm_kernel` accepts."""
    return _WeightlessRmsNorm.apply(x, x, eps)


def warm_weightless_rms_norm_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile both directions for one dtype; one binary serves every width. Rank-local."""
    x = torch.zeros(_MIN_ROWS, 2 * _STEP_COLUMNS, device=device, dtype=dtype, requires_grad=True)
    torch.autograd.grad(weightless_rms_norm(x, 1e-6).float().sum(), x)
