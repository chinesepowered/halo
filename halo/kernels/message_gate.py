"""Inkling-2-Mini's message-gate mix as a Triton kernel each way: ``(1 - tanh(forget)) * hidden + tanh(gain) *
message`` from the two gate projections' outputs, bit for bit torch's output and gradients, in one launch each way
where torch takes six forward and about ten backward."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.libdevice import fma, tanh

# Columns of one program.
_BLOCK = 1024


# The row count changes with every batch; specialized, each class of it would compile its own binary mid-run.
@triton.jit(do_not_specialize=["n_rows", "stride_hidden", "stride_message"])
def _mix_fwd_kernel(
    forget_ptr,
    gain_ptr,
    hidden_ptr,
    message_ptr,
    out_ptr,
    n_rows,
    hidden,
    stride_hidden,
    stride_message,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    forget = tanh(tl.load(forget_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32))
    gain = tanh(tl.load(gain_ptr + row * hidden + cols, mask=in_col, other=0.0).to(tl.float32))
    h = tl.load(hidden_ptr + row * stride_hidden + cols, mask=in_col, other=0.0)
    m = tl.load(message_ptr + row * stride_message + cols, mask=in_col, other=0.0)
    tl.store(out_ptr + row * hidden + cols, (1.0 - forget) * h + gain * m, mask=in_col)


@triton.jit(do_not_specialize=["n_rows", "stride_hidden", "stride_message"])
def _mix_bwd_kernel(
    forget_ptr,
    gain_ptr,
    hidden_ptr,
    message_ptr,
    grad_ptr,
    d_forget_ptr,
    d_gain_ptr,
    d_hidden_ptr,
    d_message_ptr,
    n_rows,
    hidden,
    stride_hidden,
    stride_message,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_col = cols < hidden
    offsets = row * hidden + cols
    forget = tanh(tl.load(forget_ptr + offsets, mask=in_col, other=0.0).to(tl.float32))
    gain = tanh(tl.load(gain_ptr + offsets, mask=in_col, other=0.0).to(tl.float32))
    h = tl.load(hidden_ptr + row * stride_hidden + cols, mask=in_col, other=0.0)
    m = tl.load(message_ptr + row * stride_message + cols, mask=in_col, other=0.0)
    grad = tl.load(grad_ptr + offsets, mask=in_col, other=0.0)
    tl.store(d_hidden_ptr + offsets, grad * (1.0 - forget), mask=in_col)
    tl.store(d_message_ptr + offsets, grad * gain, mask=in_col)
    # torch's tanh backward, grad * (1 - y * y), as its CUDA build contracts it: one rounding for 1 - y * y.
    d_forget = -(grad * h) * fma(-forget, forget, 1.0)
    d_gain = (grad * m) * fma(-gain, gain, 1.0)
    tl.store(d_forget_ptr + offsets, d_forget.to(d_forget_ptr.dtype.element_ty), mask=in_col)
    tl.store(d_gain_ptr + offsets, d_gain.to(d_gain_ptr.dtype.element_ty), mask=in_col)


def _rows(tensor: torch.Tensor) -> torch.Tensor:
    """``[..., H]`` as ``[rows, H]``: a view where the rows step uniformly, contiguous along ``H``."""
    rows = tensor.reshape(-1, tensor.shape[-1])
    return rows if rows.stride(-1) == 1 else rows.contiguous()


def _launch(kernel, n_rows: int, width: int, *args) -> None:
    """One program per ``_BLOCK`` columns of a row. Fused multiply-adds off: torch rounds each product and each sum on
    its own, and a contracted ``a * b + c`` rounds once."""
    kernel[(n_rows, triton.cdiv(width, _BLOCK))](*args, BLOCK=_BLOCK, enable_fp_fusion=False)


class _GatedMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, forget: torch.Tensor, gain: torch.Tensor, hidden_states: torch.Tensor, message: torch.Tensor):
        lead, width = hidden_states.shape[:-1], hidden_states.shape[-1]
        forget_rows, gain_rows = forget.reshape(-1, width).contiguous(), gain.reshape(-1, width).contiguous()
        hidden_rows, message_rows = _rows(hidden_states), _rows(message)
        n_rows = hidden_rows.shape[0]
        out = torch.empty((n_rows, width), device=hidden_states.device, dtype=torch.float32)
        if n_rows:
            _launch(
                _mix_fwd_kernel,
                n_rows,
                width,
                forget_rows,
                gain_rows,
                hidden_rows,
                message_rows,
                out,
                n_rows,
                width,
                hidden_rows.stride(0),
                message_rows.stride(0),
            )
        ctx.save_for_backward(forget_rows, gain_rows, hidden_rows, message_rows)
        ctx.lead = lead
        return out.view(*lead, width)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        forget_rows, gain_rows, hidden_rows, message_rows = ctx.saved_tensors
        n_rows, width = hidden_rows.shape
        grad = grad_out.reshape(n_rows, width).float().contiguous()
        d_forget, d_gain = torch.empty_like(forget_rows), torch.empty_like(gain_rows)
        d_hidden = torch.empty((n_rows, width), device=grad.device, dtype=torch.float32)
        d_message = torch.empty_like(d_hidden)
        if n_rows:
            _launch(
                _mix_bwd_kernel,
                n_rows,
                width,
                forget_rows,
                gain_rows,
                hidden_rows,
                message_rows,
                grad,
                d_forget,
                d_gain,
                d_hidden,
                d_message,
                n_rows,
                width,
                hidden_rows.stride(0),
                message_rows.stride(0),
            )
        lead = ctx.lead
        return (
            d_forget.view(*lead, width),
            d_gain.view(*lead, width),
            d_hidden.view(*lead, width),
            d_message.view(*lead, width),
        )


def gated_message_mix(
    forget: torch.Tensor, gain: torch.Tensor, hidden_states: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """``(1 - tanh(forget.float())) * hidden_states + tanh(gain.float()) * message`` for fp32 ``hidden_states`` and
    ``message``, the gate projections' outputs read in their own dtype; their gradients return in that dtype. CUDA
    only."""
    return _GatedMix.apply(forget, gain, hidden_states, message)


def warm_message_gate_kernels(
    device: torch.device, hidden: int, forget_dtype: torch.dtype, gain_dtype: torch.dtype
) -> None:
    """Compile the mix, both directions, for one row at ``hidden`` columns. Rank-local."""
    states = [torch.zeros(1, hidden, device=device, requires_grad=True) for _ in range(2)]
    gates = [
        torch.zeros(1, hidden, device=device, dtype=dtype, requires_grad=True) for dtype in (forget_dtype, gain_dtype)
    ]
    mixed = gated_message_mix(*gates, *states)
    torch.autograd.grad(mixed.sum(), (*states, *gates))
