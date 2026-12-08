"""Inkling 2's attention residuals as Triton kernels: learned queries attend over a position's block states and its
partial state, each RMS-normalized, one program per position each way. The eager form materializes the stacked states
in fp32, their normalized copy and the scores, and runs a dozen launches each way; these read the states where they lie,
keep each position's per-block scalars in registers and write the output, or the two input gradients, once."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# The block states (and the partial) one position attends over, and the queries one call carries: the rows and lanes of
# a program's scalar tiles. Inkling-2-Small's last residual reads eight blocks and its partial, Mini's message read four
# queries.
MAX_BLOCKS = 16
MAX_QUERIES = 4
# Columns of one pass over a state.
_BLOCK = 512


@triton.jit
def _load_state(states_ptr, partial_ptr, token, block, n_blocks, cols, in_col, stride_token, stride_block, hidden):
    """Block ``block`` of ``token`` in fp32: a finished block state, or the partial state past the last one."""
    if block < n_blocks:
        x = tl.load(states_ptr + token * stride_token + block * stride_block + cols, mask=in_col, other=0.0)
        x = x.to(tl.float32)
    else:
        x = tl.load(partial_ptr + token * hidden + cols, mask=in_col, other=0.0).to(tl.float32)
    return x


@triton.jit
def _block_dots(
    states_ptr,
    partial_ptr,
    vectors_ptr,
    token,
    n_blocks,
    n_vectors,
    hidden,
    stride_token,
    stride_block,
    stride_vectors,
    MAX_BLOCKS: tl.constexpr,
    MAX_QUERIES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``(sum of squares [MAX_BLOCKS], dots [MAX_BLOCKS, MAX_QUERIES])`` of each block state with ``n_vectors`` rows of
    ``vectors_ptr`` (the queries, or this position's output gradients), unnormalized."""
    rows = tl.arange(0, MAX_BLOCKS)
    lanes = tl.arange(0, MAX_QUERIES)
    in_lane = lanes < n_vectors
    squares = tl.zeros((MAX_BLOCKS,), dtype=tl.float32)
    dots = tl.zeros((MAX_BLOCKS, MAX_QUERIES), dtype=tl.float32)
    for block in range(0, n_blocks + 1):
        square_acc = tl.zeros((BLOCK,), dtype=tl.float32)
        dot_acc = tl.zeros((MAX_QUERIES, BLOCK), dtype=tl.float32)
        for start in range(0, hidden, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            in_col = cols < hidden
            x = _load_state(
                states_ptr, partial_ptr, token, block, n_blocks, cols, in_col, stride_token, stride_block, hidden
            )
            vectors = tl.load(
                vectors_ptr + lanes[:, None] * stride_vectors + cols[None, :],
                mask=in_lane[:, None] & in_col[None, :],
                other=0.0,
            ).to(tl.float32)
            square_acc += x * x
            dot_acc += vectors * x[None, :]
        squares = tl.where(rows == block, tl.sum(square_acc, axis=0), squares)
        dots = tl.where((rows == block)[:, None], tl.sum(dot_acc, axis=1)[None, :], dots)
    return squares, dots


@triton.jit
def _block_weights(
    squares, query_dots, n_blocks, n_queries, hidden, eps, scale, MAX_BLOCKS: tl.constexpr, MAX_QUERIES: tl.constexpr
):
    """``(rstd [MAX_BLOCKS], scores, weights [MAX_BLOCKS, MAX_QUERIES])``: each block's RMS scale and, per query, the
    softmax over the blocks of the normalized states' scaled dot products."""
    rows = tl.arange(0, MAX_BLOCKS)
    lanes = tl.arange(0, MAX_QUERIES)
    valid = (rows <= n_blocks)[:, None] & (lanes < n_queries)[None, :]
    rstd = tl.rsqrt(squares / hidden + eps)
    scores = tl.where(valid, query_dots * rstd[:, None] * scale, 0.0)
    # The partial state is every query's block, so a real query's peak is a score; a padding lane's is 0.
    peak = tl.max(tl.where(valid, scores, float("-inf")), axis=0)
    peak = tl.where(lanes < n_queries, peak, 0.0)
    exps = tl.where(valid, tl.exp(scores - peak[None, :]), 0.0)
    total = tl.sum(exps, axis=0)
    weights = exps / tl.where(total > 0.0, total, 1.0)[None, :]
    return rstd, scores, weights


@triton.jit
def _column(tile, block, MAX_BLOCKS: tl.constexpr):
    """Row ``block`` of a ``[MAX_BLOCKS, MAX_QUERIES]`` tile, as ``[MAX_QUERIES]``."""
    rows = tl.arange(0, MAX_BLOCKS)
    return tl.sum(tl.where((rows == block)[:, None], tile, 0.0), axis=0)


@triton.jit
def _entry(vector, block, MAX_BLOCKS: tl.constexpr):
    rows = tl.arange(0, MAX_BLOCKS)
    return tl.sum(tl.where(rows == block, vector, 0.0), axis=0)


# The position count and the block count change between calls; specialized, each class of them would compile its own
# binary mid-run.
@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "n_queries", "stride_token", "stride_block"])
def _residual_fwd_kernel(
    states_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    n_tokens,
    n_blocks,
    n_queries,
    hidden,
    stride_token,
    stride_block,
    eps,
    scale,
    MAX_BLOCKS: tl.constexpr,
    MAX_QUERIES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, MAX_QUERIES)
    in_lane = lanes < n_queries
    squares, query_dots = _block_dots(
        states_ptr,
        partial_ptr,
        query_ptr,
        token,
        n_blocks,
        n_queries,
        hidden,
        stride_token,
        stride_block,
        hidden,
        MAX_BLOCKS,
        MAX_QUERIES,
        BLOCK,
    )
    rstd, _, weights = _block_weights(
        squares, query_dots, n_blocks, n_queries, hidden, eps, scale, MAX_BLOCKS, MAX_QUERIES
    )
    out_base = out_ptr + token * n_queries * hidden
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        acc = tl.zeros((MAX_QUERIES, BLOCK), dtype=tl.float32)
        for block in range(0, n_blocks + 1):
            x = _load_state(
                states_ptr, partial_ptr, token, block, n_blocks, cols, in_col, stride_token, stride_block, hidden
            )
            coefficient = _column(weights, block, MAX_BLOCKS) * _entry(rstd, block, MAX_BLOCKS)
            acc += coefficient[:, None] * x[None, :]
        tl.store(out_base + lanes[:, None] * hidden + cols[None, :], acc, mask=in_lane[:, None] & in_col[None, :])


@triton.jit(do_not_specialize=["n_tokens", "n_blocks", "n_queries", "stride_token", "stride_block"])
def _residual_bwd_kernel(
    states_ptr,
    partial_ptr,
    query_ptr,
    grad_ptr,
    d_states_ptr,
    d_partial_ptr,
    n_tokens,
    n_blocks,
    n_queries,
    hidden,
    stride_token,
    stride_block,
    eps,
    scale,
    MAX_BLOCKS: tl.constexpr,
    MAX_QUERIES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # With y_i = r_i x_i, s_ij = c y_i.q_j, w = softmax_i(s) and out_j = sum_i w_ij y_i: dw_ij = y_i.g_j,
    # ds_ij = w_ij (dw_ij - sum_k w_kj dw_kj), dy_i = sum_j w_ij g_j + c ds_ij q_j, and the norm's
    # dx_i = r_i (dy_i - y_i (y_i.dy_i) / H), whose y_i.dy_i = sum_j w_ij dw_ij + ds_ij s_ij needs no pass of its own.
    token = tl.program_id(0).to(tl.int64)
    lanes = tl.arange(0, MAX_QUERIES)
    in_lane = lanes < n_queries
    grad_base = grad_ptr + token * n_queries * hidden
    squares, query_dots = _block_dots(
        states_ptr,
        partial_ptr,
        query_ptr,
        token,
        n_blocks,
        n_queries,
        hidden,
        stride_token,
        stride_block,
        hidden,
        MAX_BLOCKS,
        MAX_QUERIES,
        BLOCK,
    )
    _, grad_dots = _block_dots(
        states_ptr,
        partial_ptr,
        grad_base,
        token,
        n_blocks,
        n_queries,
        hidden,
        stride_token,
        stride_block,
        hidden,
        MAX_BLOCKS,
        MAX_QUERIES,
        BLOCK,
    )
    rstd, scores, weights = _block_weights(
        squares, query_dots, n_blocks, n_queries, hidden, eps, scale, MAX_BLOCKS, MAX_QUERIES
    )
    d_weights = grad_dots * rstd[:, None]
    d_scores = weights * (d_weights - tl.sum(weights * d_weights, axis=0)[None, :])
    projected = tl.sum(weights * d_weights + d_scores * scores, axis=1)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        tile = in_lane[:, None] & in_col[None, :]
        grads = tl.load(grad_base + lanes[:, None] * hidden + cols[None, :], mask=tile, other=0.0)
        queries = tl.load(query_ptr + lanes[:, None] * hidden + cols[None, :], mask=tile, other=0.0).to(tl.float32)
        for block in range(0, n_blocks + 1):
            x = _load_state(
                states_ptr, partial_ptr, token, block, n_blocks, cols, in_col, stride_token, stride_block, hidden
            )
            r = _entry(rstd, block, MAX_BLOCKS)
            dy = tl.sum(
                _column(weights, block, MAX_BLOCKS)[:, None] * grads
                + (scale * _column(d_scores, block, MAX_BLOCKS))[:, None] * queries,
                axis=0,
            )
            dx = r * (dy - (x * r) * (_entry(projected, block, MAX_BLOCKS) / hidden))
            if block < n_blocks:
                d_ptr = d_states_ptr + token * n_blocks * hidden + block * hidden + cols
                tl.store(d_ptr, dx.to(d_states_ptr.dtype.element_ty), mask=in_col)
            else:
                tl.store(d_partial_ptr + token * hidden + cols, dx.to(d_partial_ptr.dtype.element_ty), mask=in_col)


def _token_rows(states: torch.Tensor, n_tokens: int) -> torch.Tensor:
    """``[..., n, H]`` states as ``[n_tokens, n, H]``, a view where the positions step uniformly (a slice of the block
    axis does) and the hidden axis is contiguous."""
    rows = states.reshape(n_tokens, *states.shape[-2:])
    return rows if rows.stride(-1) == 1 else rows.contiguous()


class _AttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float) -> torch.Tensor:
        n_blocks, hidden = states.shape[-2], states.shape[-1]
        lead = partial.shape[:-1]
        partial2d = partial.reshape(-1, hidden).contiguous()
        states = _token_rows(states, partial2d.shape[0])
        stride_token, stride_block = states.stride(0), states.stride(1)
        queries = queries.contiguous()
        n_tokens, n_queries = partial2d.shape[0], queries.shape[0]
        out = torch.empty((n_tokens, n_queries, hidden), device=partial.device, dtype=torch.float32)
        if n_tokens:
            _residual_fwd_kernel[(n_tokens,)](
                states,
                partial2d,
                queries,
                out,
                n_tokens,
                n_blocks,
                n_queries,
                hidden,
                stride_token,
                stride_block,
                eps,
                hidden**-0.5,
                MAX_BLOCKS=MAX_BLOCKS,
                MAX_QUERIES=MAX_QUERIES,
                BLOCK=_BLOCK,
            )
        ctx.save_for_backward(states, partial2d, queries)
        ctx.layout = (n_blocks, hidden, stride_token, stride_block, eps, lead)
        return out.view(*lead, n_queries, hidden)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        states, partial2d, queries = ctx.saved_tensors
        n_blocks, hidden, stride_token, stride_block, eps, lead = ctx.layout
        n_tokens, n_queries = partial2d.shape[0], queries.shape[0]
        grad = grad_out.reshape(n_tokens, n_queries, hidden).float().contiguous()
        d_states = torch.empty((n_tokens, n_blocks, hidden), device=states.device, dtype=states.dtype)
        d_partial = torch.empty_like(partial2d)
        if n_tokens:
            _residual_bwd_kernel[(n_tokens,)](
                states,
                partial2d,
                queries,
                grad,
                d_states,
                d_partial,
                n_tokens,
                n_blocks,
                n_queries,
                hidden,
                stride_token,
                stride_block,
                eps,
                hidden**-0.5,
                MAX_BLOCKS=MAX_BLOCKS,
                MAX_QUERIES=MAX_QUERIES,
                BLOCK=_BLOCK,
            )
        return d_states.view(*lead, n_blocks, hidden), d_partial.view(*lead, hidden), None, None


def attention_residual(states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float) -> torch.Tensor:
    """``[..., Q, H]`` fp32: per position, ``Q`` queries ``[Q, H]`` attend over the ``n`` block states ``[..., n, H]``
    and the partial state ``[..., H]``, each RMS-normalized with ``eps``, at scale ``H ** -0.5``. CUDA only, at most
    :data:`MAX_BLOCKS` - 1 blocks and :data:`MAX_QUERIES` queries; the queries take no gradient."""
    return _AttentionResidual.apply(states, partial, queries, eps)


def warm_attention_residual_kernels(
    device: torch.device, states_dtype: torch.dtype, partial_dtype: torch.dtype, hidden: int, eps: float
) -> None:
    """Compile both directions for one pair of state dtypes at ``hidden`` columns. Rank-local."""
    states = torch.zeros(1, 1, hidden, device=device, dtype=states_dtype, requires_grad=True)
    partial = torch.zeros(1, hidden, device=device, dtype=partial_dtype, requires_grad=True)
    out = attention_residual(states, partial, torch.zeros(1, hidden, device=device), eps)
    torch.autograd.grad(out, (states, partial), torch.ones_like(out))
