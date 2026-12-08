#!/usr/bin/env python
"""Inkling 2's block attention residual at Inkling-2-Small's width (4608), over the eight finished blocks of the final
residual, 8,192 tokens, one and three queries: the toolkit's forward matches upstream's residual, which transformers
5.24 runs as the eager attention, and peaks no higher in its forward and backward, both as the residual kernel (frozen
queries) and as the matmul form (trained queries). Inkling-2-Mini's message read, four queries over a slice of the
previous pass's blocks at its width (2304), matches upstream's on the kernel too."""

import time
from types import SimpleNamespace

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageAttentionResidual

from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    _message_attention_residual_forward,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
HIDDEN, BLOCKS, TOKENS = 4608, 8, 8192


def _scored(forward, module, block_states, partial, probe):
    """``(outputs, input gradients, seconds, peak GiB above the inputs)`` of one forward and backward."""
    block_states.grad = partial.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    outputs = torch.stack(forward(module, block_states, partial))
    (outputs * probe).sum().backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    return outputs.detach(), (block_states.grad.float(), partial.grad.clone()), seconds, peak


def check_matches_upstream_in_no_more_memory(num_queries: int, frozen_queries: bool) -> None:
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(num_queries)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    # LoRA leaves the queries frozen, which the residual kernel serves; a full fine-tune trains them on the matmuls.
    module.query.requires_grad_(not frozen_queries)
    # The decoder hands the finished blocks in the run dtype and the partial block in fp32.
    block_states = torch.randn(
        1, TOKENS, BLOCKS, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(num_queries, 1, TOKENS, HIDDEN, device=DEV, generator=generator)
    runs = {}
    for name, forward in (
        ("upstream", UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD),
        ("toolkit", _block_attention_residual_forward),
    ):
        _scored(forward, module, block_states, partial, probe)
        runs[name] = _scored(forward, module, block_states, partial, probe)
    upstream, toolkit = runs["upstream"], runs["toolkit"]
    log(
        f"  {num_queries} queries (frozen={frozen_queries}), {TOKENS:,} tokens fwd+bwd: upstream "
        f"{upstream[2] * 1e3:.1f} ms / {upstream[3] * 1024:.3f} MiB peak, toolkit {toolkit[2] * 1e3:.1f} ms / "
        f"{toolkit[3] * 1024:.3f} MiB peak"
    )
    torch.testing.assert_close(toolkit[0], upstream[0], rtol=1e-4, atol=1e-4)
    # The block states' gradient is bf16: the two fp32 sums round to neighbouring values.
    torch.testing.assert_close(toolkit[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(toolkit[1][1], upstream[1][1], rtol=1e-4, atol=1e-4)
    assert toolkit[3] <= upstream[3], f"the toolkit residual peaks at {toolkit[3]:.2f} GiB, upstream {upstream[3]:.2f}"


def check_message_read_matches_upstream() -> None:
    """Each looped layer's four queries over the previous pass's blocks, a slice of the pass's stack, and its partial
    state, both in the run dtype; on the kernel, as LoRA leaves the queries frozen."""
    config = Inkling2LoopTextConfig()
    config._attn_implementation = "eager"
    module = Inkling2LoopMessageAttentionResidual(config).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(7)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    module.query.requires_grad_(False)
    hidden = config.hidden_size
    stack = torch.randn(1, TOKENS, 4, hidden, device=DEV, dtype=torch.bfloat16, generator=generator).requires_grad_()
    partial = torch.randn(1, TOKENS, hidden, device=DEV, dtype=torch.bfloat16, generator=generator).requires_grad_()
    probe = torch.randn(1, TOKENS, 4, hidden, device=DEV, generator=generator)
    results = []
    for forward in (UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD, _message_attention_residual_forward):
        stack.grad = partial.grad = None
        out = forward(module, stack[:, :, 2:], partial, 3)
        (out * probe).sum().backward()
        results.append((out.detach(), stack.grad.float(), partial.grad.float()))
    (want, *want_grads), (got, *got_grads) = results
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    for got_grad, want_grad in zip(got_grads, want_grads, strict=True):
        torch.testing.assert_close(got_grad, want_grad, rtol=1e-2, atol=2e-2)


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for frozen in (True, False):
        record_check(
            checks, f"one_query[frozen={frozen}]", lambda: check_matches_upstream_in_no_more_memory(1, frozen)
        )
        record_check(
            checks, f"three_queries[frozen={frozen}]", lambda: check_matches_upstream_in_no_more_memory(3, frozen)
        )
    record_check(checks, "message_read", check_message_read_matches_upstream)
    return {"checks": checks}


if __name__ == "__main__":
    run()
