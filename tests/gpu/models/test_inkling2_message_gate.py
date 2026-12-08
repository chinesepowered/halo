#!/usr/bin/env python
"""Inkling-2-Mini's message gate at its width (2304), 8,192 tokens of a message read off a ``[..., 4, H]`` stack: the
Triton mix is the gate's torch form bit for bit, output and the gradients toward the hidden state, the stack and the
three projections' weights, with the projections in fp32 (upstream's pin) and in bf16 (the run dtype)."""

import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from halo.models.families.inkling2 import _eager_message_gate, _message_gate_forward
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
TOKENS = 8192


def _scored(forward, module, hidden, stack, probe):
    hidden.grad = stack.grad = None
    for parameter in module.parameters():
        parameter.grad = None
    out = forward(module, hidden, stack[:, :, 1])
    (out * probe).sum().backward()
    gate_grads = [
        module.forget_gate_proj.weight.grad,
        module.message_gate_proj.weight.grad,
        module.down_proj.weight.grad,
    ]
    return out.detach(), hidden.grad.clone(), stack.grad.clone(), *(grad.float() for grad in gate_grads)


def check_matches_the_torch_form(dtype: torch.dtype) -> None:
    config = Inkling2LoopTextConfig()
    module = Inkling2LoopMessageGate(config).to(DEV, dtype)
    generator = torch.Generator(device=DEV).manual_seed(5)
    for parameter in module.parameters():
        torch.nn.init.normal_(parameter, std=0.05, generator=generator)
    hidden_size = config.hidden_size
    hidden = (torch.randn(1, TOKENS, hidden_size, device=DEV, generator=generator) * 3).requires_grad_()
    stack = (torch.randn(1, TOKENS, 4, hidden_size, device=DEV, generator=generator) * 2).requires_grad_()
    probe = torch.randn(1, TOKENS, hidden_size, device=DEV, generator=generator)
    expected = _scored(_eager_message_gate, module, hidden, stack, probe)
    actual = _scored(_message_gate_forward, module, hidden, stack, probe)
    names = ("output", "d_hidden", "d_stack", "d_forget_weight", "d_gain_weight", "d_down_weight")
    for name, got, want in zip(names, actual, expected, strict=True):
        assert want.abs().max().item() > 0, f"{name}: the probe reached no gradient"
        differing = (got != want).sum().item()
        assert differing == 0, f"{dtype} {name}: {differing} of {want.numel()} values differ from the torch form"


@gpu_test_main(exact_world_size=1, prefix="inkling2_message_gate", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "fp32_projections", lambda: check_matches_the_torch_form(torch.float32))
    record_check(checks, "bf16_projections", lambda: check_matches_the_torch_form(torch.bfloat16))
    return {"checks": checks}


if __name__ == "__main__":
    run()
