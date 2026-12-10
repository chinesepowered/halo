#!/usr/bin/env python
"""Fused chunked head-loss forward matches stock ``ForCausalLMLoss`` in loss and gradients on bf16 CUDA tensors."""

from types import SimpleNamespace

import torch
import torch.nn as nn
from transformers.loss.loss_utils import ForCausalLMLoss

from halo.model_loading.liger.cross_entropy import install_fused_head_loss_forward
from tests.common.harness import gpu_test_main
from tests.common.numerics import fro_rel_err

LOSS_REL_TOL = 2e-3
GRAD_REL_FRO = 5e-3


class _TinyCausalLM(nn.Module):
    def __init__(self, hidden: int, vocab: int):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab)
        self.model = nn.Identity()
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids=None, labels=None, hidden_states=None, **_kwargs):
        hidden = self.model(hidden_states)
        logits = self.lm_head(hidden)
        loss = ForCausalLMLoss(logits=logits, labels=labels, vocab_size=self.config.vocab_size)
        return SimpleNamespace(loss=loss, logits=logits)


def _check_equivalence(seq_len: int, hidden: int, vocab: int) -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    ref = _TinyCausalLM(hidden, vocab).to(device=device, dtype=torch.bfloat16)
    fused = _TinyCausalLM(hidden, vocab).to(device=device, dtype=torch.bfloat16)
    fused.load_state_dict(ref.state_dict())
    assert install_fused_head_loss_forward(fused) is True

    h_ref = torch.randn(1, seq_len, hidden, device=device, dtype=torch.bfloat16, requires_grad=True)
    h_fused = h_ref.detach().clone().requires_grad_(True)
    labels = torch.randint(0, vocab, (1, seq_len), device=device)
    labels[:, :4] = -100

    out_ref = ref(hidden_states=h_ref, labels=labels)
    out_ref.loss.backward()

    out_fused = fused(hidden_states=h_fused, labels=labels)
    out_fused.loss.backward()

    loss_rel = abs(out_fused.loss.item() - out_ref.loss.item()) / max(abs(out_ref.loss.item()), 1e-6)
    assert loss_rel < LOSS_REL_TOL, f"seq={seq_len}: loss_rel={loss_rel:.6f}"
    assert fro_rel_err(h_fused.grad, h_ref.grad) < GRAD_REL_FRO, f"seq={seq_len}: hidden grad mismatch"
    assert fro_rel_err(fused.lm_head.weight.grad, ref.lm_head.weight.grad) < GRAD_REL_FRO, (
        f"seq={seq_len}: lm_head weight grad mismatch"
    )


def run(_args=None) -> dict:
    # Short sequence (< 2048 tokens) exercises the fallback path; long sequence (>= 2048) exercises chunked CE.
    _check_equivalence(seq_len=256, hidden=256, vocab=4096)
    _check_equivalence(seq_len=2560, hidden=256, vocab=4096)
    return {"checks": {"short_fallback": True, "long_chunked": True}, "metrics": {}}


main = gpu_test_main(exact_world_size=1, prefix="fused_head_loss", partial_state=False)(run)

if __name__ == "__main__":
    main()
