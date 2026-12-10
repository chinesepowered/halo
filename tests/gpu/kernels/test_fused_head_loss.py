#!/usr/bin/env python
"""Fused chunked head-loss forward matches stock causal-LM loss and gradients on bf16 CUDA tensors."""

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.model_loading.liger.cross_entropy import install_fused_head_loss_forward
from tests.common.harness import gpu_test_main
from tests.common.numerics import fro_rel_err

LOSS_REL_TOL = 2e-3
GRAD_REL_FRO = 5e-3
# Two bf16 decoder layers amplify head-grad ulp rounding (~7.8e-3) before reaching the embedding table.
EMBED_GRAD_REL_FRO = 1.5e-2


def _tiny_qwen3(hidden: int, vocab: int) -> Qwen3ForCausalLM:
    config = Qwen3Config(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=hidden * 2,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    return Qwen3ForCausalLM(config)


def _check_equivalence(seq_len: int, hidden: int, vocab: int) -> dict[str, float]:
    torch.manual_seed(42)
    device = torch.device("cuda")
    ref = _tiny_qwen3(hidden, vocab).to(device=device, dtype=torch.bfloat16)
    fused = _tiny_qwen3(hidden, vocab).to(device=device, dtype=torch.bfloat16)
    fused.load_state_dict(ref.state_dict())
    ref.train()
    fused.train()
    assert install_fused_head_loss_forward(fused) is True

    input_ids = torch.randint(0, vocab, (1, seq_len), device=device)
    labels = input_ids.clone()
    labels[:, :4] = -100

    out_ref = ref(input_ids=input_ids, labels=labels)
    out_ref.loss.backward()

    out_fused = fused(input_ids=input_ids, labels=labels)
    out_fused.loss.backward()

    loss_rel = abs(out_fused.loss.item() - out_ref.loss.item()) / max(abs(out_ref.loss.item()), 1e-6)
    head_grad_err = fro_rel_err(fused.lm_head.weight.grad, ref.lm_head.weight.grad)
    embed_grad_err = fro_rel_err(fused.model.embed_tokens.weight.grad, ref.model.embed_tokens.weight.grad)
    assert loss_rel < LOSS_REL_TOL, f"seq={seq_len}: loss_rel={loss_rel:.6f}"
    assert head_grad_err < GRAD_REL_FRO, f"seq={seq_len}: lm_head grad err={head_grad_err:.6f}"
    assert embed_grad_err < EMBED_GRAD_REL_FRO, f"seq={seq_len}: embed grad err={embed_grad_err:.6f}"
    return {"loss_rel": loss_rel, "head_grad_err": head_grad_err, "embed_grad_err": embed_grad_err}


def run(_args=None) -> dict:
    # Short sequence (< 2048 tokens) exercises the fallback path; long sequence (>= 2048) exercises chunked CE.
    short_m = _check_equivalence(seq_len=256, hidden=256, vocab=4096)
    long_m = _check_equivalence(seq_len=2560, hidden=256, vocab=4096)
    return {
        "checks": {"short_fallback": True, "long_chunked": True},
        "metrics": {f"short_{k}": v for k, v in short_m.items()} | {f"long_{k}": v for k, v in long_m.items()},
    }


main = gpu_test_main(exact_world_size=1, prefix="fused_head_loss", partial_state=False)(run)

if __name__ == "__main__":
    main()
