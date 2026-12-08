# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @chinesepowered
- Branch of the public fork that holds the final code: opt-meta-combined

## What changed and why

This combined optimization speeds up both single-GPU LoRA SFT step time (main row) and CPU tokenization (extra row) on `meta-models/Muse-Glimmer-30B` without changing training semantics, batch order, token IDs, or loss.

- Fused head cross-entropy (`halo/model_loading/liger/cross_entropy.py`, `scripts/training/sft.py`) routes text-only single-GPU SFT forwards with gradient checkpointing on composite and softcapped models through Halo's `fused_head_ce_sum` (Liger fused linear cross-entropy with `logit_scale` folded onto hidden states and `final_logit_softcapping` inside the Triton kernel, skipping frozen `lm_head` weight gradients), avoiding `[B, S, 202048]` logits materialization.
- Fine-grained continuous auto layer checkpointing (`halo/models/gradient_checkpointing_plan.py`, `halo/callbacks/gradient_checkpointing_plan.py`, `halo/entrypoints/script.py`) selects exact checkpointed layer counts (`-m`) for packed or uniform-length single-GPU SFT runs, including text-only runs on VLM wrappers, converting saved VRAM directly into uncheckpointed decoder layers.
- Fused frozen-base LoRA linear autograd (`halo/model_loading/parallel/fast_lora.py`, `halo/model_loading/parallel/peft_setup.py`) fuses eligible single-adapter frozen-base LoRA forward/backward passes via `torch.addmm_` without changing outputs or gradients.
- Fast tokenization (`halo/data/pipeline/`, `halo/data/preprocessed/`, `halo/model_loading/tokenizer_backend.py`) combines fork-tree weighted sharding, batched text rendering, and zero-copy Arrow/Parquet pipelines.

## Result

Measured on `muse-glimmer-30b-sft-lora-1gpu` across all 12 required points with 3 interleaved repeats per side (25 steps per launch, seed 42) on 1x NVIDIA H200 (141 GiB) on Modal, comparing base `70cd62be9e925056afac9b8fa005bb72573079f8` against combined code commit `e7f8722d3f19a619d5c015efc101d103c1470b18`. Final code commit `460ddee1daffa500b0565181a895570b52b14f63` differs only by behavior-preserving review fixes (SFT test-stub `world_size` guards, auto-FLCE verified model-type allowlist, removing unused debug env vars, ruff/convention fixes), confirmed on `460ddee1` at `seq 1k, batch 1` (1625.0 to 2449.7, 1.508x) and `seq 4k, batch 1` (2395.8 to 2955.7, 1.234x) with 3 repeats and 7/7 checks passing.

Geometric mean gain over all 9 both-fitting points: 1.1476 (+14.76%, 9 of 9 points outside noise, zero slowdowns); additionally unlocks `seq 32k, batch 1` (2477.4 tokens/s/GPU at 110.3 GiB) where base OOMs. Headline `seq 4k, batch 1`: 2382.5 to 2921.7 tokens/s/GPU. Extra measured row `muse-glimmer-30b-tokenization-cpu16` (16 CPU, 3 repeats, 4/4 checks OK): 4546037.6 to 8720102.4 text-tokens/s (1.9182x, +91.82%).

| Point | Base (tokens/s/GPU) | Head (tokens/s/GPU) |
|---|---:|---:|
| `seq 1k, batch 1` | 1655.9 | 2573.2 |
| `seq 1k, batch 16` | 2608.3 | 2712.4 |
| `seq 2k, batch 1` | 2178.6 | 3039.7 |
| `seq 2k, batch 8` | 2554.6 | 2653.2 |
| `seq 4k, batch 1` | 2382.5 | 2921.7 |
| `seq 4k, batch 5` | 2529.5 | 2595.5 |
| `seq 8k, batch 1` | 2463.9 | 2686.2 |
| `seq 8k, batch 2` | 2505.1 | 2595.2 |
| `seq 16k, batch 1` | 2461.2 | 2553.4 |
| `seq 32k, batch 1` | 0.0 (OOM) | 2477.4 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Run on 1x H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on the base commit and on this checkout (~4 minutes per launch).

## What it builds on

Halo's `competition` branch (`70cd62be9e925056afac9b8fa005bb72573079f8`) and its bundled Liger Kernel (`LigerFusedLinearCrossEntropyFunction`).

## Limits

Fused head loss and automatic continuous checkpointing are scoped to single-GPU (`world_size == 1`) text-only SFT runs with `gradient_checkpointing` enabled, skipping multimodal batches, TP/PP/CP modes, explicit `every_n_layers` overrides, and PEFT-wrapped output embeddings. Fast LoRA falls back to stock PEFT on `DTensor`/tensor subclasses or mismatched dtypes.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
