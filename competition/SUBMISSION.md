# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @chinesepowered
- Branch of the public fork that holds the final code: opt-hf-combined

## What changed and why

This combined optimization speeds up both single-GPU LoRA SFT step time (main row) and CPU tokenization (extra row) on `Qwen/Qwen3-4B-Instruct-2507` without changing training semantics, batch order, token IDs, or loss.

- Auto fused linear cross-entropy (`scripts/training/sft.py`, `halo/model_loading/liger/dispatch.py`) enables Liger `fused_linear_cross_entropy` by default on single-GPU gradient-checkpointed SFT runs when `supports_auto_fused_loss` verifies the model family from Liger's applier registry and head-transform contract, eliminating `[B, S, 151936]` logits materialization.
- Fine-grained continuous auto layer checkpointing (`halo/models/gradient_checkpointing_plan.py`, `halo/callbacks/gradient_checkpointing_plan.py`, `halo/entrypoints/script.py`, `halo/env.py`) selects exact checkpointed layer counts (`-m`, bounded by the 85% device-memory budget) when `gradient_checkpointing_plan` is omitted on packed or uniform-length single-GPU SFT runs (checking every row), while keeping explicit `gradient_checkpointing_plan: off` and `HALO_AUTO_GRADIENT_CHECKPOINTING_PLAN=0` off.
- Fast tokenization (`halo/data/pipeline/`, `halo/data/preprocessed/`, `halo/model_loading/tokenizer_backend.py`) combines fork-tree weighted sharding, batched text rendering, and zero-copy Arrow/Parquet pipelines.

## Result

Measured on `qwen3-4b-sft-lora-1gpu` across all 12 required points with 3 interleaved repeats per side (100 steps per launch, seed 42) on 1x NVIDIA H200 (141 GiB) on Modal, comparing base `70cd62be9e925056afac9b8fa005bb72573079f8` against combined code commit `e7f8722d3f19a619d5c015efc101d103c1470b18`. Final code commit `460ddee1daffa500b0565181a895570b52b14f63` differs only by behavior-preserving review fixes (SFT test-stub `world_size` guards, auto-FLCE verified model-type allowlist, removing unused debug env vars, ruff/convention fixes), confirmed on `460ddee1` at `seq 1k, batch 1` (2736.3 to 4305.2, 1.573x) and `seq 4k, batch 1` (10837.7 to 16258.6, 1.500x) with 3 repeats and 7/7 checks passing.

Geometric mean gain over all 12 points: 1.2567 (+25.67%, 12 of 12 points outside noise, zero slowdowns). Headline `seq 4k, batch 1`: 10353.7 to 16075.5 tokens/s/GPU. Extra measured row `qwen3-4b-tokenization-cpu16` (16 CPU, 3 repeats, 4/4 checks OK): 3950634.9 to 9716972.0 text-tokens/s (2.4596x, +145.96%).

| Point | Base (tokens/s/GPU) | Head (tokens/s/GPU) |
|---|---:|---:|
| `seq 1k, batch 1` | 2415.2 | 3743.6 |
| `seq 1k, batch 32` | 15728.6 | 19181.8 |
| `seq 2k, batch 1` | 4892.5 | 7763.9 |
| `seq 2k, batch 32` | 15927.0 | 17379.4 |
| `seq 4k, batch 1` | 10353.7 | 16075.5 |
| `seq 4k, batch 16` | 14708.2 | 16005.2 |
| `seq 8k, batch 1` | 12010.6 | 16837.7 |
| `seq 8k, batch 8` | 13236.6 | 14325.3 |
| `seq 16k, batch 1` | 10410.7 | 14268.0 |
| `seq 16k, batch 4` | 10363.7 | 11161.6 |
| `seq 32k, batch 1` | 7665.1 | 8979.1 |
| `seq 32k, batch 2` | 7767.7 | 8311.0 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 4096x1
```

Run on 1x H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on the base commit and on this checkout (~3 minutes per launch).

## What it builds on

Halo's `competition` branch (`70cd62be9e925056afac9b8fa005bb72573079f8`), [Liger Kernel](https://github.com/linkedin/Liger-Kernel), and [gigatoken](https://github.com/marcelroed/gigatoken).

## Limits

Auto FLCE and automatic continuous checkpointing are scoped to single-GPU (`world_size == 1`) text-only SFT runs with `gradient_checkpointing` enabled, skipping multimodal batches, TP/PP/CP modes, explicit `every_n_layers` or `gradient_checkpointing_plan: off` overrides, non-uniform row lengths, and families rejected by `supports_auto_fused_loss`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
