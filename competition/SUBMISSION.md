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

- Fused head cross-entropy (`halo/model_loading/liger/cross_entropy.py`, `scripts/training/sft.py`) routes text-only single-GPU SFT forwards with gradient checkpointing on composite and softcapped models through Halo's `fused_head_ce_sum` (Liger fused linear cross-entropy with `logit_scale` folded onto hidden states and `final_logit_softcapping` inside the Triton kernel, skipping frozen `lm_head` weight gradients), avoiding `[B, S, 202048]` logits materialization on forwards of 2,048 tokens or more; shorter forwards keep the stock head.
- Fine-grained continuous auto layer checkpointing (`halo/models/gradient_checkpointing_plan.py`, `halo/callbacks/gradient_checkpointing_plan.py`, `halo/entrypoints/script.py`, `halo/env.py`) selects exact checkpointed layer counts (`-m`, bounded by the 85% device-memory budget) when `gradient_checkpointing_plan` is omitted on packed or uniform-length single-GPU SFT runs (checking every row), including text-only runs on VLM wrappers, while keeping explicit `gradient_checkpointing_plan: off` and `HALO_AUTO_GRADIENT_CHECKPOINTING_PLAN=0` off.
- Fast tokenization (`halo/data/pipeline/`, `halo/data/preprocessed/`, `halo/data/sources/`, `halo/model_loading/tokenizer_backend.py`) combines fork-tree weighted sharding, batched raw-text tokenization, ids filled into Arrow columns through one masked copy, and a pipelined Parquet-to-Arrow sample load.

## Result

Measured with `compare.py run muse-glimmer-30b-sft-lora-1gpu --repeats 3` over all 12 row points (25 steps per launch, seed 42, one discarded warm-up per side) on 1x NVIDIA H200 (141 GiB) on Modal, head `9ff443b4bf61e205d1d9c08cbbbe2522f3569c20` against base `70cd62be9e925056afac9b8fa005bb72573079f8`. The six sequence lengths ran as concurrent jobs; their results were concatenated and re-judged with the kit's `judge_row` (`competition/results/muse-glimmer-30b-sft-lora-1gpu/`). Later commits change only `competition/`.

Geometric-mean gain over the 9 points both sides fit: 1.1402 (+14.02%), all 9 outside noise, no slowdown, every check passing on every repeat. `seq 32k, batch 1` does not fit on the base; the head runs it at 2412.9 tokens/s/GPU.

| Point | Base (tokens/s/GPU) | Head (tokens/s/GPU) |
|---|---:|---:|
| seq 1k, batch 1 | 1671.5 | 2488.8 |
| seq 1k, largest batch that fits (16) | 2582.2 | 2680.5 |
| seq 2k, batch 1 | 2157.8 | 2964.2 |
| seq 2k, largest batch that fits (8) | 2590.2 | 2683.8 |
| seq 4k, batch 1 | 2340.0 | 2877.8 |
| seq 4k, largest batch that fits (5) | 2481.9 | 2546.6 |
| seq 8k, batch 1 | 2450.5 | 2673.1 |
| seq 8k, largest batch that fits (2) | 2496.3 | 2589.3 |
| seq 16k, batch 1 | 2461.2 | 2552.5 |
| seq 16k, largest batch that fits (1) | 2461.2 | 2552.5 |

Extra measured row `muse-glimmer-30b-tokenization-cpu16` (`compare.py run --repeats 3` on 16 CPUs on Modal, same head and base, every check passing): 3367837.3 to 6889532.1 text-tokens/s, gain 2.0456.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Run on 1x H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on the base commit and on this checkout (~4 minutes per launch).

## What it builds on

Halo's `competition` branch (`70cd62be9e925056afac9b8fa005bb72573079f8`), [Liger Kernel](https://github.com/linkedin/Liger-Kernel), and [gigatoken](https://github.com/marcelroed/gigatoken).

## Limits

Fused head loss and automatic continuous checkpointing are scoped to single-GPU (`world_size == 1`) text-only SFT runs with `gradient_checkpointing` enabled, skipping multimodal batches and TP/PP/CP modes. The fused head loss also skips PEFT-wrapped output embeddings and forwards under 2,048 tokens, which keep the stock head and build the full logits. It follows gradient checkpointing and has no switch of its own. The checkpointing plan also skips non-uniform row lengths and turns off with an explicit `every_n_layers`, `gradient_checkpointing_plan: off` or `HALO_AUTO_GRADIENT_CHECKPOINTING_PLAN=0`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
