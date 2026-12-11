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
- Fast tokenization (`halo/data/pipeline/`, `halo/data/preprocessed/`, `halo/data/sources/`, `halo/model_loading/tokenizer_backend.py`) combines fork-tree weighted sharding, batched raw-text tokenization, ids filled into Arrow columns through one masked copy, and a pipelined Parquet-to-Arrow sample load.

## Result

Measured with `compare.py run qwen3-4b-sft-lora-1gpu --repeats 3` over all 12 row points (100 steps per launch, seed 42, one discarded warm-up per side) on 1x NVIDIA H200 (141 GiB) on Modal, head `283c1a9c96ca03bc7bff7fee26b5b14b66591f14` against base `70cd62be9e925056afac9b8fa005bb72573079f8`. The six sequence lengths ran as concurrent jobs; their results were concatenated and re-judged with the kit's `judge_row` (`competition/results/qwen3-4b-sft-lora-1gpu/`). Later commits change only `competition/`.

Geometric-mean gain over the 12 points: 1.2567 (+25.67%), all 12 outside noise, no slowdown, every check passing on every repeat.

| Point | Base (tokens/s/GPU) | Head (tokens/s/GPU) |
|---|---:|---:|
| seq 1k, batch 1 | 2441.6 | 3755.1 |
| seq 1k, largest batch that fits (32) | 15737.2 | 19121.1 |
| seq 2k, batch 1 | 5144.7 | 8342.5 |
| seq 2k, largest batch that fits (32) | 15488.4 | 16902.1 |
| seq 4k, batch 1 | 10243.3 | 15857.2 |
| seq 4k, largest batch that fits (16) | 14849.2 | 16129.5 |
| seq 8k, batch 1 | 11855.0 | 16581.4 |
| seq 8k, largest batch that fits (8) | 12898.3 | 13978.5 |
| seq 16k, batch 1 | 10480.9 | 14377.0 |
| seq 16k, largest batch that fits (4) | 10832.9 | 11662.6 |
| seq 32k, batch 1 | 7710.8 | 9031.9 |
| seq 32k, largest batch that fits (2) | 7796.3 | 8303.1 |

Extra measured row `qwen3-4b-tokenization-cpu16` (`compare.py run --repeats 3` on 16 CPUs on Modal, same head and base, every check passing): 2920561.7 to 6996702.2 text-tokens/s, gain 2.3956.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 4096x1
```

Run on 1x H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on the base commit and on this checkout (~3 minutes per launch).

## What it builds on

Halo's `competition` branch (`70cd62be9e925056afac9b8fa005bb72573079f8`), [Liger Kernel](https://github.com/linkedin/Liger-Kernel), and [gigatoken](https://github.com/marcelroed/gigatoken).

## Limits

Auto FLCE and automatic continuous checkpointing are scoped to single-GPU (`world_size == 1`) text-only SFT runs with `gradient_checkpointing` enabled, skipping multimodal batches and TP/PP/CP modes. Auto FLCE also skips families rejected by `supports_auto_fused_loss`; the fused loss follows gradient checkpointing and has no switch of its own. The checkpointing plan also skips non-uniform row lengths and turns off with an explicit `every_n_layers`, `gradient_checkpointing_plan: off` or `HALO_AUTO_GRADIENT_CHECKPOINTING_PLAN=0`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
