# Submission

## Track

- Track: `opt-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu`
- Best-use tracks: `modal`
- Team lead: `@chinesepowered`
- Branch of the public fork that holds the final code: `opt-inkling-sft-exact`

## What changed and why

This submission speeds up single-GPU LoRA SFT on `thinkingmachines/Inkling-2-Mini` by replacing three Python/PyTorch hot paths in Halo's Inkling 2 implementation (`halo/models/families/inkling2.py`) with fused Triton kernels, without changing any file under `.github/sensitive-paths`:

1. **Fused attention residuals (`halo/kernels/attention_residual.py`):** runs Inkling 2's block attention residual read, softmax, and weighted mix as one Triton kernel forward and one backward, avoiding intermediate tensor materializations. It computes the same softmax and norms in another order, so it is not bit-exact: the step-1 loss stays within 0.28% of the base's, where the kit allows 1%.
2. **Bit-exact message-gate mix (`halo/kernels/message_gate.py`):** runs Inkling-2-Mini's message-gate mix as a Triton kernel, matching the PyTorch reference bit for bit.
3. **Bit-exact weightless RMS norms (`halo/kernels/weightless_rms_norm.py`):** runs Inkling 2's weightless RMS norms as a Triton kernel, matching the PyTorch reference bit for bit.

All three GPU kernel tests (`tests/gpu/kernels/test_weightless_rms_norm.py`, `tests/gpu/models/test_inkling2_block_residual.py`, `tests/gpu/models/test_inkling2_message_gate.py`) pass on H200, and the CPU test/conventions diff against base `70cd62be` adds zero failures or errors (`209` Inkling CPU tests pass; `ruff` and `./scripts/docs/check_links.sh` exit 0).

## Result

Measured with the official reference kit (`inkling2-mini-sft-lora-1gpu`, `1x NVIDIA H200`, 3 interleaved repeats per side, seed 42, 25 steps, 1 discarded warm-up per side, head `1c59c770` vs base `70cd62be`), run as six concurrent per-length H200 shards merged and re-judged with the kit's `judge_row`. The per-point rates, the speedups and the gain below are rounded against this change (base up, head and gain down from `result.json`). The geometric-mean rates and the peak memory are as the kit prints them:

- **Headline geometric mean (9 of 10 points fitting on both sides):** `2430.7` -> `2918.7` tokens/s/GPU (**`1.2007x` / `+20.07%`** conservative; `9/9` outside noise, `0` slowdowns, all 7 correctness checks passing on every repeat).
- `seq 1k, batch 1`: `1146.7` -> `1198.3` tokens/s/GPU (`1.045x`, peak mem `53.6` -> `52.7` GiB)
- `seq 1k, batch 16`: `2702.0` -> `3341.8` tokens/s/GPU (`1.236x`, peak mem `119.2` -> `104.5` GiB)
- `seq 2k, batch 1`: `2088.8` -> `2243.2` tokens/s/GPU (`1.073x`, peak mem `58.0` -> `56.2` GiB)
- `seq 2k, batch 8`: `2880.1` -> `3612.5` tokens/s/GPU (`1.254x`, peak mem `119.2` -> `104.5` GiB)
- `seq 4k, batch 1`: `2681.3` -> `3326.0` tokens/s/GPU (`1.240x`, peak mem `66.7` -> `63.1` GiB)
- `seq 4k, batch 5`: `2908.2` -> `3653.8` tokens/s/GPU (`1.256x`, peak mem `136.6` -> `118.3` GiB)
- `seq 8k, batch 1`: `2750.2` -> `3439.5` tokens/s/GPU (`1.250x`, peak mem `84.2` -> `76.9` GiB)
- `seq 8k, batch 2`: `2828.2` -> `3529.5` tokens/s/GPU (`1.247x`, peak mem `119.2` -> `104.5` GiB)
- `seq 16k, batch 1`: `2620.7` -> `3210.1` tokens/s/GPU (`1.224x`, peak mem `119.2` -> `104.5` GiB)
- `seq 32k, batch 1`: does not fit on base or head (both OOM)

Write-up: https://chinesepowered-halo-halo-tokenization.static.hf.space/opt-inkling-sft-exact.html

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs 1x `H200` GPU (~4 minutes for one point).

## What it builds on

Nothing beyond Halo and Triton shipped in the public Halo image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`).

## Limits

Scoped to Inkling 2's attention-residual, message-gate, and weightless-RMS-norm ops on CUDA via Triton (falls back to upstream PyTorch when unavailable). Both base and head OOM at `seq 32k, batch 1` on one H200. Does not modify other model families or CPU tokenization.

## Acknowledgment

- Rules read and accepted by: @chinesepowered, 2026-12-01
