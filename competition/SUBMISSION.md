# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, baseten, nebius, firecrawl, openrouter, white-circle
- Team lead: @chinesepowered
- Branch of the public fork that holds the final code: ft-meta

## What changed and why

Muse Glimmer 30B answers a question from one to five web pages published after its release. It must end every
sentence with the ids of the passages that support it, or reply with one fixed sentence when the pages do not hold
the answer. At its pinned low reasoning setting the base model leaves sentences uncited; at high reasoning it scores
well but writes 2.5 times the tokens. We LoRA-tuned it with Halo in two stages. SFT trains on its own replies:
sampled, scored by the eval's deterministic rules, the median-length qualifying reply kept and checked by White
Circle. Offline GRPO then trains on its own samples, rewarded by those rules plus White Circle's policy checks. The
two adapters fold into one exact adapter on the base. The code is in `competition/grounded/`.

## Result

On the 581-item eval at low reasoning, 3 sampling seeds each, the grounded score rises from 89.4 for the base model to 98.7, +9.3 by a paired bundle bootstrap (95% interval 7.9 to 10.9). The tuned model writes 163.9 output tokens per reply against the base's 166.8. The base at high reasoning scores 97.2 with 425.8, and the tuned model does as well at 61% fewer tokens: 1.6 points above it on our eval (0.9 to 2.4) and level on the fresh items. The content score, which drops the well-formed check but needs a gold citation and the exact abstention sentence, goes from 98.7 to 99.2. Citation precision goes from 95.3 to 96.6 and recall from 94.0 to 94.4. General skills hold: math, knowledge, instruction following and tool use each score a little above the base. On 199 fresh items written after training from pages of Dec 3-4, the tuned model leads the base at low by 11.2 points (95% interval 8.1 to 14.5) but is only level with the base at high (+1.0, interval -0.6 to 2.9). An independent judge, DeepSeek-V4-Pro on Nebius, rates 1.4% of the tuned model's cited sentences unsupported by their passages, against 2.4% for the base at low and 1.4% at high.

## How to reproduce

```bash
export PYTHONPATH=$PWD && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/grounded/sft-glimmer-grounded-lora.yaml --output_dir=/tmp/grounded-train/sft-v2 && python scripts/after_training/merge_peft_adapters.py --adapter_dir /tmp/grounded-train/sft-v2/checkpoint-81 --output_dir /tmp/grounded-train/merged --streaming && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py competition/grounded/offline-grpo-glimmer-grounded.yaml --output_dir=/tmp/grounded-train/grpo-v2 --model_name_or_path=/tmp/grounded-train/merged && python competition/grounded/concat_lora.py --first /tmp/grounded-train/sft-v2/checkpoint-81 --second /tmp/grounded-train/grpo-v2/checkpoint-39 --out /tmp/grounded-train/v2-grpo
```

Train from the branch's root on 1 H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (110 minutes). `export PYTHONPATH=$PWD` runs this branch's Halo, not the image's copy, and the adapter lands in `/tmp/grounded-train/v2-grpo`. The eval (`finetune.eval_command`) runs on one H200 in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` with no key, 504 s for the adapter and 305 s for the base in our jobs, model load included: `bash competition/grounded/run_eval.sh --latency-probe 20 --adapter chinesepowered-halo/glimmer-30b-cite-or-abstain`. Without `--adapter` it scores the base model.

## What it builds on

Published datasets, the same entries as `builds_on`: the general check draws on [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MMLU](https://huggingface.co/datasets/cais/mmlu), [IFEval](https://huggingface.co/datasets/google/IFEval) and [BFCL](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard).

## Limits

One task and one eval set, in English, mostly from U.S. and U.K. sources; every item is machine-written and
machine-verified. Each stage trained once, at one seed, so no interval covers training variance. Every choice
between runs was made on the 581 eval items; the fresh items came after the final run. Served from vLLM's
LoRA slot, the tuned model answers in 2.82 s per reply against 2.09 s for the base at low reasoning, though it writes
as many tokens; we did not measure merged weights.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
