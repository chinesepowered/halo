# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, baseten, nebius, firecrawl
- Team lead: @chinesepowered
- Branch of the public fork that holds the final code: ft-mistral

## What changed and why

We trained one LoRA adapter on Ministral 3 8B with Halo, only on replies the model wrote itself: self-distillation with Halo's SFT trainer (`sft-ministral3-8b-grounded-lora.yaml`, rank 64 on 2,279 self-distilled and 977 replay rows), followed by one pass of Halo's offline GRPO (`offline-grpo-ministral3-8b-grounded.yaml`, rank 32 on 104 groups of 4 replies sampled at eval temperature 0.15 with guard groups capped at the 14 trap groups, 13 steps, folded to rank 96). The tuned model answers only from 1 to 5 web documents of November-December 2026, citing a passage after every sentence, or replies exactly "The documents do not answer this question." Two earlier teacher-row SFT runs scored higher but each lost a general skill. Two earlier GRPO passes sampled at temperature 1.0 collapsed (pass 1 to 48.8, stopping abstention; pass 1b to 59.7, answering traps).

## Result

The entry scores 93.4 on the 581-item grounded eval against 78.4 for the base model (+15.0, 95% interval +11.6 to +18.3), and 93.4 against 91.1 for the SFT adapter in one job (+2.3, +1.1 to +3.6). All scores are means over seeds 0, 1 and 2 on one H200, rounded against the trained models. On 199 fresh items from pages of Dec 3-4 it scores 91.3 against 88.3 for the SFT adapter in one job (+3.0, +0.2 to +6.2) and 77.0 for the base.

| Point | Base | SFT | Entry |
|---|---:|---:|---:|
| Grounded score | 78.4 | 91.1 | 93.4 |
| Content score | 82.6 | 92.5 | 93.6 |
| Exact abstention, % | 82.8 | 92.7 | 92.5 |
| Answerable items correct, % | 82.3 | 92.3 | 94.7 |
| Wrongful abstentions, % | 12.8 | 4.9 | 2.6 |
| Citation precision, % | 84.1 | 90.7 | 91.9 |
| Format compliance, % | 90.9 | 97.9 | 99.4 |
| Bridge items correct and well formed, % | 30.5 | 52.4 | 77.1 |
| Near-miss items correct and well formed, % | 69.8 | 84.8 | 88.0 |
| Output tokens per reply | 46.5 | 43.7 | 41.3 |
| Latency per reply, s | 0.20 | 0.28 | 0.32 |
| General check: math (GSM8K) | 93.4 | 92.8 | 92.6 |
| General check: knowledge (MMLU) | 76.7 | 76.8 | 76.1 |
| General check: instruction following (IFEval) | 70.3 | 69.1 | 69.1 |
| General check: tool use (BFCL simple) | 91.7 | 91.6 | 91.6 |

Each general check ran base and tuned in one job; the entry shows no clear drop (below -2 paired SE) on any task, and tool use ties before rounding. Teacher-row ablations (run 1: 96.9, lost knowledge and tool use; run 2: 95.6, lost instruction following) and collapsed GRPO passes (48.8, 59.7) are recorded in the manifest and `competition/results/ft-mistral/README.txt`.

## How to reproduce

```bash
export PYTHONPATH=$PWD && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/grounded/sft-ministral3-8b-grounded-lora.yaml --tools_field=tools --output_dir=/tmp/grounded-train/sft && python scripts/after_training/merge_peft_adapters.py --adapter_dir /tmp/grounded-train/sft/checkpoint-100 --output_dir /tmp/grounded-train/merged --streaming && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py competition/grounded/offline-grpo-ministral3-8b-grounded.yaml --output_dir=/tmp/grounded-train/grpo-p1c --model_name_or_path=/tmp/grounded-train/merged && python3 competition/grounded/concat_lora.py --first /tmp/grounded-train/sft/checkpoint-100 --second /tmp/grounded-train/grpo-p1c --out /tmp/grounded-train/fold-p1c
```

Fine-tuning runs on 1 H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (38 minutes). Eval (`finetune.eval_command`): `bash competition/grounded/run_eval.sh --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --latency-probe 20 --adapter chinesepowered-halo/ministral-3-8b-cite-or-abstain`.
Run inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` from the branch root on one H200 with no token; without `--adapter` it scores the base. Each side took 3 minutes or less. Train with `finetune.command` in `halo:hopper-1.3.0` from the branch's root. It writes only under `/tmp/grounded-train`, and its `export PYTHONPATH=$PWD` runs this branch's Halo rather than the image's copy in `/workspace`. The adapter lands in `/tmp/grounded-train/fold-p1c`, which `--adapter /tmp/grounded-train/fold-p1c` scores.

## What it builds on

Published datasets, the same entries as `builds_on`: the replay rows' prompts come from the [Tulu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture), GSM8K's train split and [Hermes function calling v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1), and the general check draws on [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MMLU](https://huggingface.co/datasets/cais/mmlu), [IFEval](https://huggingface.co/datasets/google/IFEval) and [BFCL](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard).

## Limits

The entry still trails teacher-row run 2 (95.6) by 2.2 points, takes 0.32 s per reply in vLLM's LoRA slot against 0.20 s for the base, and was trained once at seed 42. General checks use one neutral system prompt. Every eval item passed a gpt-4.1-mini verifier.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
