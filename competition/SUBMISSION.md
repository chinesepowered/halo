# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, baseten, nebius, firecrawl
- Team lead: @chinesepowered
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

We trained one LoRA adapter on Gemma 4 26B-A4B with Halo by self-distillation SFT followed by one pass of offline GRPO, folded into one rank-96 adapter on the base. The tuned model answers only from 1 to 5 web documents published in November and December 2026, citing a passage after every sentence, or replies exactly "The documents do not answer this question." when they do not hold the answer. The base model already does this well with thinking on, the eval's default, but it reasons first. The entry keeps thinking on and answers grounded questions without its thought channel. Everything is under `competition/grounded/`, with `sft-gemma4-26b-a4b-grounded-lora.yaml` and `offline-grpo-gemma4-26b-a4b-grounded.yaml`. SFT uses 3,847 rows (2,693 of the model's own answers with reasoning cut, plus 1,154 general and tool-call replays with reasoning kept). Offline GRPO follows on 214 balanced groups of 4 replies (856 rows; guard capped at 60 against 74 trap groups, 50 answer, 17 form, 13 bridge) sampled at the eval settings. Earlier GRPO tries either did not clear zero (+0.56, interval -0.24 to +1.49) or over-trained and lost on near-miss traps (-2.30).

## Result

With thinking on, the entry writes 37.4 output tokens per reply on the 581-item grounded eval, against 476.6 for the base model, and scores 95.6 grounded against 94.9 for the SFT adapter in one job (+0.7, 95% interval +0.1 to +1.5; -0.2 tokens) and 96.1 for the base. Scores are means over seeds 0, 1 and 2 on one H200, rounded against the trained models. On 199 fresh items from pages of Dec 3-4 it scores 96.8 against 96.2 for the SFT adapter in one job (+0.7, 95% interval +0.09 to +1.5) at 36.3 tokens per reply against 36.6 (base 96.6 at 474.5 tokens).

| Point | Base / SFT | Tuned |
|---|---:|---:|
| Grounded score (vs SFT, same job) | 94.9 | 95.6 |
| Output tokens per reply (vs base) | 476.6 | 37.4 |
| Latency per reply in seconds | 2.04 | 0.30 |
| Fresh items (199): grounded score (vs SFT) | 96.2 | 96.8 |
| General check, math | 92.3 | 92.8 |
| General check, knowledge | 86.3 | 85.6 |
| General check, instruction following | 85.9 | 85.2 |
| General check, tool use | 93.9 | 94.4 |
| Base with thinking off: grounded score | 65.3 | 95.2 |
| First answer-only run, no replay: instruction following | 87.0 | 66.9 |

General skills show no clear drop (below -2 paired SE) and zero abstentions on 530 general items.

## How to reproduce

```bash
export PYTHONPATH=$PWD && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/grounded/sft-gemma4-26b-a4b-grounded-lora.yaml --tools_field=tools --output_dir=/tmp/grounded-train/sft && python scripts/after_training/merge_peft_adapters.py --adapter_dir /tmp/grounded-train/sft/checkpoint-118 --output_dir /tmp/grounded-train/merged --streaming && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py competition/grounded/offline-grpo-gemma4-26b-a4b-grounded.yaml --output_dir=/tmp/grounded-train/grpo-pass3 --model_name_or_path=/tmp/grounded-train/merged && python3 competition/grounded/concat_lora.py --first /tmp/grounded-train/sft/checkpoint-118 --second /tmp/grounded-train/grpo-pass3 --out /tmp/grounded-train/fold-pass3
```

Fine-tuning runs on 1 H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (41 minutes). Eval (`finetune.eval_command`): `bash competition/grounded/run_eval.sh --model google/gemma-4-26B-A4B-it --latency-probe 20 --adapter chinesepowered-halo/gemma4-26b-a4b-cite-or-abstain`.
Run inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` from the branch's root, on one GPU, with no token. Without `--adapter` it scores the base model. Train with `finetune.command` in `halo:hopper-1.3.0` from the branch's root. It writes only under `/tmp/grounded-train`, and its `export PYTHONPATH=$PWD` runs this branch's Halo rather than the image's copy in `/workspace`. The adapter lands in `/tmp/grounded-train/fold-pass3`, which `--adapter /tmp/grounded-train/fold-pass3` scores.

## What it builds on

Published datasets, the same entries as `builds_on`: the replay rows' prompts come from the [Tulu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture), GSM8K's train split and [Hermes function calling v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1), and the general check draws on [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MMLU](https://huggingface.co/datasets/cais/mmlu), [IFEval](https://huggingface.co/datasets/google/IFEval) and [BFCL](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard).

## Limits

Near-miss traps remain the hardest slice without reasoning, though GRPO pass 3 lifts every kind over SFT. Spreads cover three sampling seeds of one adapter, trained once at seed 42. Every eval item passed a gpt-4.1-mini verifier.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
