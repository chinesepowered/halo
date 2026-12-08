# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3.5-4B
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: baseten, nebius, firecrawl
- Team lead: @chinesepowered
- Branch of the public fork that holds the final code: ft-hf

## What changed and why

We trained one LoRA adapter on Qwen/Qwen3.5-4B with Halo's SFT trainer. With thinking off, the tuned model answers only from 1 to 5 web documents published in November and December 2026, ends every sentence with the id of the passage that supports it, and replies exactly "The documents do not answer this question." when they do not hold the answer. The pipeline, the recipe `sft-qwen3.5-4b-grounded-lora.yaml`, the eval and the general check are under `competition/grounded/`. The adapter trains on 4,205 rows: 3,016 reference replies by GLM-5.3 and 1,189 replay rows, the base model's own thinking-off replies to general prompts. A first run on the reference replies alone made the model brief everywhere and cut math, MMLU and IFEval by more than two paired standard errors. The replay rows, with nothing else changed, removed every clear drop.

## Result

The tuned model scores 97.4 of 100 on the 581-item grounded eval, against 47.3 for the base model. Both are means over seeds 0, 1 and 2 on one H200, thinking off. The adapter trained once, at seed 42. On the same eval the untuned Qwen3.5-9B scores 71.9 and the untuned Qwen3.8-27B 88.1. On 199 fresh items from pages of Dec 3-4 it scores 96.6 against 47.0, a lead of 49.6 (95% interval 45.7 to 53.1). Every number is rounded against the tuned model.

| Point | Base | Tuned |
|---|---:|---:|
| Content score | 50.2 | 97.5 |
| Exact abstention, % | 5.9 | 97.9 |
| Answerable items correct, % | 94.4 | 97.2 |
| Citation precision, % | 93.4 | 98.2 |
| Citation recall, % | 90.1 | 92.3 |
| Format compliance, % | 77.7 | 99.7 |
| Output tokens per reply | 49.8 | 36.7 |
| Latency per reply in seconds, slower with the adapter | 0.17 | 0.20 |
| General check, math (GSM8K) | 94.0 | 93.5 |
| General check, knowledge (MMLU) | 79.0 | 78.8 |
| General check, instruction following (IFEval) | 86.4 | 84.1 |
| General check, tool use (BFCL simple) | 92.3 | 94.4 |
| General check, output tokens per reply | 359.0 | 341.3 |
| Base with thinking on at low effort, grounded score | 64.4 | 97.4 |
| Ablation without replay, grounded score | 47.3 | 96.8 |
| Ablation without replay, math | 94.5 | 88.4 |
| Ablation without replay, knowledge | 79.9 | 75.5 |
| Ablation without replay, instruction following | 87.5 | 77.2 |
| Ablation without replay, tool use | 92.8 | 96.6 |
| Ablation without replay, general output tokens | 358.2 | 172.5 |

Each general check ran base and tuned in one job on 530 items. A clear drop is a task delta below -2 paired standard errors over items; only the first three ablation tasks have one.

## How to reproduce

```bash
export PYTHONPATH=$PWD && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/grounded/sft-qwen3.5-4b-grounded-lora.yaml --output_dir=/tmp/grounded-train/sft
```

Fine-tuning runs on 1 H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (27 minutes). Eval (`finetune.eval_command`): `bash competition/grounded/run_eval.sh --model Qwen/Qwen3.5-4B --latency-probe 20 --adapter chinesepowered-halo/qwen3.5-4b-cite-or-abstain`.
Run it inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` from the branch's root, on one GPU, with no token; on a host with Docker, `run_eval.sh` starts that image. Without `--adapter` it scores the base model. Each side took 4 minutes or less on one H200. Train with `finetune.command` in `halo:hopper-1.3.0` from the branch's root. It writes only under `/tmp/grounded-train`, and its `export PYTHONPATH=$PWD` runs this branch's Halo rather than the image's copy in `/workspace`. The adapter lands in `/tmp/grounded-train/sft/checkpoint-129`, which `--adapter /tmp/grounded-train/sft/checkpoint-129` scores.

## What it builds on

Published datasets, the same entries as `builds_on`: the replay rows' prompts come from the [Tulu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) and GSM8K's train split, and the general check draws on [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MMLU](https://huggingface.co/datasets/cais/mmlu), [IFEval](https://huggingface.co/datasets/google/IFEval) and [BFCL](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard).

## Limits

The spread covers three sampling seeds of one adapter; the 9B and 27B are untuned. The replay rows and our general check share one neutral system prompt, so other prompts are untested; instruction following sits 2.3 points below the base. In vLLM's LoRA slot a reply takes longer than the base's. Every eval item passed a gpt-4.1-mini verifier, which tilts the set toward questions a strong model gets right.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
