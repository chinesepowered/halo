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

We trained one LoRA adapter on Qwen/Qwen3.5-4B with Halo's SFT trainer. With thinking off, the tuned model answers only from 1 to 5 web documents published in November and December 2026, ends every sentence with the id of the passage that supports it, and replies exactly "The documents do not answer this question." when they do not hold the answer. The recipe `sft-qwen3.5-4b-grounded-lora.yaml`, the pipeline, the eval and the general check are under `competition/grounded/`. The adapter trains on 4,205 rows: 3,016 reference replies by GLM-5.3 and 1,189 replay rows, the base model's own thinking-off replies to general prompts. A first run on the reference replies alone cut math, MMLU and IFEval by more than two paired standard errors; the replay rows, with nothing else changed, removed every clear drop with thinking off.

## Result

The tuned model scores 97.4 on the 581-item grounded eval against 47.3 for the base, a lead of 50.2 (95% interval 48.1 to 52.2). The untuned Qwen3.5-9B scores 71.9 and the untuned Qwen3.8-27B 88.1, which the tuned 4B leads by 9.4 (6.7 to 12.3). On 199 fresh items from pages of Dec 3-4 it scores 96.6 against 47.0, a lead of 49.6 (45.7 to 53.1), and 8.5 (3.1 to 13.8) over the 27B in one job. All are means over seeds 0, 1 and 2 on one H200 with thinking off, rounded against the tuned model.

| Point | Base | Tuned |
|---|---:|---:|
| Content score | 50.2 | 97.5 |
| Exact abstention / answerable items correct, % | 5.9 / 94.4 | 97.9 / 97.2 |
| Citation precision / recall, % | 93.4 / 90.1 | 98.2 / 92.3 |
| Format compliance, % | 77.7 | 99.7 |
| Output tokens / latency in s, slower with the adapter | 49.8 / 0.17 | 36.7 / 0.20 |
| General check: GSM8K / MMLU | 94.0 / 79.0 | 93.5 / 78.8 |
| General check: IFEval / BFCL simple | 86.4 / 92.3 | 84.1 / 94.4 |
| Base with thinking on at low effort: grounded | 64.4 | 97.4 |
| Without replay rows: grounded / GSM8K | 47.3 / 94.5 | 96.8 / 88.4 |
| Without replay rows: MMLU / IFEval | 79.9 / 87.5 | 75.5 / 77.2 |

Each general check ran base and tuned in one job on 530 items. A clear drop is a task delta below -2 paired standard errors. With thinking off only the run without replay rows has one; with thinking on, instruction following drops without a presence penalty (47.5 against 59.2), not at the card's thinking settings (92.5 against 95.0).

## How to reproduce

```bash
export PYTHONPATH=$PWD && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/grounded/sft-qwen3.5-4b-grounded-lora.yaml --output_dir=/tmp/grounded-train/sft
```

Train from the branch's root on 1 H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (27 minutes). `export PYTHONPATH=$PWD` runs this branch's Halo, and the adapter lands in `/tmp/grounded-train/sft/checkpoint-129`. The eval (`finetune.eval_command`) runs in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one GPU with no token and starts that image itself on a host with Docker: `bash competition/grounded/run_eval.sh --model Qwen/Qwen3.5-4B --latency-probe 20 --adapter chinesepowered-halo/qwen3.5-4b-cite-or-abstain`. Without `--adapter` it scores the base model.

## What it builds on

Published datasets, the same entries as `builds_on`: the replay rows' prompts come from the [Tulu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) and GSM8K's train split, and the general check draws on [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MMLU](https://huggingface.co/datasets/cais/mmlu), [IFEval](https://huggingface.co/datasets/google/IFEval) and [BFCL](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard).

## Limits

The spread covers three sampling seeds of one adapter, and a retrain from a clean checkout scored 0.8 below the shipped adapter in one job (-1.5 to -0.2). The replay rows and our general check share one neutral system prompt, so other system prompts are untested; instruction following sits 2.3 points below the base. Every eval item passed a gpt-4.1-mini verifier, which tilts the set toward questions a strong model gets right.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
