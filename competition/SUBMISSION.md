# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: baseten, nebius, firecrawl
- Team lead: @chinesepowered
- Branch of the public fork that holds the final code: ft-mistral

## What changed and why

We trained one LoRA adapter on Ministral 3 8B with Halo. The tuned model answers only from 1 to 5 web documents published in November and December 2026, citing a passage after every sentence, or replies exactly "The documents do not answer this question." when they do not hold the answer. Everything is under `competition/grounded/`, with the recipe `sft-ministral3-8b-grounded-lora.yaml`. Of its 3,256 training rows, 2,279 are the base model's replies to the training questions, each the median-length one of 4 samples that the eval's scorer marked correct, well formed and precisely cited, and 977 are its replies to general and tool-call prompts. Two runs on GLM-5.3's reference replies scored higher but each lost a general skill.

## Result

The tuned model scores 91.0 on the 581-item grounded eval against 78.4 for the base model. Scores are means over seeds 0, 1 and 2 on one H200, rounded against the trained models. On 199 fresh items from pages of Dec 3-4 its lead holds: 11.5 (95% interval 6.7 to 16.5).

| Point | Base | Tuned |
|---|---:|---:|
| Content score | 82.6 | 92.5 |
| Exact abstention, % | 82.8 | 92.7 |
| Abstention sentence anywhere in reply, % | 94.8 | 92.7 |
| Abstention-item replies answering (keyword check), of 441 | 14 | 26 |
| Answerable items correct, % | 82.3 | 92.3 |
| Citation precision, % | 84.1 | 90.7 |
| Format compliance, % | 90.9 | 97.9 |
| Bridge items correct and well formed, % | 30.5 | 51.4 |
| Output tokens per reply | 46.5 | 43.7 |
| Latency per reply in seconds | 0.20 | 0.31 |
| General check, math (GSM8K) | 94.3 | 92.8 |
| General check, knowledge (MMLU) | 76.5 | 76.8 |
| General check, instruction following (IFEval) | 70.9 | 69.1 |
| General check, tool use (BFCL simple) | 91.7 | 91.6 |
| Run 1, teacher rows only: grounded score | 78.4 | 96.9 |
| Run 1: knowledge | 76.5 | 70.0 |
| Run 1: tool use | 91.7 | 8.3 |
| Run 2, with replay rows: grounded score | 78.4 | 95.6 |
| Run 2: instruction following | 70.3 | 65.0 |

The entry learns the exact sentence, yet in any wording it declines on fewer replies than the base.

Each general check ran base and tuned in one job; a clear drop, a task delta below -2 paired standard errors, occurs twice in run 1, once in run 2 and never in the entry. Tool use ties before rounding.

A second self-distillation round lifts bridge items from 51.4% to 69.5% but the grounded score only 0.2 points (95% interval -1.9 to 2.2) and costs instruction following, so it is not the entry.

## How to reproduce

```bash
bash competition/grounded/run_eval.sh --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --latency-probe 20 --adapter chinesepowered-nelson/ministral-3-8b-cite-or-abstain
```

Run it inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` from the branch's root, on one GPU, with no token; on a host with Docker, `run_eval.sh` starts that image. Without `--adapter` it scores the base model. Each side took 3 minutes or less on one H200. Training is `finetune.command` in `halo:hopper-1.3.0`.

## What it builds on

Nothing beyond Halo and the third-party models, data and services the writeup lists with licenses: Ministral 3 8B, GLM-5.3 on Baseten, gpt-4.1-mini, Firecrawl, the Tulu 3 SFT mixture, Hermes function calling v1, GSM8K, MMLU, IFEval and BFCL. Writeup: https://chinesepowered-nelson-halo-cite-or-abstain.static.hf.space/ft-mistral.html.

## Limits

The entry trails both runs on GLM-5.3's replies, run 2 by 4.6 points, mostly on bridge and near-miss questions, and each run changed two things at once. The spread covers three sampling seeds of one adapter, trained once at seed 42. The general check uses one neutral system prompt. Every eval item passed a gpt-4.1-mini verifier, which tilts the set toward questions a strong model gets right.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
