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

We trained one LoRA adapter on Gemma 4 26B-A4B with Halo. The tuned model answers only from 1 to 5 web documents published in November and December 2026, citing a passage after every sentence, or replies exactly "The documents do not answer this question." when they do not hold the answer. The base model already does this well with thinking on, the eval's default, but it reasons first. The entry keeps thinking on and answers grounded questions without its thought channel. Everything is under `competition/grounded/`, with the recipe `sft-gemma4-26b-a4b-grounded-lora.yaml`. Of its 3,847 rows, 2,693 are the base model's own answers, each the median-length one of 4 thinking-on samples that the eval's scorer passed, with the reasoning cut. The other 1,154 are its replies to general and tool-call prompts, reasoning kept. A template fix, `templates/gemma4-grounded.jinja`, closes the thought channel as Gemma does and renders every prompt as before.

## Result

With thinking on, the tuned model writes 37.6 output tokens per reply on the 581-item grounded eval, against 476.6 for the base model, and scores 95.2 against 96.1: a paired bundle bootstrap puts the difference at -0.8, 95% interval -2.9 to +1.2. Scores are means over seeds 0, 1 and 2 on one H200, rounded against the trained models. On 199 fresh items from pages of Dec 3-4 it scores 96.5 against 96.6 (interval -2.2 to +2.1) at 37.0 tokens per reply against 474.5: no measured difference at far fewer tokens.

| Point | Base | Tuned |
|---|---:|---:|
| Latency per reply in seconds | 2.04 | 0.28 |
| Exact abstention, % | 94.4 | 93.1 |
| Near-miss items correct and well formed, % | 95.2 | 88.4 |
| General check, math | 92.3 | 91.7 |
| General check, knowledge | 86.4 | 84.8 |
| General check, instruction following | 86.7 | 85.2 |
| General check, tool use | 93.9 | 95.0 |
| Base with thinking off: grounded score | 65.3 | 95.2 |
| Base with thinking off: output tokens | 41.9 | 37.6 |
| Median pick, reasoning kept: grounded score | 96.1 | 96.3 |
| Median pick: output tokens | 472.7 | 445.0 |
| Shortest pick, reasoning kept: grounded score | 96.1 | 95.9 |
| Shortest pick: output tokens | 472.7 | 400.0 |
| First answer-only run, no replay: instruction following | 87.0 | 66.9 |

It never opens a grounded reply with the thought channel, yet reasons on 1,557 of its 1,590 general replies. A clear drop is a task delta below -2 paired standard errors; the first answer-only run has one and the entry none.

## How to reproduce

```bash
bash competition/grounded/run_eval.sh --model google/gemma-4-26B-A4B-it --latency-probe 20 --adapter chinesepowered-nelson/gemma4-26b-a4b-cite-or-abstain
```

Run it inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` from the branch's root, on one GPU, with no token; on a host with Docker, `run_eval.sh` starts that image. Without `--adapter` it scores the base model. In our job the base run took 471 s and the adapter run 304 s. Training is `finetune.command` in `halo:hopper-1.3.0`.

## What it builds on

Nothing beyond Halo and the third-party models, data and services the writeup lists with licenses: Gemma 4 26B-A4B, GLM-5.3 on Baseten, gpt-4.1-mini, Firecrawl, the Tulu 3 SFT mixture, Hermes function calling v1, GSM8K, MMLU, IFEval and BFCL. Writeup: https://chinesepowered-nelson-halo-cite-or-abstain.static.hf.space/ft-gemma.html.

## Limits

The entry loses on near-miss traps: without its reasoning it abstains less often where the documents hold a related fact. The grounded interval does not rule out a loss of up to about 3 points. The spread covers three sampling seeds of one adapter, trained once at seed 42. Every eval item passed a gpt-4.1-mini verifier, which tilts the set toward questions a strong model gets right.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
