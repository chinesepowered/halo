# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, baseten, nebius, firecrawl
- Team lead: @chinesepowered
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

We trained one LoRA adapter on Inkling-2-Mini with Halo, only on the model's own replies. At low thinking effort, which the eval pins, the tuned model answers only from 1 to 5 web documents from November and December 2026, cites a passage after every sentence, and replies exactly "The documents do not answer this question." when they do not hold the answer. Rounds 1 and 2 are self-distillation with Halo's SFT trainer. Round 3 adds two passes of Halo's offline GRPO, rewarded by the eval's scoring rules: each samples the model 8 times on 899 RL-pool items, keeps groups whose rewards span at least 0.3, trains a rank-32 adapter on the merged model and folds it in with `concat_lora.py`. Pass 1 (174 groups) came out 1.6 points above round 2, interval -0.4 to +3.7, so pass 2 ran on 171 groups from two draws of pass 1's model.

The eval runs in vLLM's nightly image, which loads the looped model, and `engine_adapter.py` renames the adapter's keys for its LoRA loader.

## Result

The tuned model scores 95.4 on the 581-item grounded eval against 85.3 for the base at low effort; a paired bundle bootstrap puts the difference at +10.1, 95% interval +8.0 to +12.5. All are means over seeds 0, 1 and 2 on one H200, rounded against the tuned model.

| Point | Base | Tuned |
|---|---:|---:|
| Grounded / content score | 85.3 / 88.2 | 95.4 / 96.6 |
| Near-miss / unanswerable items correct and well formed, % | 69.8 / 80.1 | 92.8 / 93.5 |
| Output tokens per reply / latency in seconds | 194.2 / 0.96 | 186.0 / 1.52 |
| Base at default effort: grounded / output tokens | 88.0 / 288.1 | 95.4 / 186.0 |
| Round 2, SFT only, before GRPO: grounded | 89.9 | 95.4 |
| Fresh items (199): grounded, base / round 2 in one job | 86.5 / 93.0 | 94.6 |
| General check: math / knowledge, % | 96.3 / 87.4 | 96.2 / 88.6 |
| General check: instruction following / tool use, % | 90.6 / 94.5 | 92.5 / 93.8 |

The entry leads the base at default effort by +7.5 (+5.5 to +9.4) at 102.2 fewer output tokens, and round 2 by +5.6 (+3.5 to +7.7). No general-check task drops by over 2 paired standard errors. On fresh items it is level with round 2 in one job, +1.7 (-0.4 to +3.9); the base's fresh replies come from an earlier job, in which round 2 scored 89.7.

## How to reproduce

```bash
export PYTHONPATH=$PWD && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/grounded/sft-inkling2-mini-grounded-lora.yaml --tools_field=tools --output_dir=/tmp/grounded-train/sft-r2 && python scripts/after_training/merge_peft_adapters.py --adapter_dir /tmp/grounded-train/sft-r2/checkpoint-124 --output_dir /tmp/grounded-train/merged --streaming && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py competition/grounded/offline-grpo-inkling2-mini-grounded.yaml --output_dir=/tmp/grounded-train/grpo-pass1 --model_name_or_path=/tmp/grounded-train/merged --num_train_epochs=2 && python3 competition/grounded/concat_lora.py --first /tmp/grounded-train/sft-r2/checkpoint-124 --second /tmp/grounded-train/grpo-pass1 --out /tmp/grounded-train/fold-pass1 && rm -rf /tmp/grounded-train/merged && python scripts/after_training/merge_peft_adapters.py --adapter_dir /tmp/grounded-train/fold-pass1 --output_dir /tmp/grounded-train/merged-pass2 --streaming && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py competition/grounded/offline-grpo-inkling2-mini-grounded-pass2.yaml --output_dir=/tmp/grounded-train/grpo-pass2 --model_name_or_path=/tmp/grounded-train/merged-pass2 --num_train_epochs=2 && python3 competition/grounded/concat_lora.py --first /tmp/grounded-train/fold-pass1 --second /tmp/grounded-train/grpo-pass2 --out /tmp/grounded-train/fold-pass2
```

Fine-tuning runs on 1 H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (180 minutes). Eval (`finetune.eval_command`): `bash competition/grounded/run_eval.sh --model thinkingmachines/Inkling-2-Mini --latency-probe 20 --adapter chinesepowered-halo/inkling-2-mini-cite-or-abstain`.
Run it from the branch's root on one GPU, with no token, inside `vllm/vllm-openai@sha256:4d062f862c8e905f99e5a0927d2833d042982e39e0ae2287b50e2500d0532cca`; on a host with Docker, `run_eval.sh` starts that image. Without `--adapter` it scores the base, and `--template-kwargs reasoning_effort=null` sets the default effort. Train with `finetune.command` in `halo:hopper-1.3.0` from the branch's root. It writes only under `/tmp/grounded-train`, and its `export PYTHONPATH=$PWD` runs this branch's Halo rather than the image's copy in `/workspace`. The adapter lands in `/tmp/grounded-train/fold-pass2`, which `--adapter /tmp/grounded-train/fold-pass2` scores.

## What it builds on

Published datasets, the same entries as `builds_on`: the replay rows' prompts come from the [Tulu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture), GSM8K's train split and [Hermes function calling v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1), and the general check draws on [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MMLU](https://huggingface.co/datasets/cais/mmlu), [IFEval](https://huggingface.co/datasets/google/IFEval) and [BFCL](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard).

## Limits

Most of the lead is the reply form: in some wording the base already declines in 432 of 441 replies to abstention items and the entry in 434. The eval items decided that pass 2 ran; on the fresh items, which no training decision saw, the entry is level with round 2. Each pass trained once, at seed 42. Every eval item passed a gpt-4.1-mini verifier, which tilts the set toward questions a strong model gets right.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
