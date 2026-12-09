# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, baseten, nebius, firecrawl
- Team lead: @chinesepowered
- Branch of the public fork that holds the final code: ft-gpt-oss

## What changed and why

We trained one LoRA adapter on openai/gpt-oss-20b with Halo, on the model's own replies. At low reasoning effort the tuned model answers only from 1 to 5 web documents of November and December 2026, citing a supporting passage after every sentence, or replies exactly "The documents do not answer this question." Halo's SFT trainer trains on 2,425 of the model's replies that the eval's scorer passes. Two passes of Halo's offline GRPO follow, rewarded by the eval's scoring rules, each a rank-32 adapter trained on the merged model and folded in with `concat_lora.py`. Pass 1 came out +1.1 over the SFT adapter (-0.6 to +2.9), so pass 2 ran.

## Result

The tuned model scores 89.7 on the 581-item grounded eval against 59.0 for the base, +30.7 by a paired bundle bootstrap (95% interval +27.5 to +33.8): means over seeds 0, 1 and 2 at low effort on one H200, rounded against the tuned model.

| Point | Baseline | Tuned |
|---|---:|---:|
| Grounded / content score, base | 59.0 / 80.4 | 89.7 / 91.6 |
| Grounded / output tokens, base at high effort, later job (lead +5.1, +2.8 to +7.5) | 84.6 / 701.4 | 89.7 / 81.1 |
| Grounded, SFT adapter in the same job | 87.6 | 89.7 |
| Near-miss / unanswerable correct and well formed, SFT adapter, % | 76.9 / 95.0 | 86.2 / 93.5 |
| Fresh items (199): grounded, base / SFT adapter in the same job | 62.9 / 87.2 | 91.9 |
| Output tokens / latency in seconds, SFT adapter | 75.5 / 0.24 | 81.1 / 0.28 |
| General check: math / knowledge, % | 93.2 / 80.9 | 94.0 / 81.1 |
| General check: instruction following / tool use, % | 68.9 / 97.3 | 75.8 / 97.7 |

Over the SFT adapter in one job the gain is +2.1 (+0.1 to +4.2), a thin lower bound, mostly in trap decisions. Of the 441 replies to the 147 abstention items, answers fall from 42 to 30, though 7 unanswerable replies add an uncited sentence, against 1. On the fresh items it is +4.7 (+1.3 to +8.6). A third pass led pass 2 on our eval but trailed it on the fresh items, so it did not ship. No general-check task drops by over 2 paired SEs.

## How to reproduce

```bash
export PYTHONPATH=$PWD && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/grounded/sft-gpt-oss-20b-grounded-lora.yaml --output_dir=/tmp/grounded-train/sft && python scripts/after_training/merge_peft_adapters.py --adapter_dir /tmp/grounded-train/sft/checkpoint-75 --output_dir /tmp/grounded-train/merged --streaming && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py competition/grounded/offline-grpo-gpt-oss-20b-grounded.yaml --output_dir=/tmp/grounded-train/grpo-pass1 --model_name_or_path=/tmp/grounded-train/merged && python3 competition/grounded/concat_lora.py --first /tmp/grounded-train/sft/checkpoint-75 --second /tmp/grounded-train/grpo-pass1 --out /tmp/grounded-train/fold-pass1 && rm -rf /tmp/grounded-train/merged && python scripts/after_training/merge_peft_adapters.py --adapter_dir /tmp/grounded-train/fold-pass1 --output_dir /tmp/grounded-train/merged-pass2 --streaming && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py competition/grounded/offline-grpo-gpt-oss-20b-grounded-pass2.yaml --output_dir=/tmp/grounded-train/grpo-pass2 --model_name_or_path=/tmp/grounded-train/merged-pass2 && python3 competition/grounded/concat_lora.py --first /tmp/grounded-train/fold-pass1 --second /tmp/grounded-train/grpo-pass2 --out /tmp/grounded-train/fold-pass2
```

Train from the branch's root on 1 H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (136 minutes). `export PYTHONPATH=$PWD` runs this branch's Halo, not the image's copy, and the adapter lands in `/tmp/grounded-train/fold-pass2`. The eval (`finetune.eval_command`) runs in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one GPU with no token and starts that image itself on a host with Docker: `bash competition/grounded/run_eval.sh --model openai/gpt-oss-20b --latency-probe 20 --adapter chinesepowered-halo/gpt-oss-20b-cite-or-abstain`. Without `--adapter` it scores the base.

## What it builds on

The general check draws on [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MMLU](https://huggingface.co/datasets/cais/mmlu), [IFEval](https://huggingface.co/datasets/google/IFEval) and [BFCL](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard), as `builds_on` lists.

## Limits

Most of the lead over the base is the reply format the SFT stage taught. The eval items decided that pass 2 ran and the fresh items that pass 3 did not; each shipped pass trained once, at seed 42. The general check's base scored 68.9 on instruction following against 73.1 in another job, so that gain is mostly noise. A gpt-4.1-mini verifier passed every eval item, which tilts the set toward questions a strong model gets right.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
