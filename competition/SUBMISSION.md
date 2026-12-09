# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: baseten, nebius, firecrawl
- Team lead: @chinesepowered
- Branch of the public fork that holds the final code: ft-nemotron

## What changed and why

We trained one LoRA adapter on nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 with Halo's SFT trainer, on one H200. With thinking off, the tuned model answers only from 1 to 5 web documents published in November and December 2026, ends every sentence with the id of the passage that supports it, and replies exactly "The documents do not answer this question." when they do not hold the answer. The recipe, `sft-nemotron-3.5-lightning-grounded-lora.yaml`, trains two epochs on 4,184 rows: 3,016 reference replies by GLM-5.3 and 1,168 replay rows, the base model's own thinking-off replies to general prompts. The reference replies alone cut MMLU by more than two paired standard errors; the replay rows removed that drop, and the second epoch restored the abstentions that one epoch missed. Two offline GRPO passes on top of the entry, run on Modal, did not ship; the second led the entry by 0.5 points, 95% interval -0.4 to 1.4.

## Result

With thinking off, the tuned model scores 94.6 on the 581-item grounded eval against 75.8 for the base with thinking on, a lead of 18.8 points (95% interval 15.4 to 22.3), and writes 39.4 output tokens per reply against 1,029. With thinking off, the setting the eval pins, the base scores 11.4. All are means over seeds 0, 1 and 2 on one H200, rounded against the tuned model. On 199 fresh items from pages of Dec 3-4 both leads hold: 18.0 over thinking on (12.8 to 23.5) and 80.6 over thinking off (76.3 to 84.7).

| Point | Base, thinking off | Tuned |
|---|---:|---:|
| Content score | 16.7 | 94.8 |
| Exact abstention, % | 21.8 | 96.3 |
| Abstention items (441): declines in any wording / answers | 214 / 227 | 426 / 15 |
| Citation precision / recall, % | 91.1 / 10.1 | 94.5 / 90.7 |
| Output tokens / latency in s, higher with the adapter | 13.6 / 0.07 | 39.4 / 0.21 |
| General check: GSM8K / MMLU | 92.5 / 81.4 | 93.1 / 82.5 |
| General check: IFEval / BFCL simple | 75.9 / 76.7 | 74.4 / 92.2 |
| Teacher rows only: grounded / MMLU | 11.4 / 81.5 | 93.9 / 77.1 |

Each general check ran base and tuned in one job on 530 items; a clear drop is a task delta below -2 paired standard errors.

## How to reproduce

```bash
export PYTHONPATH=$PWD && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/grounded/sft-nemotron-3.5-lightning-grounded-lora.yaml --num_train_epochs=2 --output_dir=/tmp/grounded-train/sft
```

Train from the branch's root on 1 H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (65 minutes). `export PYTHONPATH=$PWD` runs this branch's Halo, not the image's copy, and the adapter lands in `/tmp/grounded-train/sft/checkpoint-258`. The eval (`finetune.eval_command`) runs in `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` on one GPU with no token, 7 minutes or less a side, and starts that image itself on a host with Docker: `bash competition/grounded/run_eval.sh --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --latency-probe 20 --adapter chinesepowered-halo/nemotron-3.5-lightning-cite-or-abstain`. Without `--adapter` it scores the base, and `--template-kwargs enable_thinking=true` turns thinking on.

## What it builds on

Published datasets, the same entries as `builds_on`: the replay rows' prompts come from the [Tulu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) and GSM8K's train split, and the general check draws on [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MMLU](https://huggingface.co/datasets/cais/mmlu), [IFEval](https://huggingface.co/datasets/google/IFEval) and [BFCL](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard).

## Limits

Spreads cover three sampling seeds of one adapter. We chose the second epoch after seeing the first one's score on this eval; the fresh items came after that choice. The tuned model runs with thinking off only, and the general check uses one neutral system prompt. Every eval item passed a gpt-4.1-mini verifier, which tilts the set toward questions a strong model gets right.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
