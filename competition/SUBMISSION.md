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

We trained one LoRA adapter on nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 with Halo's SFT trainer, on one H200. With thinking off, the tuned model answers only from 1 to 5 web documents published in November and December 2026, ends every sentence with the id of the passage that supports it, and replies exactly "The documents do not answer this question." when they do not hold the answer. The pipeline, the recipe `sft-nemotron-3.5-lightning-grounded-lora.yaml`, the eval and the general check are under `competition/grounded/`. The adapter trains for two epochs on 4,184 rows: 3,016 reference replies by GLM-5.3 and 1,168 replay rows, the base model's own thinking-off replies to general prompts. The reference replies alone cut MMLU by more than two paired standard errors. One epoch with the replay rows removed that drop but missed abstentions, since no replay row abstains, and the second epoch restored them.

## Result

The tuned model scores 94.6 on the 581-item grounded eval against 11.4 for the base model with thinking off, the setting the eval pins. With thinking on, the base scores 75.8 and writes 1,029 output tokens per reply, against 39.4 for the tuned model. All are means over seeds 0, 1 and 2 on one H200, rounded against the tuned model. On 199 fresh items from pages of Dec 3-4 both leads hold: 80.6 over thinking off (95% interval 76.3 to 84.7) and 18.0 over thinking on (12.8 to 23.5).

| Point | Base | Tuned |
|---|---:|---:|
| Content score | 16.7 | 94.8 |
| Exact abstention, % | 21.8 | 96.3 |
| Abstention-item replies declining in any wording (keyword check), of 441 | 214 | 426 |
| Abstention-item replies answering (keyword check), of 441 | 227 | 15 |
| Citation precision, % | 91.1 | 94.5 |
| Citation recall, % | 10.1 | 90.7 |
| Format compliance, % | 13.8 | 99.5 |
| Output tokens per reply, longer with the adapter | 13.6 | 39.4 |
| Latency per reply in seconds, slower with the adapter | 0.07 | 0.21 |
| General check, math (GSM8K) | 92.5 | 93.1 |
| General check, knowledge (MMLU) | 81.4 | 82.5 |
| General check, instruction following (IFEval) | 75.9 | 74.4 |
| General check, tool use (BFCL simple) | 76.7 | 92.2 |
| Ablation, teacher rows only, grounded score | 11.4 | 93.9 |
| Ablation, teacher rows only, knowledge | 81.5 | 77.1 |
| Ablation, replay rows for one epoch, grounded score | 11.4 | 87.4 |

Each general check ran base and tuned in one job on 530 items; a clear drop, a task delta below -2 paired standard errors, appears only in the knowledge task without replay rows.

## How to reproduce

```bash
export PYTHONPATH=$PWD && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py competition/grounded/sft-nemotron-3.5-lightning-grounded-lora.yaml --num_train_epochs=2 --output_dir=/tmp/grounded-train/sft
```

Fine-tuning runs on 1 H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (65 minutes). Eval (`finetune.eval_command`): `bash competition/grounded/run_eval.sh --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --latency-probe 20 --adapter chinesepowered-halo/nemotron-3.5-lightning-cite-or-abstain`.
Run it inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` from the branch's root, on one GPU, with no token; on a host with Docker, `run_eval.sh` starts that image. Without `--adapter` it scores the base model, and `--template-kwargs enable_thinking=true` turns thinking on. Each side took 7 minutes or less on one H200. Train with `finetune.command` in `halo:hopper-1.3.0` from the branch's root. It writes only under `/tmp/grounded-train`, and its `export PYTHONPATH=$PWD` runs this branch's Halo rather than the image's copy in `/workspace`. The adapter lands in `/tmp/grounded-train/sft/checkpoint-258`, which `--adapter /tmp/grounded-train/sft/checkpoint-258` scores.

## What it builds on

Published datasets, the same entries as `builds_on`: the replay rows' prompts come from the [Tulu 3 SFT mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) and GSM8K's train split, and the general check draws on [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [MMLU](https://huggingface.co/datasets/cais/mmlu), [IFEval](https://huggingface.co/datasets/google/IFEval) and [BFCL](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard).

## Limits

The spread covers three sampling seeds of one adapter per run. We chose the second epoch after seeing the first one's score on this eval. The tuned model runs with thinking off only. The general check uses one neutral system prompt; instruction following sits 1.4 points below the base. Every eval item passed a gpt-4.1-mini verifier, which tilts the set toward questions a strong model gets right.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @chinesepowered, 2026-12-02
