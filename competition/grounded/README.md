# Grounded cite-or-abstain

A model answers a question from one to five web pages published after its release. It ends every sentence with the
ids of the passages that support it, or it replies with one fixed sentence when the pages do not hold the answer.
This folder builds the data, trains the LoRA adapters with Halo, and scores them. The published data is the
Hugging Face dataset `chinesepowered-halo/halo-grounded-cite-or-abstain`, pinned by revision in `published.py`.

## Score a model

```bash
bash competition/grounded/run_eval.sh [--model <hub id>] [--adapter <hub id or directory>]
```

`run_eval.sh` runs `eval.py` on one GPU in the public vLLM image that serves the model (`images.py`):
`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, or for Inkling-2-Mini, whose looped architecture that build lacks,
vLLM's nightly `vllm/vllm-openai@sha256:4d062f862c8e905f99e5a0927d2833d042982e39e0ae2287b50e2500d0532cca`, which loads an adapter under the
release checkpoint's module names (`engine_adapter.py` writes that copy). It scores the 581 published eval items at
sampling seeds 0, 1 and 2 with the model's pinned settings from `model_profiles.py`, and needs no key. The grounded
score is deterministic (`scoring.py`): half the share of answerable items answered correctly with every sentence cited,
plus half the share of unanswerable items answered with the exact abstention, whose one optional extra sentence must
cite what the documents do cover, as the prompt asks. `eval_report.py` prints the tables,
`paired_bootstrap.py` compares two runs item by item, and `general_eval.py` with `general_check.py` checks that a
fine-tune keeps its base model's math, knowledge, instruction following and tool use.

## Train

The recipe of each entry names its published rows, so `python scripts/training/sft.py <recipe>` trains it as it stands.
The Glimmer entry adds offline GRPO on the merged SFT model (`offline-grpo-glimmer-grounded.yaml`), and
`concat_lora.py` folds the two adapters into one exact adapter on the base. The Inkling-2-Mini entry adds two passes
of offline GRPO to its SFT adapter, each with `--num_train_epochs=2`, and `hfjobs_grpo.py` runs a pass in one job: it
merges the adapter the pass continues from into the release, trains a fresh adapter on the merged model and folds the
two adapters into the run's adapter. Pass 1 trains `offline-grpo-inkling2-mini-grounded.yaml` on the SFT model, and
pass 2 trains `offline-grpo-inkling2-mini-grounded-pass2.yaml` on the release with pass 1's folded adapter merged in.
The gpt-oss-20b entry adds two passes to its SFT adapter the same way, one epoch each:
`offline-grpo-gpt-oss-20b-grounded.yaml` on the SFT model, then `offline-grpo-gpt-oss-20b-grounded-pass2.yaml` on the
release with pass 1's folded adapter merged in. `offline-grpo-ministral3-8b-grounded.yaml` continues Ministral 3 8B's
SFT adapter the same way in one pass, on samples at the eval's settings, with as many guard groups as trap groups.

## How the data was made

| Stage | Scripts |
|---|---|
| Documents: search and scrape fresh pages, clean them, split passages, assign splits | `crawl.py`, `documents.py`, `split.py`, `filter_stale.py`, `queries.yaml` |
| Items: a teacher writes questions of six kinds (single, multi, bridge, conflict, near-miss, unanswerable); checks and a verifier keep the good ones | `make_items.py`, `verify_items.py`, `add_answer_variants.py`, `check_overlap.py`, `qa_report.py` |
| Pools: the train items, split between SFT and GRPO | `build_pools.py`, `build_rl_items.py` |
| SFT rows: the model's own sampled replies, the median-length qualifying one per item (for Glimmer also checked by White Circle) | `sample_grpo.py`, `build_rft.py`, `whitecircle_context.py`, `whitecircle_pacing.py` |
| Replay rows: the base model's own general replies, tool calls included, about 30% of a mix | `build_replay_prompts.py`, `sample_replay.py`, `replay_rows.py`, `mix_sft.py` |
| GRPO rows: sampled groups, rewarded by the eval's rules, for Glimmer plus White Circle; Inkling's second pass pools two sampling runs per item; gpt-oss caps the groups that push toward abstaining (`--cap`) | `grpo_rewards.py`, `grpo_rollouts.py`, `score_rollouts.py`, `build_grpo.py`, `grpo-rewards-whitecircle.yaml` |
| Judges: an LLM panel rates whether each cited passage supports its sentence | `judge_attribution.py` |

`prompts.py` holds the system prompt and the abstention sentence that data, training and eval share.
`teacher_client.py` and `usage_report.py` call the model services and count their tokens.

## Where the jobs ran

`hfjobs_*.py` start each step on one GPU through `hf_runs.py` and `hf_job.py`, on Hugging Face Jobs or, with
`--backend modal`, on Modal (`modal_jobs.py`). The Glimmer runs used `modal_eval.py`, `modal_train.py` and
`modal_grpo.py`.

## Tests

```bash
python -m pytest competition/grounded
```
