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

## Make fresh items

```bash
python competition/grounded/fresh_items.py --from 2026-12-14 --to 2026-12-15 --out <dir>
bash competition/grounded/run_eval.sh --items <dir>/fresh_items.jsonl \
    [--model <hub id>] [--adapter <hub id or directory>]
```

`fresh_items.py` makes eval items of the kinds the published eval holds from pages published between `--from` and
`--to`, with the scripts of [How the data was made](#how-the-data-was-made) and the settings of our own fresh set.
Firecrawl searches the 47 queries of the eval pass over the window and scrapes up to 100 pages (`--max-scrapes`), none
of them a page the published dataset uses. Pages that repeat or retell a published document are dropped. GLM-5.3 on
Nebius writes the questions at low reasoning, and gpt-4.1-mini verifies them through OpenRouter. `--service baseten`
runs GLM-5.3 on Baseten at its default reasoning, as for the published data, and `--verifier-service openai` calls
gpt-4.1-mini on OpenAI, as for our fresh set. Items whose question or document resembles a published one are dropped,
and up to 110 standard and 90 hard items are kept (`--standard-items`, `--hard-items`).
`check_overlap.py` then audits them against every published train and eval file, and the run stops on any overlap.

The run needs three keys, each from a file or an environment variable: `--firecrawl-key-file` or
`FIRECRAWL_API_KEY`, `--teacher-key-file` or `NEBIUS_API_KEY`, and `--verifier-key-file` or `OPENROUTER_API_KEY`.
The teacher's variable is `BASETEN_API_KEY` with `--service baseten`, and the verifier's is `OPENAI_API_KEY` with
`--verifier-service openai`. The run prints and writes no key. `--dry-run` prints every command and calls no
service, and a run that stops resumes when it starts again with the same `--out`. It runs in the Halo image, or on
Python 3.12 with `requests`, `pyyaml`, `numpy`, `scikit-learn`, `python-dateutil`, `tokenizers`, `openai` and
`huggingface_hub`.

We ran these steps one at a time for our own fresh set, on pages of Dec 3-4, 2026. They kept 200 items from 39 pages,
and we removed one more by hand after scoring, a conflict item whose fact a training item teaches. The run cost 349
Firecrawl credits (232 for the 47 searches and 117 for 100 scrapes), 0.50 million tokens of GLM-5.3 and 0.33 million
of gpt-4.1-mini. It writes these files under `<dir>`:

- `fresh_items.jsonl`, the items, standard first, then hard;
- `crawl/crawl_log_eval.json`, the searches, scrapes and Firecrawl credits;
- `items_eval.report.json` and `items_hard_eval.report.json`, the outcome of every check of every generated item;
- `fresh_items.report.json`, the items the overlap audit and repeated questions removed, and the kinds kept;
- `overlap_report.json` and `qa_report.json`, the final audits;
- `usage.jsonl`, the tokens of every model call.

By our run's logs, a run takes about 18 minutes. The 47 searches run one after another and took 5 minutes, the 100
scrapes took 9 because Firecrawl let our account make 10 scrapes a minute, and the model calls took 4. At that rate
`--max-scrapes 50` saves about 5 minutes of scraping and keeps about half the pages.

`python competition/grounded/validate_items.py <file>` checks an items file, generated or written by hand, against
what `eval.py` loads and `scoring.py` reads. Each item needs a unique `id`, a `question`, `documents` whose passages
carry the `pid` of their position (`D1.P1`, `D1.P2`, then `D2.P1`), and `answerable` as true or false. An answerable
item also needs `gold_passages` from its documents and a `gold_answer` or `accepted_answers`. The script prints each
problem with the item's id, exits non-zero on any, and needs only `huggingface_hub`. `paired_bootstrap.py` also reads
each item's `bundle_id`, which groups the items written on the same documents.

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
