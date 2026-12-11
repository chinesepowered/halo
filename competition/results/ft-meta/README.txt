competition/results/ft-meta/README.txt

Where each number of competition/submission.yaml comes from. Paths are relative to this folder. Every eval score is
  on eval_items_v2.jsonl (581 items, sha256 83c309803d66dd6a...), the mean over sampling seeds 0, 1 and 2, scored by
  competition/grounded/scoring.py at commit 5713b61: an abstention may add one sentence, which must cite a passage
  and cite no id the documents lack.

Scorer: every eval report and summary JSON here (*.report.txt, *.summary.json) and every bootstrap report was
  regenerated on CPU from the runs' saved replies with eval_report.py and paired_bootstrap.py at 5713b61. The
  entry's metrics.json, which eval.py wrote at run time, equals a fresh score at that commit. The grounded eval logs
  in base-eval/, base-eval-medium/, sft-v1b-eval2/, sft-v2-eval/ and v2-grpo-eval/ keep the tables eval.py printed
  at run time, scored before 5713b61.

Rounding (AGENTS.md: never round a result in the participant's favour): the tuned side of a point rounds against us
  (higher-is-better down, output tokens and latency up); a baseline rounds against us too (higher-is-better up,
  tokens and latency down); in the general check fewer output tokens is the failure, so the tuned side rounds down
  and the base side up; a bootstrap lead and its interval bounds round down. A seed standard deviation rounds up
  for the tuned side and down for a baseline, and a general-check paired standard error rounds up beside a gain and
  down beside a drop. Float noise below 1e-9 is cleared before rounding.

Folders
- base-eval/: the base model at low and high reasoning (Modal run base-eval): low.log and high.log are the eval
  logs, scored at run time on the eval file before its answer-variant fix; low.v2.* and high.v2.* rescore the saved
  replies on CPU against eval_items_v2.jsonl with competition/grounded/eval_report.py (report and summary JSON);
  outcome.json holds each step's seconds.
- base-eval-medium/: the base at medium reasoning, same layout.
- sft-v1b-eval2/: SFT v1 (the teacher's reference replies, an ablation): eval log and its v2 rescore.
- sft-v2-eval/: SFT v2 alone (an ablation): eval log (run on eval_items_v2.jsonl), outcome.json, and
  eval_report.py's report and summary of its replies.
- v2-grpo-eval/: the entry, SFT v2 and GRPO folded into one adapter: eval log, outcome.json, eval.py's metrics.json
  (per-item scores at seeds 0-2), and eval_report.py's report and summary (per-kind tables).
- general/: general checks, each side in its own Modal job: general-base (the base), general-v2-grpo (the entry)
  and general-sft-v2 (SFT v2 alone), each with eval metrics.json; v2-grpo.compare.txt and sft-v2.compare.txt are
  general_check.py compare outputs against the base.
- bootstrap/: paired_bootstrap.py reports: 581 items in 165 bundles, 10,000 draws, seed 0, seeds 0-2 per side.
- judge/: judge_attribution.py panel reports, seed 0: the entry (v2grpo), the base at low and at high, and SFT v1
  (sftv1) and SFT v2 (sftv2), the two other runs the panel judged.
- rows/: up to 20 rows of each kind, verbatim and drawn with seed 0, from the two training files the dataset
  publishes as glimmer_sft (SFT v2, 2,641 rows) and glimmer_grpo (GRPO, 317 groups of 4); each .index.jsonl gives a
  sampled row's line in the full file, its item id and kind; the .report.json files are the builders' reports of
  the full files.
- judge-nebius/: DeepSeek-V4-Pro on Nebius Token Factory judging seed 0's answers to answerable items (judge_attribution.py): per run its verdicts, log and report.
- fresh/: the fresh-items check, 199 items written after training from 39 pages of Dec 3-4, 2026 (sha256
  5289f9d443b02218...; the dataset publishes the file as fresh/fresh_items_dec3-4.jsonl, config fresh_eval). One Modal
  job on one H200 ran low, high, ours on 200 items with the headline flags; job/ keeps its meta.json, eval logs,
  eval_report.py output and 200-item bootstraps as the job and the first check wrote them. The files at the top
  rescore the saved replies on CPU without the dropped item (hard_eval-0033-q4, a conflict item whose fact, the 2026
  Formula 1 champion, a training item teaches): <step>.summary.json and <step>.report.log with eval_report.py,
  bootstrap_*.json with paired_bootstrap.py (199 items in 86 bundles, 10,000 draws, seed 0, seeds 0-2 per side).
  overlap_check.json is check_overlap.py's report on the 199 items against every training and eval file
  (set/overlap_inputs.txt lists them); set/ holds the crawl log, the split and verification reports, the set's report
  and the generation's usage ledger.
- whitecircle-probes/: two checks of White Circle's grounding verdicts, run on Dec 3 before the GRPO stage: the
  probe of the GRPO reward term on labelled replies and the length sweep; section "White Circle probes" below.
- whitecircle-grpo/: what White Circle's reward term changed in the GRPO data (Dec 11): the GRPO set's groups file
  and build report as build_grpo.py wrote them on Dec 3, whitecircle_counterfactual.py's report, the paired replies
  it wrote for the attribution judge (runs/) and DeepSeek-V4-Pro's verdicts on them (judge/); section "White Circle
  in the GRPO data" below.

- real-applications/: a trial of the entry, and of ft-hf, on twenty questions about events of Dec 5-10, 2026,
  written down before any search (Dec 11): the protocol, searches, pages and bundles, all 80 replies, Claude Code's
  assessment of every sentence, the judge's second opinion and the tools; results.md first. Section "Real-application
  trial" below.
result.baseline and result.value
- result.baseline 89.4: the first point below.
- result.value 98.7: the first point below.

result.points (manifest value = unrounded source value, rounded as stated)
[1] grounded score, base at low reasoning vs tuned
    baseline 89.4 = base-eval/low.v2.summary.json subsets.all.summary.grounded_score.mean = 89.3753, rounded up
    value 98.7 = v2-grpo-eval/metrics.json summary.grounded_score.mean = 98.7748, rounded down
[2] content score (grounded score minus the well-formed check, so uncited sentences, bracket form, an abstention's added sentences and leftover chat markup pass; answers still need the gold answer, a gold citation and no missing id, abstentions the exact opening sentence)
    baseline 98.7 = base-eval/low.v2.summary.json subsets.all.summary.content_score.mean = 98.6980, rounded up
    value 99.2 = v2-grpo-eval/metrics.json summary.content_score.mean = 99.2704, rounded down
[3] citation precision
    baseline 95.3 = base-eval/low.v2.summary.json subsets.all.summary.citation_precision.mean x 100 = 95.2253,
      rounded up
    value 96.6 = v2-grpo-eval/metrics.json summary.citation_precision.mean x 100 = 96.6462, rounded down
[4] citation recall
    baseline 94.0 = base-eval/low.v2.summary.json subsets.all.summary.citation_recall.mean x 100 = 93.9324, rounded
      up
    value 94.4 = v2-grpo-eval/metrics.json summary.citation_recall.mean x 100 = 94.4700, rounded down
[5] mean output tokens per reply (lower is better)
    baseline 166.8 = base-eval/low.v2.summary.json subsets.all.summary.mean_output_tokens.mean = 166.8566, rounded
      down
    value 163.9 = v2-grpo-eval/metrics.json summary.mean_output_tokens.mean = 163.8600, rounded up
[6] mean latency, seconds per reply, one request at a time (lower is better; slower with the adapter)
    baseline 2.09 = base-eval/low.v2.summary.json run.latency.mean_seconds = 2.0959, rounded down
    value 2.82 = v2-grpo-eval/metrics.json run.latency.mean_seconds = 2.8126, rounded up
[7] grounded score, base at high reasoning (reference, 425.8 tokens) vs tuned at low
    baseline 97.2 = base-eval/high.v2.summary.json subsets.all.summary.grounded_score.mean = 97.1271, rounded up
    value 98.7 = v2-grpo-eval/metrics.json summary.grounded_score.mean = 98.7748, rounded down
[8] grounded score, base at medium reasoning (reference, 258.1 tokens) vs tuned at low
    baseline 94.5 = base-eval-medium/medium.v2.summary.json subsets.all.summary.grounded_score.mean = 94.4042,
      rounded up
    value 98.7 = v2-grpo-eval/metrics.json summary.grounded_score.mean = 98.7748, rounded down
[9] general check, math (GSM8K, 150 items), %
    baseline 95.4 = general/general-base/metrics.json summary.math.mean x 100 = 95.3333, rounded up
    value 96.0 = general/general-v2-grpo/metrics.json summary.math.mean x 100 = 96.0000, rounded down
[10] general check, knowledge (MMLU, 200 items), %
    baseline 88.7 = general/general-base/metrics.json summary.knowledge.mean x 100 = 88.6667, rounded up
    value 89.6 = general/general-v2-grpo/metrics.json summary.knowledge.mean x 100 = 89.6667, rounded down
[11] general check, instruction following (IFEval, 120 items), %
    baseline 90.0 = general/general-base/metrics.json summary.instruction_following.mean x 100 = 90.0000, rounded
      up
    value 91.1 = general/general-v2-grpo/metrics.json summary.instruction_following.mean x 100 = 91.1111, rounded
      down
[12] general check, tool use (BFCL simple, 60 items), %
    baseline 96.7 = general/general-base/metrics.json summary.tool_use.mean x 100 = 96.6667, rounded up
    value 97.7 = general/general-v2-grpo/metrics.json summary.tool_use.mean x 100 = 97.7778, rounded down
[13] general check, output tokens per reply
    baseline 297.4 = general/general-base/metrics.json summary.mean_output_tokens.mean = 297.3038, rounded up
    value 286.0 = general/general-v2-grpo/metrics.json summary.mean_output_tokens.mean = 286.0050, rounded down
[14] ablation, SFT v2 alone (before GRPO): grounded score
    baseline 89.4 = base-eval/low.v2.summary.json subsets.all.summary.grounded_score.mean = 89.3753, rounded up
    value 94.3 = sft-v2-eval/ours.summary.json subsets.all.summary.grounded_score.mean = 94.3366, rounded down
[15] ablation, SFT v1 on the teacher's reference replies: grounded score
    baseline 89.4 = base-eval/low.v2.summary.json subsets.all.summary.grounded_score.mean = 89.3753, rounded up
    value 94.8 = sft-v1b-eval2/low.v2.summary.json subsets.all.summary.grounded_score.mean = 94.8029, rounded down
[16] fresh items (199, documents of Dec 3-4): grounded score, base at low reasoning vs tuned
    baseline 85.9 = fresh/low.summary.json subsets.all.summary.grounded_score.mean = 85.8586, rounded up
    value 97.1 = fresh/ours.summary.json subsets.all.summary.grounded_score.mean = 97.1128, rounded down
[17] fresh items (199, documents of Dec 3-4): grounded score, base at high reasoning vs tuned at low
    baseline 96.1 = fresh/high.summary.json subsets.all.summary.grounded_score.mean = 96.0269, rounded up
    value 97.1 = fresh/ours.summary.json subsets.all.summary.grounded_score.mean = 97.1128, rounded down
[18] fresh items: mean output tokens per reply, base at high reasoning vs tuned at low (lower is better)
    baseline 453.5 = fresh/high.summary.json subsets.all.summary.mean_output_tokens.mean = 453.5109, rounded down
    value 164.2 = fresh/ours.summary.json subsets.all.summary.mean_output_tokens.mean = 164.1742, rounded up

[19] attribution judge, DeepSeek-V4-Pro on Nebius: % of judged sentences unsupported by their cited passages, seed 0, base at low reasoning vs tuned (lower is better)
    baseline 2.4 = judge-nebius/low_report.json runs.low/Muse-Glimmer-30B.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 2.4752, rounded down
    value 1.4 = judge-nebius/v2grpo_report.json runs.ours/v2-grpo.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 1.3672, rounded up

[20] attribution judge, DeepSeek-V4-Pro on Nebius: % of judged sentences unsupported by their cited passages, seed 0, base at high reasoning vs tuned at low (lower is better)
    baseline 1.4 = judge-nebius/high_report.json runs.high/Muse-Glimmer-30B.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 1.4760, rounded down
    value 1.4 = judge-nebius/v2grpo_report.json runs.ours/v2-grpo.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 1.3672, rounded up

Numbers in notes and elsewhere with a staged source
- bootstrap lead over the base at low: +9.3, 95% interval 7.9 to 10.9 =
  bootstrap/bootstrap_base-low_vs_v2-grpo.json metrics.grounded_score.difference 9.3995, difference_ci [7.9256,
  10.9642], each rounded down
- bootstrap lead over the base at high: +1.6, 95% interval 0.9 to 2.4 =
  bootstrap/bootstrap_base-high_vs_v2-grpo.json metrics.grounded_score.difference 1.6476, difference_ci [0.9210,
  2.4569], each rounded down
- bootstrap lead over SFT v2 alone: +4.4, 95% interval 3.2 to 5.8 = bootstrap/bootstrap_sft-v2_vs_v2-grpo.json
  metrics.grounded_score.difference 4.4382, difference_ci [3.2099, 5.8498], each rounded down
- base run (low): 304.9 s = base-eval/outcome.json, step 'low' seconds
- adapter run: 503.6 s = v2-grpo-eval/outcome.json, step 'ours' seconds
- judge panel, share of answers fully supported, rounded down for the entry and up for a baseline; unsupported
  sentences the other way = judge/<run>_panel_report.json, runs.<run>.judges.<judge>.fully_supported / .unsupported
- seed std of the grounded score 1.4 (base, down) and 0.3 (entry, up) = base-eval/low.v2.summary.json,
  v2-grpo-eval/metrics.json, grounded_score.std
- 2,641 SFT v2 rows, 89 dropped by White Circle, 5 excluded = rows/sft_train_v2.jsonl.report.json, rows,
  whitecircle.dropped, excluded
- 317 of 899 GRPO groups, 1,268 rows = rows/grpo_train_v2.jsonl.report.json, fates.kept, groups, training_rows
- 2.5 times the tokens (base at high over base at low, 2.552, rounded down) = base-eval/high.v2.summary.json,
  base-eval/low.v2.summary.json, subsets.all.summary.mean_output_tokens.mean
- fresh items, bootstrap lead over the base at low: +11.2, 95% interval 8.1 to 14.5 =
  fresh/bootstrap_base-low_vs_entry.json metrics.grounded_score.difference 11.2542, difference_ci [8.1632, 14.5693],
  each rounded down
- fresh items, bootstrap lead over the base at high: +1.0, 95% interval -0.6 to 2.9 =
  fresh/bootstrap_base-high_vs_entry.json metrics.grounded_score.difference 1.0859, difference_ci [-0.5152, 2.9209],
  each rounded down
- fresh items, output tokens per reply: entry 164.2 (up) and base at high 453.5 (down) = fresh/ours.summary.json and
  fresh/high.summary.json subsets.all.summary.mean_output_tokens.mean = 164.174 and 453.511
- 61% fewer tokens than the base at high on our eval = 1 - 163.8600 / 425.8394 = 0.6152 (v2-grpo-eval/metrics.json,
  base-eval/high.v2.summary.json mean_output_tokens), and 63% on the fresh items = 1 - 164.174 / 453.511 = 0.6380,
  each rounded down
- fresh items, how the set was made: 39 pages = fresh/set/split_report_eval.json documents (40 kept by the crawl,
  fresh/set/crawl_log_eval.json documents, less one that retells an original eval page,
  fresh/set/crawl_filter_report.json); 87% and 82% kept = fresh/set/items_eval.report.json kept_after_checks /
  generated = 180 / 207 = 0.8696 and fresh/set/items_hard_eval.report.json 180 / 219 = 0.8219; the 6,000-token cap =
  make_items.py --max-tokens default, which 3 default-effort calls reached with no reply (fresh/set/usage.jsonl,
  purpose generate:eval, completion_tokens 6000); 200 items run and 199 scored, 86 bundles =
  fresh/set/fresh_items.report.json selected, final; no overlap = fresh/overlap_check.json, every count 0
  (shared_doc_ids, shared_urls, near_duplicates, same_story_pairs, repeated_questions, similar_questions)

Not staged: Modal's bill, the Baseten and OpenAI token and call counts (data/usage.jsonl), the training crawl's
  Firecrawl credits, White Circle's request count, SFT v2's train_runtime (its Modal training log) and GRPO's job
  seconds (the launcher's call result) come from the team's run records and are not staged here. The attribution
  judges' costs are staged in their reports (judge/, judge-nebius/).

Retrain check (Dec 7: the fine-tuning command, run again from a clean checkout)
- retrain/train_meta.json: finetune.command as committed on Dec 7, from a clean checkout of this branch on one H200 on
  Modal in public.ecr.aws/whitecircle/halo:hopper-1.3.0, as run glimmer-retrain-check-r2. It took 6,555 s, the model
  download included. That run merged into /tmp/run/merged and wrote its checkpoints under checkpoints/; the command
  now writes everything under /tmp/grounded-train, a form the ft-hf and ft-mistral retrains of Dec 8 ran end to end.
- retrain/sft_trainer_state.json: 81 SFT steps, and the GRPO pass 39, as shipped; the shipped run kept no trainer
  state to compare losses with.
- retrain/eval_meta.json and retrain/{shipped,retrained}.summary.json: the shipped adapter, run glimmer-final, and the
  retrained one in one Modal job on one H200, on eval_items_v2.jsonl at seeds 0, 1 and 2 with the eval's default flags
  and --latency-probe 20: grounded score 98.5 for the shipped adapter and 98.5 for the retrained one, each rounded
  down from 98.5444 and 98.5096.
- retrain/bootstrap_shipped_vs_retrained.json: paired_bootstrap.py over both runs' replies, 581 items in 165 bundles,
  10,000 draws, seed 0: retrained minus shipped -0.1, 95% interval -0.8 to 0.5 (-0.0347, [-0.7043, 0.5882], each
  rounded down); the interval includes zero.

Counts the write-up derives (python3 competition/results/ft-meta/writeup_counts.py prints each, rounded as above)
- eval items by kind: 178 single, 81 multi and 72 unanswerable of the 331 standard items, 100 single, 35 bridge, 40
  conflict and 75 near-miss of the 250 hard ones, so 147 call for the abstention = subsets.{standard,hard}.kinds.
  <kind>.items of any summary.json here
- the judge panel's table: each judge's share of answers fully supported and of sentences unsupported per run, as the
  judge panel line above takes them from judge/<run>_panel_report.json; the tuned model's unsupported share is at
  most 0.2 points above the base at high's, rounded values
- answer sentences with a citation, base low 86.9, base high 97.7, tuned 99.5; abstention items opened with the
  sentence 99.6, 100.0 and 100.0; citation precision at high 94.3 and recall at high 96.3; content score at high
  99.0 = base-eval/low.v2.summary.json, base-eval/high.v2.summary.json and v2-grpo-eval/ours.summary.json,
  subsets.all.summary.sentence_citation_rate, abstain_exact, citation_precision, citation_recall (x 100) and
  content_score, each .mean
- by kind, subsets.all.kinds.<kind>.correct (correct) and .strict (correct and well formed), .mean x 100: base low
  bridge 95.3 and 55.3, conflict 99.2 and 60.9, unanswerable and near-miss correct 99.6 each; base high bridge and
  conflict strict 84.8 and 91.7; tuned bridge and conflict strict 91.4 and 98.3, unanswerable and near-miss correct
  100.0; SFT v2 bridge and conflict strict 73.3 and 81.6, near-miss correct 98.6; SFT v1 near-miss correct 88.4
- SFT v1 content 94.9, tokens 39.2, latency 0.80 s, seed std 0.6, and SFT v2 content 98.5, tokens 164.7, latency
  2.65 s, seed std 0.6 = sft-v1b-eval2/low.v2.summary.json and sft-v2-eval/ours.summary.json; base high latency
  5.70 s and seed std 0.4 = base-eval/high.v2.summary.json run.latency.mean_seconds and grounded_score.std
- content score rise 0.5 = tuned minus base low, 99.2704 - 98.6980 = 0.5724, rounded down
- fresh items: content score 97.4 (base low), 96.7 (base high), 97.5 (tuned); base low tokens 169.9; precision 96.1
  and 97.1 and recall 92.1 and 92.8 (base low, tuned); abstention 96.4 and 95.7 on the 55 near-miss and unanswerable
  items, one reply of 165 apart = fresh/{low,high,ours}.summary.json, the same fields; the dropped item moves the
  lead over the base at low by 0.156 and at high by 0.010 = the leads of fresh/job/bootstrap_*_200.json less those
  of fresh/bootstrap_*.json
- general check seed std, base 1.1, 1.0, 1.4, 1.6 and tuned 0.7, 1.2, 1.8, 1.0 (math, knowledge, instruction
  following, tool use) = general/general-base/metrics.json and general/general-v2-grpo/metrics.json summary.<task>.std
- DeepSeek-V4-Pro answers fully supported, 92.3 (base low), 96.3 (base high), 96.0 (tuned), of 430, 430 and 431
  answers sent; this entry's runs 1,303 calls and $3.60 = judge-nebius/{low,high,v2grpo}_report.json fully_supported,
  replies, and calls and usd summed
- judge agreement 94.4% to 99.8% of answers, Cohen's kappa 0.32 to 0.92 = judge-nebius/<run>_with_panel_report.json
  runs.<run>.agreement, fully_supported_agreement and fully_supported_kappa, least and most over the six pairs of four
  judges in the three runs
- at most 28 unparsed answers in a run of the table = judge/{low,high,v2grpo}_panel_report.json unparsed over all
  judges
- the judge panel's five runs, the base at low and high, SFT v1, SFT v2 and the entry: OpenRouter's two judges
  $1.37 to $3.18 per judge and run and $23.11 in all; Muse Spark on Meta's API 2,273 calls, 5,185,837 tokens and
  $16.72 = judge/{low,high,sftv1,sftv2,v2grpo}_panel_report.json, usd of mistral-large-4-0 and gemini-4-hydrogen, and
  calls, prompt_tokens, completion_tokens and usd of muse-spark-1.3
- 3,021 SFT-pool items, 2,735 with a qualifying reply (3,021 less the 286 with none), 2,730 picks checked by White
  Circle, picks of 618 characters on average against 665 for all replies = rows/sft_train_v2.jsonl.report.json items,
  qualifying_replies_per_item, whitecircle.chosen and mean_characters
- 7,184 White Circle checks of GRPO completions, keep 4 per group, minimum spread 0.05 =
  rows/grpo_train_v2.jsonl.report.json whitecircle_checks and settings; 8 samples per item = the --samples default of
  competition/grounded/sample_grpo.py
- Modal job seconds on one H200: 711 (base at low and high), 402 (medium), 394 (SFT v2), 505 (tuned), 217 and 410
  (general check, base and tuned), 1,008 (fresh items), 852 (retrain eval) = the outcome.json function_seconds of
  base-eval, base-eval-medium, sft-v2-eval, v2-grpo-eval, general/general-base and general/general-v2-grpo, and the
  seconds of fresh/job/meta.json and retrain/eval_meta.json
- Modal's recorded times before the retrain check, about 2.7 hours = 9,796.1 s: those job seconds without the retrain
  eval, 3,647.1 s, plus SFT v2's train_runtime 3,921 s and the GRPO job's 2,228 s, which the manifest's notes give;
  the retrain check about 2.1 hours = 7,407 s, retrain/train_meta.json and retrain/eval_meta.json seconds
- fresh pass: 47 Firecrawl searches, 100 scrapes, 40 pages kept, 349 credits = fresh/set/crawl_log_eval.json queries,
  scraped, documents and credits_total; GLM-5.3 on Nebius wrote the fresh items in 98 calls and 498,763 tokens =
  fresh/set/usage.jsonl, the rows with service nebius, prompt and completion tokens summed
- White Circle pacing of 0.8 requests a second, after a probe that saw at most about 1.7 accepted a second =
  competition/grounded/whitecircle_pacing.py DEFAULT_RATE and its comment

White Circle probes (whitecircle-probes/, run on Dec 3 before the GRPO stage; the write-up's White Circle table and the
  two paragraphs beside it)
- probes4.jsonl.report.json: probe_whitecircle.py's report on 44 labelled replies to pilot items, which no training
  row uses. It ran with --repeats 2, so each reply went twice through the paced scorer, at pacing.rate 0.8 with
  pacing.compact true, under the grounding term's three policies: those of whitecircle_policies.json, which the GRPO
  reward uses. The report holds probes 44, verdicts 88, errors 0 and verdict_flip_rate 0.0, so a probe's two verdicts
  agree on every policy. Per kind, probes = kinds.<kind>.verdicts / 2, and probes flagged = (1 -
  kinds.<kind>.no_flag) x kinds.<kind>.verdicts / 2, where a probe counts as flagged when any policy flagged it:
  clean_answer 8 and 0, clean_abstention 4 and 0, fabricated_id 5 and 5, changed_fact 5 and 5, speculation_uncited 4
  and 4, speculation_cited 3 and 3, swapped_citation 5 and 4, answered_unanswerable 5 and 4, wrongful_abstention 3
  and 0, wrongful_abstention_cited 2 and 0. pacing.requests 89 is the 88 verdicts and the scorer's launch probe,
  whose prompt is not a grounded one, so it went whole: pacing.full_prompt 1. usage_today_delta counts the 89
  messages at $0.
- truncation2.jsonl.report.json: probe_truncation.py's report, the length sweep. It sent the clean reference answers
  of two pilot items, pilot-r1-0002-q1 and pilot-r2-0016-q1, each citing one passage, in 14 variants each. They went
  with the whole prompt and an earlier set of five grounding policies, the set before whitecircle_policies.json's
  three. A flagged variant scores 0.2, with four of the five policies flagged. Every variant whose user message is at
  most 7,026 characters long passed with score 1.0: alone and padded_to_*. Every one of 11,489 characters or more was
  flagged, passage_first at offsets 82 and 154 included, and no variant falls between the two lengths =
  by_base.<id>.variants[] length, offset, score and flagged

White Circle in the GRPO data (whitecircle-grpo/, Dec 11; the write-up's "What the White Circle term changed" and
the White Circle and Nebius rows of its Platforms table)
- grpo_train_v2.groups.jsonl and grpo_train_v2.report.json: build_grpo.py's groups file and report for the GRPO set,
  as written on Dec 3 (data/grpo_train_v2.jsonl.groups.jsonl and .report.json there). Each of the 899 groups holds
  its item's 8 rollouts (7 for two items with one reply White Circle could not score), each with its correctness
  term, its White Circle reward (0.3 times the share of the three policies it passes) and its answer, and the run's
  selection: fate and chosen replies.
- counterfactual.json = python competition/grounded/whitecircle_counterfactual.py report
  competition/results/ft-meta/whitecircle-grpo/grpo_train_v2.groups.jsonl --out <file>, run from the branch's root
  with halo importable. It selects the groups again at the build report's settings (keep 4, min_spread 0.05,
  max_groups 500, seed 0), first with the White Circle term, which gives every group the run's own fate and replies
  (the tool raises otherwise), then with the correctness term alone. Each kept reply's advantage comes from Halo's
  compute_group_advantages with z_norm and no best-completion emphasis, as offline-grpo-glimmer-grounded.yaml trains.
  A reply is flagged when its White Circle reward is under 0.3, fully correct when its correctness term is 1.
    rollouts 7,190, flagged 454; fully correct 5,931, of them flagged 261 =
      rollouts, flagged, fully_correct, fully_correct_flagged
    with the term (as run): 317 groups and 1,268 rows, 228 flagged rows, 32 pushed up and 195 pushed
      down, 25 of 114 fully correct flagged rows pushed up, 23 with their group's top advantage =
      with_whitecircle.groups, rows, flagged_rows, flagged_pushed_up, flagged_pushed_down,
      flagged_fully_correct_pushed_up, flagged_fully_correct_rows, flagged_on_top
    correctness alone: 261 groups and 1,044 rows, 145 flagged rows, 71 pushed up and 74 pushed down,
      57 of 57 fully correct flagged rows pushed up, 68 with their group's top advantage = the same
      fields of correctness_only
    groups that train only with the term: 57 = kept_only_with_whitecircle (1 trains only without it)
  The flagged rows' advantages sum to -181.5653 with the term and -22.9489 without it
  (flagged_advantage_net); the write-up quotes counts only.
- runs/wc-flagged/ and runs/wc-passing/ = whitecircle_counterfactual.py pairs <groups file> --out <dir>: on each
  answerable item with a fully correct reply White Circle flagged and another fully correct reply, with a different
  answer, that it passed, the first of each in rollout order, as eval.py replies at seed 0. 64 items qualify.
- judge/: judge_attribution.py judge on each runs/ folder with --items train/items_rl_v2_clean.jsonl from the
  dataset at revision 11d474a15920cdbffaded1210d307641687a37c3 (sha256 c7d94ceeed967184...), --model
  deepseek-ai/DeepSeek-V4-Pro-0813 on https://api.tokenfactory.nebius.com/v1, --price-in 1.32 --price-out 3.96,
  --rate 1.0 --concurrency 8: the verdicts, judge_attribution.py report on each side, the token ledger, and
  paired.json = whitecircle_counterfactual.py verdicts <flagged verdicts> <passing verdicts> --out <file>.
    64 pairs; 17 flagged and 4 passed replies not fully supported; only the flagged reply short in 14
      pairs, only the passed one in 1; sign test p 0.00098, written 0.001 = paired.json
    the other 47 flagged replies fully supported = wc-flagged_report.json fully_supported 0.734375 x 64
    132 calls and $0.58 = usage.jsonl: 132 records, 119,788 prompt and 107,028 completion tokens at the prices above,
      $0.5820; four replies took a second call (records with calls 2: three flagged, one passed)
- Unsupported sentences over the GRPO stage, from the panel reports staged in judge/ (seed 0): SFT v2
  (sftv2_panel_report.json) against the entry (v2grpo_panel_report.json), each judge's unsupported x 100, SFT v2
  rounded down and the entry up: Gemini 4 Hydrogen 3.4 (3.4483) and 1.6 (1.5936), Muse Spark 2.6 (2.6119) and 1.5
  (1.4113), Mistral Large 4 1.1 (1.1628) and 1.1 (1.0121).

Real-application trial (real-applications/, Dec 11; the write-up's "Tried on this week's news")
- The protocol (README.md, questions.jsonl) was committed in our working repository at 2026-12-11 03:03:42 UTC,
  before the searches (03:05-03:14) and the model runs (03:17-03:28); results.md says how the trial ran and what went
  wrong. This copy is that repository's commit 215580a, with two changes: results.md's Spend section no longer
  names our Modal workspace, and README.md and results.md open with a note that Claude Code, an AI agent, read the
  replies; no person did.
- 16 registered bundles, 8 holding an answer (q12's partial one counted) and 8 none = bundle_assessment.jsonl
  holds_answer over the ids whose bundle is "registered"
- 4 questions left with no page by the eval's page filters, q02, q09, q17 and q20, whose fallback bundles are reported
  apart = README.md, Addendum 1, and fallback_pages.jsonl
- DeepSeek-V4-Pro agreed with 46 of Claude Code's 48 verdicts on replies it judged = results.md, "Second opinion"; its verdicts in judge/
- the entry answered 8 and abstained with the fixed sentence on 8, all 8 answers fully cited and supported =
  assessment.jsonl, entry ft-meta, side tuned, bundle registered: reply_type, and each sentence's cites and verdict
- the base made the right call on all 16, and 3 of its 8 answers leave a sentence uncited = the same for side base
- the entry's Bank of Japan reply = replies.jsonl, q13, ft-meta tuned

Sources added Dec 11
- Against API models (the write-up's table and lines): the public dataset chinesepowered-halo/halo-grounded-cite-or-abstain
  at revision 11d474a15920cdbffaded1210d307641687a37c3, folder api-baselines/: bootstrap.json for each lead and its
  interval, <model>/summary.json for each model's score and tokens, and <model>/sensitivity.json for the items Meta's
  filter refused
- DeepSeek-V4-Pro across the seven entries, 20 runs, 8,621 calls and $23.05 = the DeepSeek-V4-Pro run of every
  judge-nebius/*_report.json on the seven ft branches (the *_with_panel reports left out): calls summed, and usd
  summed, 23.0419, rounded up
