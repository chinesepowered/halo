competition/results/ft-gemma/README.txt

Where each number of competition/submission.yaml comes from. Paths are relative to this folder. Every eval score is
  on eval_items_v2.jsonl (581 items, sha256 83c309803d66dd6a...), the mean over sampling seeds 0, 1 and 2, with
  thinking on at low effort unless a run says otherwise.

Scorer: every grounded number is the runs' saved replies rescored on CPU with competition/grounded at 5713b61, whose
  scorer counts an abstention as well formed only when its optional second sentence cites a passage the documents
  hold, as the prompt asks. Each <step>.report.log and <step>.summary.json is eval_report.py over the run directory,
  as hfjobs_eval.py's report step runs it on the standard and hard items; each metrics.json holds scoring.py
  --replies' per_seed, summary and items over the run's replies, with the run block the job wrote (the zero-adapter
  check's on the 60 items it answered); each bootstrap report is paired_bootstrap.py over the two runs' replies. Run
  with the scorer before 5713b61, eval_report.py reproduces each job's own report byte for byte. The general checks
  do not use that rule and are as the jobs wrote them. The row builders' reports in rows/ describe the rows as they
  were built, under the scorer before 5713b61; Not staged, at the end, gives the rows under the current scorer.

Rounding (AGENTS.md: never round a result in the participant's favour): every trained run rounds as the entry does,
  the variants and the first answer-only run included: higher-is-better down, output tokens and latency up; a base
  run rounds against the trained run too (higher-is-better up, tokens and latency down); in the general check,
  where shorter replies would show a model that stopped reasoning, output tokens round away from the other side; a
  bootstrap difference and its bounds round against the trained run (a score difference down, a token difference
  up, toward fewer tokens saved), and the entry job's base, a baseline, rounds its difference from the earlier base
  run up. Float noise below 1e-9 is cleared before rounding.

Folders
- gemma4-eval-answers/: the entry's job on Modal: the base model with thinking on (base.*, base/metrics.json), the
  headline baseline; the base with thinking off (nothink.*, nothink/metrics.json); the entry (tuned.*,
  tuned/metrics.json, and its replies at seeds 0-2, tuned/replies_seed<N>.jsonl, the trace of the thought-channel
  count); meta.json (step seconds).
- gemma4-eval-reasoned/: the median-pick variant that keeps the reasoning, beside its own base run: same layout.
- gemma4-eval-shortest/: the shortest-pick variant that keeps the reasoning, beside its own base run: same layout.
- gemma4-tuned/: the first answer-only run, without replay rows, scored on HuggingFace Jobs: report, summary,
  metrics.json, meta.json.
- partner-base-gemma4/: the first base eval, on HuggingFace Jobs under Halo's own template, the baseline of the
  first answer-only run: report, summary, metrics.json, meta.json.
- gemma4-zero-check/: 60 items at seed 0, the base against an all-zero adapter, on HuggingFace Jobs: reports,
  summaries, metrics.json, both runs' replies (the only trace of the 60-of-60 count) and compare_replies.py's output.
- general/: general checks, each the base and a trained run in one job, thinking on: gemma4-general-answers (the
  entry), gemma4-general-reasoned (median pick), gemma4-general-shortest (shortest pick) and gemma4-general (the
  first answer-only run), each with both sides' metrics.json, general_check.py compare's output and meta.json.
- bootstrap/: paired_bootstrap.py reports: 581 items in 165 bundles, 10,000 draws, seed 0, seeds 0-2 per side.
- rows/: up to 10 rows of each grounded kind and each replay stratum, verbatim and drawn with seed 0, from the
  entry's 3,847 rows the dataset publishes as gemma4_sft, with an index of each row's line in the full file, its
  item or replay-prompt id and kind; the samplers' reports (rollouts.jsonl for the entry and both variants,
  rollouts_answers_only.jsonl for the first answer-only run, replay_sft.jsonl), and the builders' reports of the
  entry's rows and mix, both variants' rows and mixes and the first answer-only run's rows.
- judge-nebius/: DeepSeek-V4-Pro on Nebius Token Factory judging seed 0's answers to answerable items (judge_attribution.py): per run its verdicts, log and report.
- fresh/: the fresh-items check, 199 items written after training from 39 pages of Dec 3-4, 2026 (sha256
  5289f9d443b02218...; the dataset publishes the file as fresh/fresh_items_dec3-4.jsonl, config fresh_eval). One Modal
  job on one H200 ran base, tuned on 200 items with the headline flags; job/ keeps its meta.json, eval logs,
  eval_report.py output and 200-item bootstraps as the job and the first check wrote them. The files at the top
  rescore the saved replies on CPU without the dropped item (hard_eval-0033-q4, a conflict item whose fact, the 2026
  Formula 1 champion, a training item teaches): <step>.summary.json and <step>.report.log with eval_report.py,
  bootstrap_*.json with paired_bootstrap.py (199 items in 86 bundles, 10,000 draws, seed 0, seeds 0-2 per side).
  overlap_check.json is check_overlap.py's report on the 199 items against every training and eval file
  (set/overlap_inputs.txt lists them); set/ holds the crawl log, the split and verification reports, the set's report
  and the generation's usage ledger.

result.baseline and result.value
- result.baseline 476.6: point [2] below.
- result.value 37.6: point [2] below.

result.points (manifest value = unrounded source value, rounded as stated)
[1] grounded score, thinking on at low effort as the eval runs Gemma 4 by default (paired bundle bootstrap -0.8, 95%
  interval -2.9 to +1.2: no measured drop)
    baseline 96.1 = gemma4-eval-answers/base.summary.json subsets.all.summary.grounded_score.mean = 96.0939, rounded
      up
    value 95.2 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.grounded_score.mean = 95.2966, rounded
      down
[2] output tokens per reply, thinking on at low effort (lower is better)
    baseline 476.6 = gemma4-eval-answers/base.summary.json subsets.all.summary.mean_output_tokens.mean = 476.6087,
      rounded down
    value 37.6 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 37.5657, rounded
      up
[3] latency per reply in seconds, one request at a time (lower is better)
    baseline 2.04 = gemma4-eval-answers/base/metrics.json run.latency.mean_seconds = 2.0438, rounded down
    value 0.28 = gemma4-eval-answers/tuned/metrics.json run.latency.mean_seconds = 0.2776, rounded up
[4] content score (grounded without the format requirement)
    baseline 96.4 = gemma4-eval-answers/base.summary.json subsets.all.summary.content_score.mean = 96.3975, rounded up
    value 95.5 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.content_score.mean = 95.5618, rounded down
[5] exact abstention on the 147 unanswerable and near-miss items, %
    baseline 94.4 = gemma4-eval-answers/base.summary.json subsets.all.summary.abstain_exact.mean x 100 = 94.3311,
      rounded up
    value 93.1 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 93.1973,
      rounded down
[6] near-miss items (75) correct and well formed, %
    baseline 95.2 = gemma4-eval-answers/base.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 95.1111,
      rounded up
    value 88.4 = gemma4-eval-answers/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 88.4444,
      rounded down
[7] unanswerable items (72) correct and well formed, %
    baseline 92.6 = gemma4-eval-answers/base.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 92.5926,
      rounded up
    value 97.2 = gemma4-eval-answers/tuned.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 97.2222,
      rounded down
[8] single items (278) correct and well formed, %
    baseline 99.0 = gemma4-eval-answers/base.summary.json subsets.all.kinds.single.strict.mean x 100 = 98.9209,
      rounded up
    value 98.9 = gemma4-eval-answers/tuned.summary.json subsets.all.kinds.single.strict.mean x 100 = 98.9209, rounded
      down
[9] multi items (81) correct and well formed, %
    baseline 98.4 = gemma4-eval-answers/base.summary.json subsets.all.kinds.multi.strict.mean x 100 = 98.3539, rounded
      up
    value 94.6 = gemma4-eval-answers/tuned.summary.json subsets.all.kinds.multi.strict.mean x 100 = 94.6502, rounded
      down
[10] bridge items (35) correct and well formed, %
    baseline 93.4 = gemma4-eval-answers/base.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 93.3333,
      rounded up
    value 97.1 = gemma4-eval-answers/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 97.1429, rounded
      down
[11] conflict items (40) correct and well formed, %
    baseline 98.4 = gemma4-eval-answers/base.summary.json subsets.all.kinds.conflict.strict.mean x 100 = 98.3333,
      rounded up
    value 97.5 = gemma4-eval-answers/tuned.summary.json subsets.all.kinds.conflict.strict.mean x 100 = 97.5000,
      rounded down
[12] citation precision, %
    baseline 96.0 = gemma4-eval-answers/base.summary.json subsets.all.summary.citation_precision.mean x 100 = 95.9710,
      rounded up
    value 97.8 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.citation_precision.mean x 100 = 97.8766,
      rounded down
[13] citation recall, %
    baseline 91.9 = gemma4-eval-answers/base.summary.json subsets.all.summary.citation_recall.mean x 100 = 91.8587,
      rounded up
    value 93.1 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.citation_recall.mean x 100 = 93.1260,
      rounded down
[14] format compliance, %
    baseline 99.7 = gemma4-eval-answers/base.summary.json subsets.all.summary.format_ok.mean x 100 = 99.6558, rounded
      up
    value 99.4 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.format_ok.mean x 100 = 99.4263, rounded
      down
[15] grounded score, baseline the base with thinking off (enable_thinking false; bootstrap +30.0, 95% interval +26.2
  to +33.8)
    baseline 65.3 = gemma4-eval-answers/nothink.summary.json subsets.all.summary.grounded_score.mean = 65.2037,
      rounded up
    value 95.2 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.grounded_score.mean = 95.2966, rounded
      down
[16] output tokens per reply, baseline the base with thinking off (lower is better)
    baseline 41.9 = gemma4-eval-answers/nothink.summary.json subsets.all.summary.mean_output_tokens.mean = 41.9994,
      rounded down
    value 37.6 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 37.5657, rounded
      up
[17] latency per reply in seconds, baseline the base with thinking off (lower is better; slower with the adapter)
    baseline 0.25 = gemma4-eval-answers/nothink/metrics.json run.latency.mean_seconds = 0.2572, rounded down
    value 0.28 = gemma4-eval-answers/tuned/metrics.json run.latency.mean_seconds = 0.2776, rounded up
[18] exact abstention, baseline the base with thinking off, %
    baseline 33.8 = gemma4-eval-answers/nothink.summary.json subsets.all.summary.abstain_exact.mean x 100 = 33.7868,
      rounded up
    value 93.1 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 93.1973,
      rounded down
[19] near-miss items correct and well formed, baseline the base with thinking off, %
    baseline 19.6 = gemma4-eval-answers/nothink.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 19.5556,
      rounded up
    value 88.4 = gemma4-eval-answers/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 88.4444,
      rounded down
[20] general check, math (GSM8K, 150 items), thinking on, %
    baseline 92.3 = general/gemma4-general-answers/base/metrics.json summary.math.mean x 100 = 92.2222, rounded up
    value 91.7 = general/gemma4-general-answers/tuned/metrics.json summary.math.mean x 100 = 91.7778, rounded down
[21] general check, knowledge (MMLU, 200 items), thinking on, %
    baseline 86.4 = general/gemma4-general-answers/base/metrics.json summary.knowledge.mean x 100 = 86.3333, rounded
      up
    value 84.8 = general/gemma4-general-answers/tuned/metrics.json summary.knowledge.mean x 100 = 84.8333, rounded
      down
[22] general check, instruction following (IFEval, 120 items), thinking on, %
    baseline 86.7 = general/gemma4-general-answers/base/metrics.json summary.instruction_following.mean x 100 =
      86.6667, rounded up
    value 85.2 = general/gemma4-general-answers/tuned/metrics.json summary.instruction_following.mean x 100 = 85.2778,
      rounded down
[23] general check, tool use (BFCL simple, 60 items), thinking on, %
    baseline 93.9 = general/gemma4-general-answers/base/metrics.json summary.tool_use.mean x 100 = 93.8889, rounded up
    value 95.0 = general/gemma4-general-answers/tuned/metrics.json summary.tool_use.mean x 100 = 95.0000, rounded down
[24] general check, output tokens per reply, thinking on
    baseline 1109.6 = general/gemma4-general-answers/base/metrics.json summary.mean_output_tokens.mean (away from the
      other side) = 1109.5805, rounded up
    value 1072.0 = general/gemma4-general-answers/tuned/metrics.json summary.mean_output_tokens.mean (away from the
      other side) = 1072.0610, rounded down
[25] ablation, median pick with its reasoning kept (the same picks and replay rows, reasoning in the rows): grounded
  score
    baseline 96.1 = gemma4-eval-reasoned/base.summary.json subsets.all.summary.grounded_score.mean = 96.0555, rounded
      up
    value 96.3 = gemma4-eval-reasoned/tuned.summary.json subsets.all.summary.grounded_score.mean = 96.3957, rounded
      down
[26] ablation, median pick: output tokens per reply (lower is better)
    baseline 472.7 = gemma4-eval-reasoned/base.summary.json subsets.all.summary.mean_output_tokens.mean = 472.7269,
      rounded down
    value 445.0 = gemma4-eval-reasoned/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 444.9329,
      rounded up
[27] ablation, median pick: near-miss items correct and well formed, %
    baseline 93.4 = gemma4-eval-reasoned/base.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 93.3333,
      rounded up
    value 95.1 = gemma4-eval-reasoned/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 95.1111,
      rounded down
[28] ablation, median pick: latency per reply in seconds (lower is better; slower with the adapter)
    baseline 2.04 = gemma4-eval-reasoned/base/metrics.json run.latency.mean_seconds = 2.0434, rounded down
    value 2.63 = gemma4-eval-reasoned/tuned/metrics.json run.latency.mean_seconds = 2.6243, rounded up
[29] ablation, median pick: general check math, %
    baseline 92.3 = general/gemma4-general-reasoned/base/metrics.json summary.math.mean x 100 = 92.2222, rounded up
    value 91.7 = general/gemma4-general-reasoned/tuned/metrics.json summary.math.mean x 100 = 91.7778, rounded down
[30] ablation, median pick: general check knowledge, %
    baseline 86.4 = general/gemma4-general-reasoned/base/metrics.json summary.knowledge.mean x 100 = 86.3333, rounded
      up
    value 85.8 = general/gemma4-general-reasoned/tuned/metrics.json summary.knowledge.mean x 100 = 85.8333, rounded
      down
[31] ablation, median pick: general check instruction following, %
    baseline 86.7 = general/gemma4-general-reasoned/base/metrics.json summary.instruction_following.mean x 100 =
      86.6667, rounded up
    value 87.5 = general/gemma4-general-reasoned/tuned/metrics.json summary.instruction_following.mean x 100 =
      87.5000, rounded down
[32] ablation, median pick: general check tool use, %
    baseline 93.9 = general/gemma4-general-reasoned/base/metrics.json summary.tool_use.mean x 100 = 93.8889, rounded
      up
    value 94.4 = general/gemma4-general-reasoned/tuned/metrics.json summary.tool_use.mean x 100 = 94.4444, rounded
      down
[33] ablation, median pick: general check output tokens per reply
    baseline 1109.6 = general/gemma4-general-reasoned/base/metrics.json summary.mean_output_tokens.mean (away from the
      other side) = 1109.5805, rounded up
    value 1092.5 = general/gemma4-general-reasoned/tuned/metrics.json summary.mean_output_tokens.mean (away from the
      other side) = 1092.5579, rounded down
[34] ablation, shortest pick with its reasoning kept (each item's shortest qualifying reply, the same replay rows):
  grounded score
    baseline 96.1 = gemma4-eval-shortest/base.summary.json subsets.all.summary.grounded_score.mean = 96.0555, rounded
      up
    value 95.9 = gemma4-eval-shortest/tuned.summary.json subsets.all.summary.grounded_score.mean = 95.9037, rounded
      down
[35] ablation, shortest pick: output tokens per reply (lower is better)
    baseline 472.7 = gemma4-eval-shortest/base.summary.json subsets.all.summary.mean_output_tokens.mean = 472.7269,
      rounded down
    value 400.0 = gemma4-eval-shortest/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 399.9753,
      rounded up
[36] ablation, shortest pick: near-miss items correct and well formed, %
    baseline 93.4 = gemma4-eval-shortest/base.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 93.3333,
      rounded up
    value 95.1 = gemma4-eval-shortest/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 95.1111,
      rounded down
[37] ablation, shortest pick: latency per reply in seconds (lower is better; slower with the adapter)
    baseline 2.04 = gemma4-eval-shortest/base/metrics.json run.latency.mean_seconds = 2.0449, rounded down
    value 2.31 = gemma4-eval-shortest/tuned/metrics.json run.latency.mean_seconds = 2.3039, rounded up
[38] ablation, shortest pick: general check math, %
    baseline 92.3 = general/gemma4-general-shortest/base/metrics.json summary.math.mean x 100 = 92.2222, rounded up
    value 91.7 = general/gemma4-general-shortest/tuned/metrics.json summary.math.mean x 100 = 91.7778, rounded down
[39] ablation, shortest pick: general check knowledge, %
    baseline 86.0 = general/gemma4-general-shortest/base/metrics.json summary.knowledge.mean x 100 = 86.0000, rounded
      up
    value 85.8 = general/gemma4-general-shortest/tuned/metrics.json summary.knowledge.mean x 100 = 85.8333, rounded
      down
[40] ablation, shortest pick: general check instruction following, %
    baseline 85.9 = general/gemma4-general-shortest/base/metrics.json summary.instruction_following.mean x 100 =
      85.8333, rounded up
    value 86.9 = general/gemma4-general-shortest/tuned/metrics.json summary.instruction_following.mean x 100 =
      86.9444, rounded down
[41] ablation, shortest pick: general check tool use, %
    baseline 93.9 = general/gemma4-general-shortest/base/metrics.json summary.tool_use.mean x 100 = 93.8889, rounded
      up
    value 95.0 = general/gemma4-general-shortest/tuned/metrics.json summary.tool_use.mean x 100 = 95.0000, rounded
      down
[42] ablation, shortest pick: general check output tokens per reply
    baseline 1123.6 = general/gemma4-general-shortest/base/metrics.json summary.mean_output_tokens.mean (away from the
      other side) = 1123.5075, rounded up
    value 1072.7 = general/gemma4-general-shortest/tuned/metrics.json summary.mean_output_tokens.mean (away from the
      other side) = 1072.7119, rounded down
[43] ablation, the first answer-only run (2,707 answer-only rows from an earlier sampling, no replay rows): grounded
  score, baseline the first base run
    baseline 96.2 = partner-base-gemma4/default.summary.json subsets.all.summary.grounded_score.mean = 96.1323,
      rounded up
    value 94.2 = gemma4-tuned/tuned.summary.json subsets.all.summary.grounded_score.mean = 94.2012, rounded down
[44] ablation, first answer-only run: output tokens per reply (lower is better)
    baseline 476.1 = partner-base-gemma4/default.summary.json subsets.all.summary.mean_output_tokens.mean = 476.1434,
      rounded down
    value 37.7 = gemma4-tuned/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 37.6219, rounded up
[45] ablation, first answer-only run: near-miss items correct and well formed, %
    baseline 94.3 = partner-base-gemma4/default.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 94.2222,
      rounded up
    value 85.7 = gemma4-tuned/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 85.7778, rounded down
[46] ablation, first answer-only run: general check math, %
    baseline 92.0 = general/gemma4-general/base/metrics.json summary.math.mean x 100 = 92.0000, rounded up
    value 94.0 = general/gemma4-general/tuned/metrics.json summary.math.mean x 100 = 94.0000, rounded down
[47] ablation, first answer-only run: general check knowledge, %
    baseline 85.7 = general/gemma4-general/base/metrics.json summary.knowledge.mean x 100 = 85.6667, rounded up
    value 83.6 = general/gemma4-general/tuned/metrics.json summary.knowledge.mean x 100 = 83.6667, rounded down
[48] ablation, first answer-only run: general check instruction following, % (clear drop)
    baseline 87.0 = general/gemma4-general/base/metrics.json summary.instruction_following.mean x 100 = 86.9444,
      rounded up
    value 66.9 = general/gemma4-general/tuned/metrics.json summary.instruction_following.mean x 100 = 66.9444, rounded
      down
[49] ablation, first answer-only run: general check tool use, %
    baseline 93.9 = general/gemma4-general/base/metrics.json summary.tool_use.mean x 100 = 93.8889, rounded up
    value 94.4 = general/gemma4-general/tuned/metrics.json summary.tool_use.mean x 100 = 94.4444, rounded down
[50] ablation, first answer-only run: general check output tokens per reply
    baseline 1108.4 = general/gemma4-general/base/metrics.json summary.mean_output_tokens.mean (away from the other
      side) = 1108.3314, rounded up
    value 490.4 = general/gemma4-general/tuned/metrics.json summary.mean_output_tokens.mean (away from the other side)
      = 490.4950, rounded down
[51] fresh items (199, documents of Dec 3-4): grounded score, thinking on at low effort
    baseline 96.6 = fresh/base.summary.json subsets.all.summary.grounded_score.mean = 96.5067, rounded up
    value 96.5 = fresh/tuned.summary.json subsets.all.summary.grounded_score.mean = 96.5341, rounded down
[52] fresh items: output tokens per reply, thinking on at low effort (lower is better)
    baseline 474.5 = fresh/base.summary.json subsets.all.summary.mean_output_tokens.mean = 474.5762, rounded down
    value 37.0 = fresh/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 36.9698, rounded up

[53] attribution judge, DeepSeek-V4-Pro on Nebius: % of judged sentences unsupported by their cited passages, seed 0, baseline the base with thinking on (lower is better)
    baseline 1.0 = judge-nebius/base-think-on_report.json runs.base/gemma-4-26B-A4B-it.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 1.0504, rounded down
    value 1.3 = judge-nebius/entry-answers_report.json runs.tuned/adapter.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 1.2903, rounded up

Numbers in notes and elsewhere with a staged source
- offline GRPO attempt (Limits), run 1 against the entry rerun in the same job, grounded score: +0.5, -0.3, +1.4 =
  grpo-attempt/r1-bootstrap_shipped_vs_grpo.json metrics.grounded_score.difference and difference_ci = 0.5596,
  -0.2385, 1.4948, each rounded down
- offline GRPO attempt, run 1: wrongful abstentions on the 1,302 answerable replies, 11 and 22 =
  grpo-attempt/r1-eval-shipped.summary.json and r1-eval-grpo.summary.json subsets.all.summary.false_abstain.mean x 1,302
  = 11.0 and 22.0; near-miss 91.5 = r1-eval-grpo.summary.json near_miss strict mean, rounded down
- offline GRPO attempt, run 2 against the entry rerun in the same job, grounded score: -2.3, -4.0, -0.9 =
  grpo-attempt/r2-bootstrap_shipped_vs_grpo.json metrics.grounded_score.difference and difference_ci = -2.2950,
  -3.9147, -0.8813, each rounded down
- bootstrap, entry against the base with thinking on, grounded score: -0.8, -2.9, +1.2 =
  bootstrap/bootstrap_gemma4-base_vs_answers.json metrics.grounded_score.difference and difference_ci = -0.7973,
  -2.8298, 1.2933, each rounded down
- bootstrap, entry against the base with thinking on, output tokens: -439.0, -465.6, -414.1 =
  bootstrap/bootstrap_gemma4-base_vs_answers.json metrics.mean_output_tokens.difference and difference_ci = -439.0430,
  -465.6587, -414.1082, each rounded up
- bootstrap, entry against the base with thinking off, grounded score: +30.0, +26.2, +33.8 =
  bootstrap/bootstrap_gemma4-nothink_vs_answers.json metrics.grounded_score.difference and difference_ci = 30.0929,
  26.2536, 33.8221, each rounded down
- bootstrap, entry against the base with thinking off, output tokens: -4.4, -5.2, -3.6 =
  bootstrap/bootstrap_gemma4-nothink_vs_answers.json metrics.mean_output_tokens.difference and difference_ci =
  -4.4337, -5.2704, -3.6036, each rounded up
- bootstrap, median pick against its base, grounded score: +0.3, -1.1, +1.8 =
  bootstrap/bootstrap_gemma4-base_vs_median.json metrics.grounded_score.difference and difference_ci = 0.3401,
  -1.0878, 1.8949, each rounded down
- bootstrap, median pick against its base, output tokens: -27.7, -38.5, -17.0 =
  bootstrap/bootstrap_gemma4-base_vs_median.json metrics.mean_output_tokens.difference and difference_ci = -27.7940,
  -38.5492, -17.0718, each rounded up
- bootstrap, shortest pick against its base, grounded score: -0.2, -1.6, +1.2 =
  bootstrap/bootstrap_gemma4-base_vs_shortest.json metrics.grounded_score.difference and difference_ci = -0.1518,
  -1.5770, 1.2844, each rounded down
- bootstrap, shortest pick against its base, output tokens: -72.7, -84.1, -61.3 =
  bootstrap/bootstrap_gemma4-base_vs_shortest.json metrics.mean_output_tokens.difference and difference_ci = -72.7516,
  -84.1032, -61.3761, each rounded up
- bootstrap, first answer-only run against the first base run, grounded score: -2.0, -4.0, -0.1 =
  bootstrap/bootstrap_gemma4-first-base_vs_no-replay.json metrics.grounded_score.difference and difference_ci =
  -1.9311, -3.9133, -0.0223, each rounded down
- bootstrap, the entry job's base against the earlier base run, grounded score (a baseline, rounded up):
  +0.0, -0.8, +0.8 = bootstrap/bootstrap_gemma4-first-base_vs_base.json metrics.grounded_score.difference and
    difference_ci = -0.0384, -0.8522, 0.7479, each rounded up
- base run 471 s, thinking-off run 186 s, adapter run 304 s = gemma4-eval-answers/meta.json, steps base, nothink,
  tuned
- seed std 0.7 (base, down) and 0.2 (entry, up); unrounded means 96.0939 and
  95.2966 = gemma4-eval-answers/base.summary.json and tuned.summary.json,
  subsets.all.summary.grounded_score
- replies at the 4,096-token cap: 2 of 1,743 (base), 0 (entry) = gemma4-eval-answers/{base,tuned}/metrics.json
  run.truncated_replies
- the entry opens none of its 1,743 grounded replies with the thought channel, 37.6 tokens on average and 129 at most
  = gemma4-eval-answers/tuned/replies_seed<N>.jsonl, generated (no <|channel>) and output_tokens
- probe decoding 122 tokens per second (entry, down; 122.2998) against 168 (base, up; 167.8709) =
  gemma4-eval-answers/{tuned,base}/metrics.json run.latency.output_tokens_per_second
- 434 answerable and 147 abstention items = gemma4-eval-answers/tuned/metrics.json, items at seed 0, answerable
- general-check deltas with paired SE, the entry (a drop rounds down with its SE down, a gain down with its SE up):
  math -0.5 (0.7; -0.4444, 0.7041), knowledge -1.5 (0.9; -1.5000, 0.9539), instruction following -1.4 (1.4; -1.3889,
  1.4967), tool use +1.1 (0.8; 1.1111, 0.7790), no clear drop = general/gemma4-general-answers/compare.txt and
  {base,tuned}/metrics.json
- median pick: math -0.5 (0.7; -0.4444, 0.7715), knowledge -0.5 (0.9; -0.5000, 0.9296), instruction following +0.8
  (1.6; 0.8333, 1.5512), tool use +0.5 (0.6; 0.5556, 0.5556), no clear drop = general/gemma4-general-reasoned/
- shortest pick: math -0.5 (0.7; -0.4444, 0.7041), knowledge -0.2 (0.8; -0.1667, 0.8353), instruction following
  +1.1 (1.7; 1.1111, 1.6706), tool use +1.1 (0.8; 1.1111, 0.7790), no clear drop = general/gemma4-general-shortest/
- first answer-only run: math +2.0 (1.3; 2.0000, 1.2703), knowledge -2.0 (1.4; -2.0000, 1.4107), instruction
  following -20.0 (3.6; -20.0000, 3.6241), a clear drop, tool use +0.5 (1.0; 0.5556, 0.9677) = general/gemma4-general/
- self-distillation: 12,064 samples (4 per item over 3,016 items, sampling temperature 0.8, top_p 0.95, top_k 64,
  max_tokens 3000, seed 0, thinking on at low), 12,031 kept, all with reasoning (23 cut at 3,000 tokens, 1 unparsed, 9
  over 8,192 tokens); pool 3,021 items; 2,693 rows (single 1,368, unanswerable 370, near-miss 343, conflict 256, multi
  214, bridge 142), no qualifying reply for 322 items = rows/rollouts.jsonl.report.json,
  rows/sft_train_gemma4_answers.jsonl.report.json
- the entry's rows keep the answer alone (with_reasoning 0); the median variant's 2,693 rows and the shortest
  variant's 2,693 keep it (with_reasoning 2,693); chosen replies average 1,508.9 characters with the reasoning
  (median) and 1,286.7 (shortest) = rows/sft_train_gemma4_{answers,reasoned,shortest}.jsonl.report.json
- replay: 1,450 prompts, 1,384 kept, 233 tool calls, all with reasoning (49 cut at 4,096 tokens, 16 not one call, 1
  rendering differently); each mix 3,847 rows, 1,154 replay (30.0%), 193 tool rows; the entry's mix sha256
  74ab5e200653eaaf... = rows/replay_sft.jsonl.report.json, rows/sft_train_gemma4_answers_replay.jsonl.report.json
  (and the variants' _replay reports)
- the first answer-only run: 12,064 samples, 12,042 kept as answers alone, 2,707 rows =
  rows/rollouts_answers_only.jsonl.report.json, rows/sft_train_gemma4_no_replay.jsonl.report.json
- zero adapter: 60 of 60 replies identical = gemma4-zero-check/compare_replies.txt (compare_replies.py over both
  runs' replies_seed0.jsonl)
- clear drops: gemma4-general (the first answer-only run) instruction_following; the entry and both variants none =
  general/<job>/compare.txt
- fresh items, bootstrap lead over the base with thinking on: +0.0, 95% interval -2.2 to 2.1 =
  fresh/bootstrap_base_vs_entry.json metrics.grounded_score.difference 0.0274, difference_ci [-2.1991, 2.1331], each
  rounded down
- fresh items, output tokens per reply, entry minus base: -437.6, 95% interval -483.5 to -394.3 =
  fresh/bootstrap_base_vs_entry.json metrics.mean_output_tokens.difference -437.606, difference_ci [-483.573,
  -394.330], each rounded up
- fresh items, how the set was made: 39 pages = fresh/set/split_report_eval.json documents (40 kept by the crawl,
  fresh/set/crawl_log_eval.json documents, less one that retells an original eval page,
  fresh/set/crawl_filter_report.json); 87% and 82% kept = fresh/set/items_eval.report.json kept_after_checks /
  generated = 180 / 207 = 0.8696 and fresh/set/items_hard_eval.report.json 180 / 219 = 0.8219; the 6,000-token cap =
  make_items.py --max-tokens default, which 3 default-effort calls reached with no reply (fresh/set/usage.jsonl,
  purpose generate:eval, completion_tokens 6000); 200 items run and 199 scored, 86 bundles =
  fresh/set/fresh_items.report.json selected, final; no overlap = fresh/overlap_check.json, every count 0
  (shared_doc_ids, shared_urls, near_duplicates, same_story_pairs, repeated_questions, similar_questions)

Not staged: job and run minutes and dollars (HuggingFace Jobs listing; Modal app start and stop times), the
  weights' commit date and the replay prompts' provenance (Hub and dataset records), the template fix's render-back
  counts (grpo_rollouts.check_replies over the first base eval's replies: 0 of 1,743 under Halo's template, 1,741
  under the copy) and the prompt-identity check (every eval, pool, general and replay prompt rendered and tokenized
  under both templates with the release tokenizer), the share of qualifying samples (10,224 of 12,031 when the rows
  were built and 10,214 under the scorer at 5713b61, and by kind 95.3% single, 41.4% multi, 56.2% bridge, 86.7%
  conflict, 97.1% unanswerable, 94.7% near-miss: build_rft.py's qualifies over the 73 MB rollouts), the 1 pick of
  2,693 that fails the current scorer, an abstention whose second sentence cites nothing (the chosen replies), the
  entry's mean answer length of 137.9 characters (the rows), and the reasoning counts on the general check (1,557 of
  the entry's 1,590 replies and 1,579 of the base's: the general jobs' replies).

GRPO pass 3 (the entry, run gemma4-grpo-r3, rank-96 fold on top of the SFT adapter gemma4-sft-answers)
- Folders:
  - gemma4-grpo-r3-eval/: same-job Modal H200 eval of shipped SFT (shipped.*) and GRPO pass 3 (grpo.*) on eval_items_v2.jsonl (581 items, seeds 0, 1 and 2, thinking on at low effort, temperature 1.0, top_p 0.95, top_k 64, --latency-probe 20).
  - fresh/job-grpo-r3/: same-job Modal H200 eval of shipped SFT (shipped.*) and GRPO pass 3 (grpo.*) on fresh_items_dec3-4.jsonl (199 items, seeds 0-2).
  - general/gemma4-grpo-r3-general/: same-job Modal H200 general check of base and GRPO pass 3 on 530 items (compare.txt from general_check.py compare).
  - train/gemma4-grpo-r3/: meta.json (634 s total: merge 60 s, train 569 s, fold 3 s), adapter_config.json (rank 96, alpha 96), trainer_state.json (26 steps, 1 epoch).
  - rows/gemma_r3.jsonl.report.json: 214 kept groups (856 rows; trap 74, guard 60, answer 50, form 17, bridge 13; guard capped at 60) from pooled rollouts on gemma4-sft-answers at eval settings; published as gemma_grpo (sha256 022c1e95a7b9015e...).
  - bootstrap/gemma_r3_vs_shipped-samejob.json: main 95.6752 vs 94.8778 (+0.7973, 95% CI [+0.1656, +1.5030]); tokens 37.3907 vs 37.5909 (-0.2002, CI [-0.3910, +0.0040]).
  - bootstrap/gemma_r3_fresh_vs_shipped-samejob.json: fresh 96.8813 vs 96.1153 (+0.7660, 95% CI [+0.0955, +1.5542]); tokens 36.2161 vs 36.6918 (-0.4757, CI [-0.8898, -0.0680]).
  - grpo-attempt/: earlier GRPO tries kept in full: r1 (95.78 vs 95.22, +0.56, CI [-0.24, +1.49], did not clear 0) and r2 (92.51 vs 94.80, -2.30, over-trained 61 steps and dropped near-miss to 80.4%).
- Honest rounding for GRPO pass 3 (against trained model):
  - Main grounded score: 95.6 (95.6752 down) vs SFT same-job 94.9 (94.8778 up); bootstrap +0.7 (+0.1 to +1.5).
  - Main output tokens: 37.4 (37.3907 up) vs SFT same-job 37.5 (37.5909 down) and base 476.6 (476.6087 down).
  - Main latency: 0.30 s (0.2942 up) vs SFT same-job 0.27 s (0.2773 down) and base 2.04 s.
  - Main near-miss strict: 89.7% (89.7778 down) vs SFT same-job 88.5% (88.4444 up); bridge strict 97.1% vs 95.3%; unanswerable strict 97.2% vs 96.3%; wrongful abstention 0.7% vs 0.9%.
  - Fresh grounded score: 96.8 (96.8813 down) vs SFT same-job 96.2 (96.1153 up); bootstrap +0.7 (+0.09 to +1.5); fresh tokens 36.3 (36.2161 up) vs SFT 36.6 (36.6918 down).
  - General check (530 items): math 92.3 -> 92.8 (+0.7, SE 0.8), knowledge 86.3 -> 85.6 (-0.5, SE 0.9), instruction following 85.9 -> 85.2 (-0.6, SE 1.7), tool use 93.9 -> 94.4 (+0.6, SE 0.6), abstained 0.0 -> 0.0, tokens 1119.9 -> 1064.7. No clear drop.

Retrain check (Dec 7: the fine-tuning command, run again from a clean checkout)
- retrain/train_meta.json: finetune.command as committed on Dec 7, from a clean checkout of this branch on one H200 on
  Modal in public.ecr.aws/whitecircle/halo:hopper-1.3.0, as run gemma4-retrain-check-r2. It took 2,430 s, the model
  download included. That run merged into /tmp/run/merged and wrote its checkpoints under checkpoints/; the command
  now writes everything under /tmp/grounded-train, a form the ft-hf and ft-mistral retrains of Dec 8 ran end to end.
- retrain/sft_trainer_state.json against retrain/shipped_sft_trainer_state.json, from the shipped run
  gemma4-sft-answers: the same rows in the same order, 118 steps, every step's token count equal and step 1's loss
  2.2158 in both; later steps drift apart, since GPU kernels are not deterministic.
- retrain/eval_meta.json and retrain/{shipped,retrained}.summary.json: the shipped adapter, run gemma4-grpo-r3, and
  the retrained one in one Modal job on one H200, on eval_items_v2.jsonl at seeds 0, 1 and 2 with the eval's default
  flags and --latency-probe 20: grounded score 95.7 for the shipped adapter and 94.9 for the retrained one, each
  rounded down from 95.7501 and 94.9931.
- retrain/bootstrap_shipped_vs_retrained.json: paired_bootstrap.py over both runs' replies, 581 items in 165 bundles,
  10,000 draws, seed 0: retrained minus shipped -0.8, 95% interval -1.8 to 0.1 (-0.7571, [-1.7654, 0.1892], each
  rounded down); the interval includes zero.
