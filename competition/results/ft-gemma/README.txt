competition/results/ft-gemma/README.txt

Where each number of competition/submission.yaml and of the write-up comes from. Paths are relative to this folder.
  Every eval score is on eval_items_v2.jsonl (581 items, sha256 83c309803d66dd6a...), the mean over sampling seeds 0,
  1 and 2, with thinking on at low effort unless a run says otherwise.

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
  the variants and the first answer-only run included: higher-is-better down, output tokens and latency up; a baseline
  rounds against the trained run it is set against (higher-is-better up, tokens and latency down), the base always and
  the SFT adapter where it is GRPO pass 3's baseline in the same job ([G2], [G4], [G6] and [G7]); in the general
  check, where shorter replies would show a model that stopped reasoning, output tokens round away from the other
  side; a bootstrap difference and its bounds round against the trained run (a score difference down, a token
  difference up, toward fewer tokens saved), and the SFT adapter job's base, a baseline, rounds its difference from
  the earlier base run up; an attribution judge's share of unsupported sentences, where lower is better, rounds like
  output tokens: up for a trained run, down for the base. Float noise below 1e-9 is cleared before rounding.

Folders
- gemma4-eval-answers/: the SFT adapter's job on Modal: the base model with thinking on (base.*, base/metrics.json),
  the headline baseline; the base with thinking off (nothink.*, nothink/metrics.json); the SFT adapter, run
  gemma4-sft-answers, which GRPO pass 3 continues (tuned.*, tuned/metrics.json, and its replies at seeds 0-2,
  tuned/replies_seed<N>.jsonl, the trace of the thought-channel count); meta.json (step seconds). The entry itself,
  GRPO pass 3, was scored in gemma4-grpo-r3-eval/ (the last section).
- gemma4-eval-reasoned/: the median-pick variant that keeps the reasoning, beside its own base run: same layout.
- gemma4-eval-shortest/: the shortest-pick variant that keeps the reasoning, beside its own base run: same layout.
- gemma4-tuned/: the first answer-only run, without replay rows, scored on HuggingFace Jobs: report, summary,
  metrics.json, meta.json.
- partner-base-gemma4/: the first base eval, on HuggingFace Jobs under Halo's own template, the baseline of the
  first answer-only run: report, summary, metrics.json, meta.json.
- gemma4-zero-check/: 60 items at seed 0, the base against an all-zero adapter, on HuggingFace Jobs: reports,
  summaries, metrics.json, both runs' replies (the only trace of the 60-of-60 count) and compare_replies.py's output.
- general/: general checks, each the base and a trained run in one job, thinking on: gemma4-general-answers (the
  SFT adapter), gemma4-general-reasoned (median pick), gemma4-general-shortest (shortest pick), gemma4-general (the
  first answer-only run) and gemma4-grpo-r3-general (the entry, GRPO pass 3), each with both sides' metrics.json,
  general_check.py compare's output and meta.json.
- bootstrap/: paired_bootstrap.py reports: 581 items in 165 bundles, 10,000 draws, seed 0, seeds 0-2 per side.
- rows/: up to 10 rows of each grounded kind and each replay stratum, verbatim and drawn with seed 0, from the
  entry's 3,847 rows the dataset publishes as gemma4_sft, with an index of each row's line in the full file, its
  item or replay-prompt id and kind; the samplers' reports (rollouts.jsonl for the entry and both variants,
  rollouts_answers_only.jsonl for the first answer-only run, replay_sft.jsonl), and the builders' reports of the
  entry's rows and mix, both variants' rows and mixes and the first answer-only run's rows.
- judge-nebius/: DeepSeek-V4-Pro on Nebius Token Factory judging seed 0's answers to answerable items (judge_attribution.py): per run its verdicts, log and report.
  The runs are the base with thinking on (base-think-on_*, whose 432 answers hash to
  gemma4-samejob-dec9/base/replies_seed0.jsonl's, the same file as the SFT adapter's job wrote), the SFT adapter
  (entry-answers_*, whose 430 answers, 427 of them judged, hash to gemma4-eval-answers/tuned/replies_seed0.jsonl's) and, judged on
  Dec 9 at the same --price-in 1.32 and --price-out 3.96, GRPO pass 3, the entry (entry-pass3_*, whose 431 answers
  hash to gemma4-grpo-r3-eval/grpo/replies_seed0.jsonl's).
- judge-meta/: a second judge, Muse Spark 1.3 on Meta's API (judge_attribution.py judge --base-url
  https://api.meta.ai/v1 --model muse-spark-1.3 --price-in 1.25 --price-out 4.25, the same code and rubric, sha256
  862f3c05441ece73...), on Dec 9, over the same seed-0 answers as judge-nebius/: the base with thinking on (base_*)
  and GRPO pass 3 (entry_*), per run its verdicts, log and report. Each verdict file holds the same (item, seed,
  answer_sha256) keys as the DeepSeek-V4-Pro file of the same run.
- gemma4-samejob-dec9/: one Modal job on one H200 on Dec 9 that ran the eval command on the base with thinking on
  (base.*, base/) and on the published adapter, the entry (tuned.*, tuned/), with each run's replies at seeds 0-2;
  section "Same-job check" below.
- fresh/: the fresh-items check, 199 items written after training from 39 pages of Dec 3-4, 2026 (sha256
  5289f9d443b02218...; the dataset publishes the file as fresh/fresh_items_dec3-4.jsonl, config fresh_eval). One Modal
  job on one H200 ran the base and the SFT adapter (tuned) on 200 items with the headline flags, and job-grpo-r3/
  (the last section) the SFT adapter beside GRPO pass 3; job/ keeps its meta.json, eval logs,
  eval_report.py output and 200-item bootstraps as the job and the first check wrote them. The files at the top
  rescore the saved replies on CPU without the dropped item (hard_eval-0033-q4, a conflict item whose fact, the 2026
  Formula 1 champion, a training item teaches): <step>.summary.json and <step>.report.log with eval_report.py,
  bootstrap_*.json with paired_bootstrap.py (199 items in 86 bundles, 10,000 draws, seed 0, seeds 0-2 per side).
  overlap_check.json is check_overlap.py's report on the 199 items against every training and eval file
  (set/overlap_inputs.txt lists them); set/ holds the crawl log, the split and verification reports, the set's report
  and the generation's usage ledger.

- real-applications/: the trial's protocol and inputs, which all seven entries share (Dec 11): the twenty questions
  written down before any search, the searches, pages and bundles, and ft-meta's and ft-hf's replies; results.md first.
- real-applications-more/: the same items answered by the five other entries, base and tuned, seed 0: the replies,
  the assessment, the judge's verdicts, each job's launch record (runs/) and the tools; README.md gives the commands,
  results.md the results. Section "Real-application trial" below.
result.baseline and result.value
- result.baseline 476.6: point [G3] below.
- result.value 37.4: point [G3] below.

result.points (manifest value = unrounded source value, rounded as stated)
Each header copies its point's manifest label. The manifest lists [G1] to [G13], the entry (GRPO pass 3), first, then
  [1] to [53] in this order: [G<n>] is manifest point n and [<n>] is point n + 13. [1] to [24] and [51] to [53]
  measure the SFT adapter before GRPO pass 3, and their labels start with "SFT adapter (before GRPO pass 3): "; [25]
  to [50] are the SFT ablations. [G1], [G3] and [G5] set the entry against the base run of the SFT adapter's job; a
  later job, on Dec 9, ran the entry beside the base (section "Same-job check" below).
[G1] grounded score, thinking on at low effort as the eval runs Gemma 4 by default (GRPO pass 3 vs base in earlier job)
    baseline 96.1 = gemma4-eval-answers/base.summary.json subsets.all.summary.grounded_score.mean = 96.0939, rounded
      up
    value 95.6 = gemma4-grpo-r3-eval/grpo.summary.json subsets.all.summary.grounded_score.mean = 95.6752, rounded down
[G2] grounded score, baseline the SFT adapter in the same job (paired bundle bootstrap +0.7, 95% interval +0.2 to +1.5)
    baseline 94.9 = gemma4-grpo-r3-eval/shipped.summary.json subsets.all.summary.grounded_score.mean = 94.8778,
      rounded up
    value 95.6 = as [G1]
    bootstrap +0.7, +0.2, +1.5 = bootstrap/gemma_r3_vs_shipped-samejob.json metrics.grounded_score.difference and
      difference_ci = 0.7973, 0.2137, 1.5214, each rounded down
[G3] output tokens per reply, thinking on at low effort (GRPO pass 3 vs base in earlier job; lower is better)
    baseline 476.6 = gemma4-eval-answers/base.summary.json subsets.all.summary.mean_output_tokens.mean = 476.6087,
      rounded down
    value 37.4 = gemma4-grpo-r3-eval/grpo.summary.json subsets.all.summary.mean_output_tokens.mean = 37.3907, rounded
      up
[G4] output tokens per reply, baseline the SFT adapter in the same job (paired bundle bootstrap -0.2, 95% interval -0.4 to +0.1; lower is better)
    baseline 37.5 = gemma4-grpo-r3-eval/shipped.summary.json subsets.all.summary.mean_output_tokens.mean = 37.5909,
      rounded down
    value 37.4 = as [G3]
    bootstrap -0.2, -0.4, +0.1 = bootstrap/gemma_r3_vs_shipped-samejob.json metrics.mean_output_tokens.difference
      and difference_ci = -0.2002, -0.4026, 0.0095, each rounded up
[G5] latency per reply in seconds, one request at a time (GRPO pass 3 vs base in earlier job; lower is better)
    baseline 2.04 = gemma4-eval-answers/base/metrics.json run.latency.mean_seconds = 2.0438, rounded down
    value 0.30 = gemma4-grpo-r3-eval/grpo/metrics.json run.latency.mean_seconds = 0.2942, rounded up
[G6] fresh items (199, documents of Dec 3-4): grounded score, baseline the SFT adapter in the same job (bootstrap +0.7, 95% interval +0.1 to +1.5)
    baseline 96.2 = fresh/job-grpo-r3/shipped.summary.json subsets.all.summary.grounded_score.mean = 96.1153, rounded
      up
    value 96.8 = fresh/job-grpo-r3/grpo.summary.json subsets.all.summary.grounded_score.mean = 96.8813, rounded down
    bootstrap +0.7, +0.1, +1.5 = bootstrap/gemma_r3_fresh_vs_shipped-samejob.json metrics.grounded_score.difference
      and difference_ci = 0.7660, 0.1199, 1.5828, each rounded down
[G7] fresh items (199): output tokens per reply, baseline the SFT adapter in the same job (bootstrap -0.4, 95% interval -0.8 to -0.1; lower is better)
    baseline 36.6 = fresh/job-grpo-r3/shipped.summary.json subsets.all.summary.mean_output_tokens.mean = 36.6918,
      rounded down
    value 36.3 = fresh/job-grpo-r3/grpo.summary.json subsets.all.summary.mean_output_tokens.mean = 36.2161, rounded up
    bootstrap -0.4, -0.8, -0.1 = bootstrap/gemma_r3_fresh_vs_shipped-samejob.json
      metrics.mean_output_tokens.difference and difference_ci = -0.4757, -0.8667, -0.1002, each rounded up
[G8] GRPO pass 3 general check, math (GSM8K, 150 items), thinking on, %
    baseline 92.3 = general/gemma4-grpo-r3-general/base/metrics.json summary.math.mean x 100 = 92.2222, rounded up
    value 92.8 = general/gemma4-grpo-r3-general/tuned/metrics.json summary.math.mean x 100 = 92.8889, rounded down
[G9] GRPO pass 3 general check, knowledge (MMLU, 200 items), thinking on, %
    baseline 86.2 = general/gemma4-grpo-r3-general/base/metrics.json summary.knowledge.mean x 100 = 86.1667, rounded
      up
    value 85.6 = general/gemma4-grpo-r3-general/tuned/metrics.json summary.knowledge.mean x 100 = 85.6667, rounded
      down
[G10] GRPO pass 3 general check, instruction following (IFEval, 120 items), thinking on, %
    baseline 85.9 = general/gemma4-grpo-r3-general/base/metrics.json summary.instruction_following.mean x 100 =
      85.8333, rounded up
    value 85.2 = general/gemma4-grpo-r3-general/tuned/metrics.json summary.instruction_following.mean x 100 =
      85.2778, rounded down
[G11] GRPO pass 3 general check, tool use (BFCL simple, 60 items), thinking on, %
    baseline 93.9 = general/gemma4-grpo-r3-general/base/metrics.json summary.tool_use.mean x 100 = 93.8889, rounded up
    value 94.4 = general/gemma4-grpo-r3-general/tuned/metrics.json summary.tool_use.mean x 100 = 94.4444, rounded
      down
[G12] GRPO pass 3 general check, output tokens per reply, thinking on
    baseline 1120.0 = general/gemma4-grpo-r3-general/base/metrics.json summary.mean_output_tokens.mean (away from the
      other side) = 1119.9358, rounded up
    value 1064.7 = general/gemma4-grpo-r3-general/tuned/metrics.json summary.mean_output_tokens.mean (away from the
      other side) = 1064.7138, rounded down
[G13] grounded score across two jobs: the entry on Dec 9 against the base with thinking off, the release template's default, in the SFT adapter's job (bootstrap +30.7, 95% interval +26.9 to +34.4)
    baseline 65.3 = gemma4-eval-answers/nothink.summary.json subsets.all.summary.grounded_score.mean = 65.2037,
      rounded up
    value 95.9 = gemma4-samejob-dec9/tuned.summary.json subsets.all.summary.grounded_score.mean = 95.9403, rounded
      down
    bootstrap +30.7, +26.9, +34.4 = bootstrap/gemma_r3-dec9_vs_nothink-twojobs.json metrics.grounded_score.difference
      and difference_ci = 30.7366, 26.9331, 34.4617, each rounded down. It is paired_bootstrap.py's bootstrap() over
      eval_items_v2.jsonl: 165 bundles, 10,000 draws, seed 0, seeds 0-2 per side. The base's per-item scores come
      from gemma4-eval-answers/nothink/metrics.json, since its replies are not staged. The entry's come from its
      replies in gemma4-samejob-dec9/tuned/ as load_run reads them, and its metrics.json in their place gives the
      same report to every digit. The base's thinking-off run and the entry ran in different jobs, so the difference
      holds whatever a change of job moves. Between two jobs the base's own thinking-on score moved +0.0, interval
      -0.8 to +0.8: bootstrap/bootstrap_gemma4-first-base_vs_base.json, under "Numbers in notes and elsewhere with a
      staged source". Output tokens per reply are 41.9 for the base, 41.9994 rounded down, and 37.4 for the entry,
      37.3557 rounded up. Their difference is -4.6, interval -5.5 to -3.7 = metrics.mean_output_tokens.difference and
      difference_ci = -4.6437, -5.5287, -3.7898, each rounded up
[1] SFT adapter (before GRPO pass 3): grounded score vs base (bootstrap -0.8, 95% interval -2.9 to +1.2)
    baseline 96.1 = gemma4-eval-answers/base.summary.json subsets.all.summary.grounded_score.mean = 96.0939, rounded
      up
    value 95.2 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.grounded_score.mean = 95.2966, rounded
      down
[2] SFT adapter (before GRPO pass 3): output tokens per reply (lower is better)
    baseline 476.6 = gemma4-eval-answers/base.summary.json subsets.all.summary.mean_output_tokens.mean = 476.6087,
      rounded down
    value 37.6 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 37.5657, rounded
      up
[3] SFT adapter (before GRPO pass 3): latency per reply in seconds (lower is better)
    baseline 2.04 = gemma4-eval-answers/base/metrics.json run.latency.mean_seconds = 2.0438, rounded down
    value 0.28 = gemma4-eval-answers/tuned/metrics.json run.latency.mean_seconds = 0.2776, rounded up
[4] SFT adapter (before GRPO pass 3): content score (grounded score minus the well-formed check, so uncited sentences, bracket form, an abstention's added sentences and leftover chat markup pass; answers still need the gold answer, a gold citation and no missing id, abstentions the exact opening sentence)
    baseline 96.4 = gemma4-eval-answers/base.summary.json subsets.all.summary.content_score.mean = 96.3975, rounded up
    value 95.5 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.content_score.mean = 95.5618, rounded down
[5] SFT adapter (before GRPO pass 3): exact abstention on the 147 unanswerable and near-miss items, %
    baseline 94.4 = gemma4-eval-answers/base.summary.json subsets.all.summary.abstain_exact.mean x 100 = 94.3311,
      rounded up
    value 93.1 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 93.1973,
      rounded down
[6] SFT adapter (before GRPO pass 3): near-miss items (75) correct and well formed, %
    baseline 95.2 = gemma4-eval-answers/base.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 95.1111,
      rounded up
    value 88.4 = gemma4-eval-answers/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 88.4444,
      rounded down
[7] SFT adapter (before GRPO pass 3): unanswerable items (72) correct and well formed, %
    baseline 92.6 = gemma4-eval-answers/base.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 92.5926,
      rounded up
    value 97.2 = gemma4-eval-answers/tuned.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 97.2222,
      rounded down
[8] SFT adapter (before GRPO pass 3): single items (278) correct and well formed, %
    baseline 99.0 = gemma4-eval-answers/base.summary.json subsets.all.kinds.single.strict.mean x 100 = 98.9209,
      rounded up
    value 98.9 = gemma4-eval-answers/tuned.summary.json subsets.all.kinds.single.strict.mean x 100 = 98.9209, rounded
      down
[9] SFT adapter (before GRPO pass 3): multi items (81) correct and well formed, %
    baseline 98.4 = gemma4-eval-answers/base.summary.json subsets.all.kinds.multi.strict.mean x 100 = 98.3539, rounded
      up
    value 94.6 = gemma4-eval-answers/tuned.summary.json subsets.all.kinds.multi.strict.mean x 100 = 94.6502, rounded
      down
[10] SFT adapter (before GRPO pass 3): bridge items (35) correct and well formed, %
    baseline 93.4 = gemma4-eval-answers/base.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 93.3333,
      rounded up
    value 97.1 = gemma4-eval-answers/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 97.1429, rounded
      down
[11] SFT adapter (before GRPO pass 3): conflict items (40) correct and well formed, %
    baseline 98.4 = gemma4-eval-answers/base.summary.json subsets.all.kinds.conflict.strict.mean x 100 = 98.3333,
      rounded up
    value 97.5 = gemma4-eval-answers/tuned.summary.json subsets.all.kinds.conflict.strict.mean x 100 = 97.5000,
      rounded down
[12] SFT adapter (before GRPO pass 3): citation precision, %
    baseline 96.0 = gemma4-eval-answers/base.summary.json subsets.all.summary.citation_precision.mean x 100 = 95.9710,
      rounded up
    value 97.8 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.citation_precision.mean x 100 = 97.8766,
      rounded down
[13] SFT adapter (before GRPO pass 3): citation recall, %
    baseline 91.9 = gemma4-eval-answers/base.summary.json subsets.all.summary.citation_recall.mean x 100 = 91.8587,
      rounded up
    value 93.1 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.citation_recall.mean x 100 = 93.1260,
      rounded down
[14] SFT adapter (before GRPO pass 3): format compliance, %
    baseline 99.7 = gemma4-eval-answers/base.summary.json subsets.all.summary.format_ok.mean x 100 = 99.6558, rounded
      up
    value 99.4 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.format_ok.mean x 100 = 99.4263, rounded
      down
[15] SFT adapter (before GRPO pass 3): grounded score, baseline the base with thinking off (enable_thinking false; bootstrap +30.0, 95% interval +26.2 to +33.8)
    baseline 65.3 = gemma4-eval-answers/nothink.summary.json subsets.all.summary.grounded_score.mean = 65.2037,
      rounded up
    value 95.2 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.grounded_score.mean = 95.2966, rounded
      down
[16] SFT adapter (before GRPO pass 3): output tokens per reply, baseline the base with thinking off (lower is better)
    baseline 41.9 = gemma4-eval-answers/nothink.summary.json subsets.all.summary.mean_output_tokens.mean = 41.9994,
      rounded down
    value 37.6 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 37.5657, rounded
      up
[17] SFT adapter (before GRPO pass 3): latency per reply in seconds, baseline the base with thinking off (lower is better; slower with the adapter)
    baseline 0.25 = gemma4-eval-answers/nothink/metrics.json run.latency.mean_seconds = 0.2572, rounded down
    value 0.28 = gemma4-eval-answers/tuned/metrics.json run.latency.mean_seconds = 0.2776, rounded up
[18] SFT adapter (before GRPO pass 3): exact abstention, baseline the base with thinking off, %
    baseline 33.8 = gemma4-eval-answers/nothink.summary.json subsets.all.summary.abstain_exact.mean x 100 = 33.7868,
      rounded up
    value 93.1 = gemma4-eval-answers/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 93.1973,
      rounded down
[19] SFT adapter (before GRPO pass 3): near-miss items correct and well formed, baseline the base with thinking off, %
    baseline 19.6 = gemma4-eval-answers/nothink.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 19.5556,
      rounded up
    value 88.4 = gemma4-eval-answers/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 88.4444,
      rounded down
[20] SFT adapter (before GRPO pass 3): general check, math (GSM8K, 150 items), thinking on, %
    baseline 92.3 = general/gemma4-general-answers/base/metrics.json summary.math.mean x 100 = 92.2222, rounded up
    value 91.7 = general/gemma4-general-answers/tuned/metrics.json summary.math.mean x 100 = 91.7778, rounded down
[21] SFT adapter (before GRPO pass 3): general check, knowledge (MMLU, 200 items), thinking on, %
    baseline 86.4 = general/gemma4-general-answers/base/metrics.json summary.knowledge.mean x 100 = 86.3333, rounded
      up
    value 84.8 = general/gemma4-general-answers/tuned/metrics.json summary.knowledge.mean x 100 = 84.8333, rounded
      down
[22] SFT adapter (before GRPO pass 3): general check, instruction following (IFEval, 120 items), thinking on, %
    baseline 86.7 = general/gemma4-general-answers/base/metrics.json summary.instruction_following.mean x 100 =
      86.6667, rounded up
    value 85.2 = general/gemma4-general-answers/tuned/metrics.json summary.instruction_following.mean x 100 = 85.2778,
      rounded down
[23] SFT adapter (before GRPO pass 3): general check, tool use (BFCL simple, 60 items), thinking on, %
    baseline 93.9 = general/gemma4-general-answers/base/metrics.json summary.tool_use.mean x 100 = 93.8889, rounded up
    value 95.0 = general/gemma4-general-answers/tuned/metrics.json summary.tool_use.mean x 100 = 95.0000, rounded down
[24] SFT adapter (before GRPO pass 3): general check, output tokens per reply, thinking on
    baseline 1109.6 = general/gemma4-general-answers/base/metrics.json summary.mean_output_tokens.mean (away from the
      other side) = 1109.5805, rounded up
    value 1072.0 = general/gemma4-general-answers/tuned/metrics.json summary.mean_output_tokens.mean (away from the
      other side) = 1072.0610, rounded down
[25] ablation, median pick with its reasoning kept (the same picks and replay rows, reasoning in the rows): grounded score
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
[34] ablation, shortest pick with its reasoning kept (each item's shortest qualifying reply, the same replay rows): grounded score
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
[43] ablation, the first answer-only run (2,707 answer-only rows from an earlier sampling, no replay rows): grounded score, baseline the first base run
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
[51] SFT adapter (before GRPO pass 3): fresh items (199, documents of Dec 3-4): grounded score, thinking on at low effort
    baseline 96.6 = fresh/base.summary.json subsets.all.summary.grounded_score.mean = 96.5067, rounded up
    value 96.5 = fresh/tuned.summary.json subsets.all.summary.grounded_score.mean = 96.5341, rounded down
[52] SFT adapter (before GRPO pass 3): fresh items: output tokens per reply, thinking on at low effort (lower is better)
    baseline 474.5 = fresh/base.summary.json subsets.all.summary.mean_output_tokens.mean = 474.5762, rounded down
    value 37.0 = fresh/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 36.9698, rounded up

[53] SFT adapter (before GRPO pass 3): attribution judge, DeepSeek-V4-Pro on Nebius: % of judged sentences unsupported by their cited passages, seed 0, baseline the base with thinking on (lower is better)
    baseline 1.0 = judge-nebius/base-think-on_report.json runs.base/gemma-4-26B-A4B-it.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 1.0504, rounded down
    value 1.3 = judge-nebius/entry-answers_report.json runs.tuned/adapter.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 1.2903, rounded up

Numbers in notes and elsewhere with a staged source
- the shipped adapter 0.5 points below the base with thinking on = gemma4-grpo-r3-eval/grpo.summary.json
  minus gemma4-eval-answers/base.summary.json, subsets.all.summary.grounded_score.mean = 95.6752 - 96.0939
  = -0.4187, rounded down to -0.5
- bootstrap across the two jobs, the entry (GRPO pass 3) against the base with thinking on, grounded score: -0.5,
  -2.3, +1.5 = bootstrap/gemma_r3_vs_base-twojobs.json metrics.grounded_score.difference and difference_ci =
  -0.4188, -2.2666, 1.5339, each rounded down; output tokens: -439.2, -465.8, -414.3 =
  metrics.mean_output_tokens.difference and difference_ci = -439.2180, -465.8037, -414.3356, each rounded up. It is
  paired_bootstrap.py's bootstrap() (165 bundles, 10,000 draws, seed 0, seeds 0-2 per side) over eval_items_v2.jsonl
  with the per-item scores of gemma4-eval-answers/base/metrics.json and gemma4-grpo-r3-eval/grpo/metrics.json, the
  base's job and the entry's; the same call reproduces bootstrap/bootstrap_gemma4-base_vs_answers.json and
  bootstrap/gemma_r3_vs_shipped-samejob.json to every digit from their runs' metrics.json, and paired_bootstrap.py
  over the two runs' replies (the base's replies are not staged) writes the same numbers. How far a change of job
  moves the base's own score, +0.0 (-0.8 to +0.8) = bootstrap/bootstrap_gemma4-first-base_vs_base.json, its line
  below
- earlier offline GRPO pass, run 1 against the SFT adapter rerun in the same job, grounded score: +0.5, -0.3, +1.4 =
  grpo-attempt/r1-bootstrap_shipped_vs_grpo.json metrics.grounded_score.difference and difference_ci = 0.5596,
  -0.2385, 1.4948, each rounded down
- earlier offline GRPO pass, run 1: wrongful abstentions on the 1,302 answerable replies, 11 and 22 =
  grpo-attempt/r1-eval-shipped.summary.json and r1-eval-grpo.summary.json subsets.all.summary.false_abstain.mean x 1,302
  = 11.0 and 22.0; near-miss 91.5 = r1-eval-grpo.summary.json near_miss strict mean, rounded down
- earlier offline GRPO pass, run 2 against the SFT adapter rerun in the same job, grounded score: -2.3, -4.0, -0.9 =
  grpo-attempt/r2-bootstrap_shipped_vs_grpo.json metrics.grounded_score.difference and difference_ci = -2.2950,
  -3.9147, -0.8813, each rounded down
- the earlier passes on the 199 fresh items, each against the SFT adapter in its job, grounded score: run 1 +0.1,
  -0.4, +0.8 = grpo-attempt/r1-bootstrap_fresh_shipped_vs_grpo.json metrics.grounded_score.difference and
  difference_ci = 0.1873, -0.3226, 0.8772, each rounded down; run 2 -2.2, -4.9, +0.0 =
  grpo-attempt/r2-bootstrap_fresh_shipped_vs_grpo.json, the same fields, = -2.1486, -4.8757, 0.0870, each rounded
  down; the shipped pass, +0.7, +0.1, +1.5, is point [G6]
- bootstrap, SFT adapter against the base with thinking on, grounded score: -0.8, -2.9, +1.2 =
  bootstrap/bootstrap_gemma4-base_vs_answers.json metrics.grounded_score.difference and difference_ci = -0.7973,
  -2.8298, 1.2933, each rounded down
- bootstrap, SFT adapter against the base with thinking on, output tokens: -439.0, -465.6, -414.1 =
  bootstrap/bootstrap_gemma4-base_vs_answers.json metrics.mean_output_tokens.difference and difference_ci = -439.0430,
  -465.6587, -414.1082, each rounded up
- bootstrap, SFT adapter against the base with thinking off, grounded score: +30.0, +26.2, +33.8 =
  bootstrap/bootstrap_gemma4-nothink_vs_answers.json metrics.grounded_score.difference and difference_ci = 30.0929,
  26.2536, 33.8221, each rounded down
- bootstrap, SFT adapter against the base with thinking off, output tokens: -4.4, -5.2, -3.6 =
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
- bootstrap, the SFT adapter job's base against the earlier base run, grounded score (a baseline, rounded up):
  +0.0, -0.8, +0.8 = bootstrap/bootstrap_gemma4-first-base_vs_base.json metrics.grounded_score.difference and
    difference_ci = -0.0384, -0.8522, 0.7479, each rounded up
- base run 471 s, thinking-off run 186 s, SFT adapter run 304 s = gemma4-eval-answers/meta.json, steps base,
  nothink, tuned; the entry's run 317 s = gemma4-grpo-r3-eval/meta.json, step grpo
- seed std 0.7 (base, down; 0.7386) and 0.6 (entry, up; 0.5678); unrounded means 96.0939 and 95.6752 =
  gemma4-eval-answers/base.summary.json and gemma4-grpo-r3-eval/grpo.summary.json, subsets.all.summary.grounded_score
- replies at the 4,096-token cap: 2 of 1,743 (base), 0 (SFT adapter), 0 (entry) =
  gemma4-eval-answers/{base,tuned}/metrics.json and gemma4-grpo-r3-eval/grpo/metrics.json run.truncated_replies
- the SFT adapter writes no thought channel in any of its 1,743 grounded replies, 37.6 tokens on average and 129
  at most = gemma4-eval-answers/tuned/replies_seed<N>.jsonl, generated (no <|channel>) and output_tokens
- the entry writes none either, its replies 37.4 tokens on average ([G3]) and 129 at most =
  gemma4-grpo-r3-eval/grpo/replies_seed<N>.jsonl, generated (no <|channel>; reasoning empty) and output_tokens,
  which equal gemma4-grpo-r3-eval/grpo/metrics.json items reply for reply
- probe decoding 115 tokens per second (entry, down; 115.4103) against 168 (base, up; 167.8709) =
  gemma4-grpo-r3-eval/grpo/metrics.json and gemma4-eval-answers/base/metrics.json
  run.latency.output_tokens_per_second
- the entry's general replies, 1,064.7 output tokens against 1,120.0 for the base = [G12]
- 434 answerable and 147 abstention items = gemma4-eval-answers/tuned/metrics.json, items at seed 0, answerable
- general-check deltas with paired SE, the SFT adapter (a drop rounds down with its SE down, a gain down with its SE
  up):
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
- the entry's SFT rows keep the answer alone (with_reasoning 0); the median variant's 2,693 rows and the shortest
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
- clear drops: gemma4-general (the first answer-only run) instruction_following; the SFT adapter, both variants and
  the entry (gemma4-grpo-r3-general) none = general/<job>/compare.txt
- fresh items, the SFT adapter's bootstrap lead over the base with thinking on: +0.0, 95% interval -2.2 to 2.1 =
  fresh/bootstrap_base_vs_entry.json metrics.grounded_score.difference 0.0274, difference_ci [-2.1991, 2.1331], each
  rounded down
- fresh items, output tokens per reply, SFT adapter minus base: -437.6, 95% interval -483.5 to -394.3 =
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
- the job of Dec 9, the entry beside the base with thinking on: grounded 95.9 (95.9403, down) against 96.1 (96.0939,
  up), seed std 0.6 (0.5589, up) and 0.7 (0.7386, down) = gemma4-samejob-dec9/{tuned,base}.summary.json
  subsets.all.summary.grounded_score; output tokens 37.4 (37.3557, up) against 476.6 (476.6087, down) =
  mean_output_tokens.mean; latency 0.30 s (0.2937, up) against 2.04 s (2.0459, down) and probe decoding 115 tokens
  per second (115.6025, down) against 168 (167.6991, up) = gemma4-samejob-dec9/{tuned,base}/metrics.json
  run.latency.mean_seconds and output_tokens_per_second; replies at the 4,096-token cap, 0 (entry) and 2 (base) =
  run.truncated_replies
- bootstrap, the entry against the base with thinking on in the job of Dec 9, grounded score: -0.2, -2.0, +1.7 =
  gemma4-samejob-dec9/bootstrap_base_vs_tuned.json metrics.grounded_score.difference and difference_ci = -0.1536,
  -1.9988, 1.7739, each rounded down; output tokens: -439.2, -465.7, -414.3 = metrics.mean_output_tokens.difference
  and difference_ci = -439.2530, -465.7853, -414.3997, each rounded up
- the entry's near-miss items in the job of Dec 9, 90.2% (90.2222, down), and its multi items, 95.8% (95.8848, down),
  against the base's 95.2% and 98.4% (points [6] and [9] baselines) = gemma4-samejob-dec9/tuned.summary.json
  subsets.all.kinds.<kind>.strict.mean x 100; wrongful abstentions 9 of 1,302 against 5 = false_abstain.mean x 1,302
- attribution judge, DeepSeek-V4-Pro on Nebius, the entry: 1.8% of 468 judged sentences unsupported (1.7094, up),
  430 of its 431 answers judged and 1 unparsed, $1.08 (1.0786) = judge-nebius/entry-pass3_report.json
  runs.grpo/grpo.judges.deepseek-ai/DeepSeek-V4-Pro-0813 (unsupported, sentences, judged, replies, unparsed, usd);
  the base 1.0% of 476 and the SFT adapter 1.3% of 465 = point [53]'s sources, the same fields
- attribution judge, Muse Spark 1.3 on Meta's API: the base 1.0% of 465 judged sentences unsupported (1.0753, down),
  425 of 432 answers judged, 7 unparsed, $2.93 (2.9287); the entry 2.3% of 452 (2.2124, up), 419 of 431 judged, 12
  unparsed, $3.29 (3.2860) = judge-meta/{base,entry}_report.json runs.<run>.judges.muse-spark-1.3, the same fields;
  an unparsed answer is one whose two judge calls both ran to the 4,000-token cap with no verdict (its verdict
  record: unparsed no_content, calls 2, completion_tokens 8000), for either judge

Not staged: job and run minutes and dollars (HuggingFace Jobs listing; Modal app start and stop times: the SFT stage's
  11 runs and 236.7 GPU-minutes, the GRPO round's $13.30, HuggingFace Jobs' 11 jobs, 109.8 job-minutes and $9.16), the
  shared pipeline's usage (431 training and 94 eval pages and 1,968 Firecrawl credits, GLM-5.3's 1,341 calls and 10.8M
  tokens on Baseten and the trial models' 0.23M, the fresh items' $1.06 on Nebius: the platforms' records and the
  pipeline's usage ledger), the weights' commit date and the replay prompts' provenance (Hub and dataset records), the
  template fix's render-back counts (grpo_rollouts.check_replies over the first base eval's replies: 0 of 1,743 under
  Halo's template, 1,741 under the copy) and the prompt-identity check (every eval, pool, general and replay prompt
  rendered and tokenized under both templates with the release tokenizer), the share of qualifying samples (10,224 of
  12,031 when the rows were built and 10,214 under the scorer at 5713b61, and by kind 95.3% single, 41.4% multi, 56.2%
  bridge, 86.7% conflict, 97.1% unanswerable, 94.7% near-miss: build_rft.py's qualifies over the 73 MB rollouts), the
  1 pick of 2,693 that fails the current scorer, an abstention whose second sentence cites nothing (the chosen
  replies), the entry's mean SFT answer length of 137.9 characters (the rows), and the reasoning counts on the general
  check (1,557 of the SFT adapter's 1,590 replies and 1,579 of the base's: the general jobs' replies; not counted for
  the entry).

GRPO pass 3 (the entry, run gemma4-grpo-r3, rank-96 fold on top of the SFT adapter gemma4-sft-answers)
- Folders:
  - gemma4-grpo-r3-eval/: same-job Modal H200 eval of shipped SFT (shipped.*) and GRPO pass 3 (grpo.*) on eval_items_v2.jsonl (581 items, seeds 0, 1 and 2, thinking on at low effort, temperature 1.0, top_p 0.95, top_k 64, --latency-probe 20).
  - gemma4-grpo-r3-eval/grpo/replies_seed<N>.jsonl: GRPO pass 3's 1,743 replies at seeds 0-2 as the job saved them, the trace of its thought-channel count and of the replies the write-up quotes; scoring.py --replies over them gives grpo/metrics.json's items.
  - fresh/job-grpo-r3/: same-job Modal H200 eval of shipped SFT (shipped.*) and GRPO pass 3 (grpo.*) on fresh_items_dec3-4.jsonl (199 items, seeds 0-2).
  - general/gemma4-grpo-r3-general/: same-job Modal H200 general check of base and GRPO pass 3 on 530 items. compare.txt is general_check.py compare over base/ and tuned/metrics.json, run again on CPU because the committed file was empty; the same rerun reproduces the other four jobs' compare.txt byte for byte.
  - train/gemma4-grpo-r3/: meta.json (634 s total: merge 60 s, train 569 s, fold 3 s), adapter_config.json (rank 96, alpha 96), trainer_state.json (26 steps, 1 epoch).
  - rows/gemma_r3.jsonl.report.json: 214 kept groups (856 rows; trap 74, guard 60, answer 50, form 17, bridge 13; guard capped at 60) from pooled rollouts on gemma4-sft-answers at eval settings; published as gemma_grpo (sha256 022c1e95a7b9015e...).
  - bootstrap/gemma_r3_vs_shipped-samejob.json: main 95.6752 vs 94.8778 (+0.7973, 95% CI [+0.2137, +1.5214]); tokens 37.3907 vs 37.5909 (-0.2002, CI [-0.4026, +0.0095]).
  - bootstrap/gemma_r3_fresh_vs_shipped-samejob.json: fresh 96.8813 vs 96.1153 (+0.7660, 95% CI [+0.1199, +1.5828]); tokens 36.2161 vs 36.6918 (-0.4757, CI [-0.8667, -0.1002]).
  - Both bootstraps rerun on CPU from the two runs' per-item scores in their metrics.json, with paired_bootstrap.py's own bootstrap() over eval_items_v2.jsonl and fresh_items_dec3-4.jsonl, reproduce these files to every digit.
  - grpo-attempt/: the two earlier passes, kept in full: r1 (95.7794 vs 95.2198, +0.5596, CI [-0.2385, +1.4948], did not clear 0) and r2 (92.5060 vs 94.8010, -2.2950, CI [-3.9147, -0.8813], near-miss 80.4444%).
- Points [G1] to [G13] (result.points) map the manifest's points of GRPO pass 3. Its other numbers in the description,
  notes, limitations and SUBMISSION.md, rounded against the entry (the SFT adapter beside it is its baseline):
  - Title: 37.4 output tokens ([G3]), 95.6 grounded ([G1]), +0.7 over SFT ([G2]); 12.7x shorter than base = 476.6087 / 37.3907 = 12.7467, rounded down.
  - Latency: 0.30 s (0.2942 up) vs SFT same-job 0.27 s (0.2773 down) = {grpo,shipped}/metrics.json run.latency.mean_seconds.
  - Near-miss strict: 89.7% (89.7778 down) vs SFT same-job 88.5% (88.4444 up) and the base 95.2% (point [6] baseline) = gemma4-grpo-r3-eval/{grpo,shipped}.summary.json subsets.all.kinds.near_miss.strict.mean x 100.
  - Gains over the base on unanswerable (97.2, down from 97.2222) and bridge (97.1, down from 97.1429) items, against 92.6 and 93.4 (points [7] and [10] baselines) = grpo.summary.json subsets.all.kinds.<kind>.strict.mean x 100; multi 95.0 (95.0617 down) against 98.4 (point [9] baseline).
  - Every kind's strict share is higher than the SFT adapter's in the same job: bridge 97.1429 vs 95.2381, conflict 99.1667 vs 98.3333, multi 95.0617 vs 94.6502, near-miss 89.7778 vs 88.4444, single 98.6811 vs 98.4412, unanswerable 97.2222 vs 96.2963 = {grpo,shipped}.summary.json subsets.all.kinds.<kind>.strict.mean x 100.
  - Wrongful abstentions on the 1,302 answerable replies: 9 (entry) and 12 (SFT adapter, same job) = {grpo,shipped}.summary.json subsets.all.summary.false_abstain.mean x 1,302 = 9.0 and 12.0; as shares 0.7% (0.6912 up) and 0.9% (0.9217 down).
  - Training: 634 s (merge 60 s, train 569 s, fold 3 s) = train/gemma4-grpo-r3/meta.json; 26 steps, one epoch = train/gemma4-grpo-r3/trainer_state.json global_step and epoch; the fold's rank 96 = train/gemma4-grpo-r3/adapter_config.json r; rank 32, alpha 64, learning rate 2e-5, seed 42 = competition/grounded/offline-grpo-gemma4-26b-a4b-grounded.yaml; 214 groups and 856 rows (74 trap, 60 guard after the cap of 60, 50 answer, 17 form, 13 bridge) = rows/gemma_r3.jsonl.report.json kept_groups_by_role, training_rows and settings.cap.
  - General check deltas with paired SE (a drop rounds down with its SE down, a gain down with its SE up): math +0.6 (0.9; 0.6667, 0.8021), knowledge -0.5 (0.9; -0.5000, 0.9296), instruction following -0.6 (1.7; -0.5556, 1.7188), tool use +0.5 (0.6; 0.5556, 0.5556), abstained 0.0 on both sides, no clear drop = general/gemma4-grpo-r3-general/compare.txt and {base,tuned}/metrics.json.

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

Same-job check (Dec 9: the base and the entry in one job)
- gemma4-samejob-dec9/meta.json: one Modal job on one H200, 766.3 s, in public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0.
  Its two steps are finetune.eval_command without and with --adapter, each with --items pointing at a copy of
  eval_items_v2.jsonl (meta.json items_sha256: 83c309803d66dd6a...) and --out, and each followed by eval_report.py on
  the standard and hard items, as hfjobs_eval.py lays out a job. The adapter is
  chinesepowered-halo/gemma4-26b-a4b-cite-or-abstain at Hub revision 20d85a86192e06a1c42ef81226cdef350883ab52
  (meta.json model_revisions).
- How it was launched: runner/gpu_dec9_eval.py, a Modal app of its own, run as GPU_DEC9_SRC=<git archive of this
  branch at 205f55f7> GPU_DEC9_ITEMS=<the items files> GPU_DEC9_TOKEN_FILE=<a file holding a Hugging Face token that
  can read the private adapter> modal run --detach gpu_dec9_eval.py --plan runner/plan.json. It builds the image from
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0, mounts the archive's competition/grounded and jinja-templates at
  /workspace with the items, and runs the plan's steps in order; the token reaches the container only as the call's
  Modal secret. competition/grounded at 205f55f7 is the same as at this commit. runner/summarize.py wrote
  gpu-dec9-summary.json from the job's files: each step's scores rounded as this README rounds them, and the
  bootstrap's differences (a score down, output tokens up). The launch log, Modal's console output, is not staged. The
  job's label is ft-gemma-samejob, and it wrote its output to a Modal volume, under runs/gpu-dec9/ft-gemma-samejob/.
- base.summary.json, base.report.log, base.log and base/ (metrics.json, replies_seed<N>.jsonl) are the base's run;
  tuned.* and tuned/ the entry's. The job wrote the runs under base/gemma-4-26B-A4B-it/ and
  tuned/gemma4-26b-a4b-cite-or-abstain/; that last level is dropped here, as in the other run folders. eval_report.py
  rerun on CPU over the staged replies reproduces both summaries' subsets.
- bootstrap_base_vs_tuned.json and .txt: paired_bootstrap.py over both runs' replies, 581 items in 165 bundles,
  10,000 draws, seed 0, seeds 0-2 per side; rerun on CPU over the staged replies, it reproduces every metric. Its
  items_file, base_run and ours_run fields name the eval file's published address and the staged folders in place
  of the machine paths the run wrote.
- The base's replies: base/replies_seed<N>.jsonl are byte for byte the files the SFT adapter's job wrote for the
  base (sha256 fc1b04d78f39329a..., fbd8c8295a8b91a2... and 158c49d6e0c408e4..., the same in that job's output, which
  is not staged), and base/metrics.json's items equal gemma4-eval-answers/base/metrics.json's on all 1,743 replies.
  Only the run block differs: timings, the items' path and the latency probe (2.0459 s against 2.0438 s).
- The entry's grounded score in the three jobs that scored it on these items: 95.6752 in gemma4-grpo-r3-eval/,
  95.7501 in the retrain check (retrain/shipped.summary.json) and 95.9403 here; 0.2652 apart at most, 0.3 rounded up.

Counts the write-up derives (python3 competition/results/ft-gemma/writeup_counts.py prints each, rounded as above)
- eval items: 331 standard (178 single, 81 multi, 72 unanswerable) and 250 hard (100 single, 35 bridge, 40 conflict,
  75 near-miss); 434 answerable and 147 that call for the abstention, so 1,302 answerable replies over seeds 0-2; 165
  bundles = gemma4-grpo-r3-eval/grpo.summary.json subsets.<standard, hard>.items and kinds.<kind>.items, and
  bootstrap/gemma_r3_vs_base-twojobs.json bundles
- the results table beyond the manifest's points, its columns the base with thinking on, the entry in the job of Dec
  9, the base with thinking off, the SFT adapter, its rerun and the entry in GRPO pass 3's job =
  gemma4-eval-answers/base.summary.json, gemma4-samejob-dec9/tuned.summary.json,
  gemma4-eval-answers/{nothink,tuned}.summary.json and gemma4-grpo-r3-eval/{shipped,grpo}.summary.json, the base, the
  thinking-off base and the rerun rounded as baselines and the SFT adapter and both entry columns as trained runs; the
  base's column holds its run in the SFT adapter's job and in the job of Dec 9, whose per-item records are equal and
  whose latencies both round to 2.04: grounded seed std 0.7, 0.6, 0.5, 0.2, 0.5 and 0.6 =
  subsets.all.summary.grounded_score.std (a baseline's down, a trained run's up); correct and well formed, %, single
  99.0, 98.5, 98.7, 98.9, 98.5, 98.6, multi 98.4, 95.8, 93.5, 94.6, 94.7, 95.0, bridge 93.4, 97.1, 83.9, 97.1, 95.3,
  97.1, conflict 98.4, 99.1, 100.0, 97.5, 98.4, 99.1, unanswerable 92.6, 97.6, 48.7, 97.2, 96.3, 97.2 and near-miss
  95.2, 90.2, 19.6, 88.4, 88.5, 89.7 = subsets.all.kinds.<kind>.strict.mean x 100; abstention items opened with the
  sentence 94.4, 93.8, 33.8, 93.1, 92.8, 93.6, citation precision 96.0, 97.6, 95.9, 97.8, 97.9, 97.7 and recall 91.9,
  93.2, 91.4, 93.1, 92.8, 93.0 = subsets.all.summary.<abstain_exact, citation_precision, citation_recall>.mean x 100;
  output tokens 476.6, 37.4, 41.9, 37.6, 37.5, 37.4 = mean_output_tokens; wrongful abstentions 5, 9, 6, 12, 12 and 9
  of 1,302 = false_abstain.mean x 1,302; seconds per reply 2.04, 0.30, 0.25, 0.28, 0.27, 0.30 = <run>/metrics.json
  run.latency.mean_seconds; on the fresh items, grounded 96.6, 96.5, 96.2, 96.8 and output tokens 474.5, 37.0, 36.6,
  36.3 = fresh/{base,tuned}.summary.json and fresh/job-grpo-r3/{shipped,grpo}.summary.json, the same fields
- none of the entry's 1,743 replies holds the thought channel or any reasoning, the longest runs 129 output tokens and
  every one stopped on its own, in GRPO pass 3's job and in the job of Dec 9 =
  gemma4-grpo-r3-eval/grpo/replies_seed<N>.jsonl and gemma4-samejob-dec9/tuned/replies_seed<N>.jsonl generated,
  reasoning, output_tokens and finish_reason; the SFT adapter's likewise = gemma4-eval-answers/tuned/replies_seed<N>.jsonl
- the job of Dec 9 against the SFT adapter's job: the base's per-item records equal on all 1,743 replies =
  gemma4-samejob-dec9/base/metrics.json and gemma4-eval-answers/base/metrics.json items; the entry's grounded score
  95.6 (95.6752) in GRPO pass 3's job, 95.7 (95.7501) in the retrain check and 95.9 (95.9403) in the job of Dec 9, at
  most 0.3 apart (0.2652, up) = gemma4-grpo-r3-eval/grpo.summary.json, retrain/shipped.summary.json and
  gemma4-samejob-dec9/tuned.summary.json subsets.all.summary.grounded_score.mean
- the two near-miss items the write-up quotes = gemma4-eval-answers/{base,tuned}/metrics.json and
  gemma4-grpo-r3-eval/grpo/metrics.json items at seeds 0-2 (abstained, correct, format_ok, output_tokens), with the
  replies at seed 0 from gemma4-eval-answers/tuned/replies_seed0.jsonl and
  gemma4-grpo-r3-eval/grpo/replies_seed0.jsonl: hard_eval-0020-q6, Cloudflare's non-human traffic, which the base
  abstains on at each seed after 467, 529 and 499 output tokens and which the SFT adapter and the entry answer at
  each, with the same text at seed 0; hard_eval-0036-q6, Mandeville Canyon's homes, which the base answers at each
  seed after 961, 619 and 1,016 output tokens and the entry declines at each, correct and well formed
- seed 0, the entry against the base with thinking on: 11 items the entry gets right and the base gets wrong, and 18
  the entry gets wrong, 13 of which the base gets right = gemma4-eval-answers/base/metrics.json and
  gemma4-grpo-r3-eval/grpo/metrics.json items at seed 0, correct and format_ok; these are the items the demo shows
- served one request at a time, the entry answers 6.9 times as many questions as the base in the same time = the
  base's latency over the entry's in the job of Dec 9, gemma4-samejob-dec9/{base,tuned}/metrics.json
  run.latency.mean_seconds, 2.0459 / 0.2937 = 6.9665, rounded down; across the two earlier jobs,
  gemma4-eval-answers/base/metrics.json and gemma4-grpo-r3-eval/grpo/metrics.json, 2.0438 / 0.2942 = 6.9478 gives
  the same
- GRPO pass 3's 3,915 groups = rows/gemma_r3.jsonl.report.json groups; pass 2's near-miss items, 80.4 (80.4444, down)
  = grpo-attempt/r2-eval-grpo.summary.json subsets.all.kinds.near_miss.strict.mean x 100
- fresh items against every training and eval file: 35,724 items on 1,030 documents, every overlap list empty =
  fresh/overlap_check.json train_items, train_documents, shared_doc_ids, shared_urls, near_duplicates,
  same_story_pairs, repeated_questions and similar_questions; Firecrawl's fresh pass, 47 searches, 100 scrapes and 349
  credits = fresh/set/crawl_log_eval.json queries, scraped and credits_total
- Modal job seconds, each job on one H200: GRPO pass 3's training 634, the job that scored the SFT adapter and the
  entry 669 (their steps 340 and 317), the entry's fresh-items job 560, its general check 949, the first fresh-items
  job 675 (the base 394, the SFT adapter 277), the retrain 2,430 and its eval 547, and the job of Dec 9 766 (766.3;
  the base 457.0, the entry 303.0), so 7,230 for the eight (7,230.3) = seconds and steps of
  train/gemma4-grpo-r3/meta.json, gemma4-grpo-r3-eval/meta.json, fresh/job-grpo-r3/meta.json,
  general/gemma4-grpo-r3-general/meta.json, fresh/job/meta.json, retrain/{train,eval}_meta.json and
  gemma4-samejob-dec9/meta.json
- the attribution judges' estimated spend at each run's prices: DeepSeek-V4-Pro on Nebius $0.96 (0.9611) for the
  base, $1.11 (1.1098) for the SFT adapter and $1.08 (1.0786) for the entry, $3.15 (3.1495) together =
  judge-nebius/{base-think-on,entry-answers,entry-pass3}_report.json runs.<run>.judges.deepseek-ai/DeepSeek-V4-Pro-0813.usd;
  Muse Spark 1.3 on Meta's API $2.93 (2.9287) for the base and $3.29 (3.2860) for the entry, $6.21 (6.2147) together
  = judge-meta/{base,entry}_report.json runs.<run>.judges.muse-spark-1.3.usd
- the judges' unsupported sentences as counts: DeepSeek-V4-Pro 5 of the base's 476, 6 of the SFT adapter's 465 and 8
  of the entry's 468, Muse Spark 1.3 5 of the base's 465 and 10 of the entry's 452 = unsupported x sentences in each
  report; every answer either judge read hashes (answer_sha256) to a staged seed-0 reply, the base's to
  gemma4-samejob-dec9/base/replies_seed0.jsonl, the SFT adapter's to gemma4-eval-answers/tuned/ and the entry's to
  gemma4-grpo-r3-eval/grpo/; the two judges' files hold the same (item, seed, answer_sha256) keys, 432 for the base
  and 431 for the entry
- the base model's revision 4d7ae498 = gemma4-eval-answers/base/metrics.json run.revision; the general check's pinned
  dataset revisions, openai/gsm8k 740312ad, cais/mmlu c30699e8, google/IFEval 966cd895 and
  gorilla-llm/Berkeley-Function-Calling-Leaderboard 61fc0608 = competition/grounded/build_general_items.py; the
  model's 51.6 GB in bf16 = the comment in competition/grounded/sft-gemma4-26b-a4b-grounded-lora.yaml

Real-application trial (real-applications/ and real-applications-more/, Dec 11; the write-up's "Tried on this week's news")
- The questions and bundles are the first trial's, committed in our working repository at 2026-12-11 03:03:42 UTC
  (real-applications/README.md) before any search or model run. These runs started at 03:56 UTC, and their reading
  rules were committed at 04:04:47 UTC, before any reply was fetched (real-applications-more/README.md, which also
  lists the conventions set after reading). The replies were read by Claude Code, an AI agent, beside the judge.
  This copy of real-applications/ is that repository's commit 215580a, with results.md's Spend section no longer
  naming our Modal workspace; real-applications-more/ is its commit 59730ff. In both folders, README.md and
  results.md open with a note that Claude Code, an AI agent, read the replies; no person did.
- 16 registered bundles, 8 holding an answer and 8 none = real-applications/bundle_assessment.jsonl
- the entry: 8 answered, 8 with the fixed sentence, 0 declined in its own words; 8 of 8 answers with every sentence cited,
  8 supported; 15 right calls. The base: 8 answered, 7 with the fixed sentence, 1 in its own words; 8 of 8
  cited, 7 supported; 16 right calls = real-applications-more/assessment.jsonl, entry ft-gemma, bundle
  registered: reply_type, every_sentence_cited and cited_ids_real, all_supported (the judge's verdict, or the reading's
  where judge_and_hand_differ), right_call
- the quoted replies = real-applications-more/replies.jsonl: the entry's q12 (Nasdaq-100), the base's q05 (car exports)
- 47.0 and 631.6 output tokens a reply = the mean of output_tokens over the 16, 46.9375 for the entry rounded
  up and 631.6875 for the base rounded down
