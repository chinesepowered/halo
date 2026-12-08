competition/results/ft-mistral/README.txt

Where each number of competition/submission.yaml comes from. Paths are relative to this folder. Every eval score is
  on eval_items_v2.jsonl (581 items, sha256 83c309803d66dd6a...), the mean over sampling seeds 0, 1 and 2.

Scorer: every grounded number is the runs' saved replies rescored on CPU with competition/grounded at 5713b61, whose
  scorer counts an abstention as well formed only when its optional second sentence cites a passage the documents
  hold, as the prompt asks. Each <step>.report.log and <step>.summary.json is eval_report.py over the run directory,
  as hfjobs_eval.py's report step runs it on the standard and hard items; each metrics.json holds scoring.py
  --replies' per_seed, summary and items over the run's replies, with the run block the job wrote (the zero-adapter
  check's on the 60 items it answered); each bootstrap report is paired_bootstrap.py over the two runs' replies. Run
  with the scorer before 5713b61, the same commands reproduce the jobs' own files byte for byte. The two bases, the
  entry and round 2 change; runs 1 and 2 score as before, since the new rule fails none of their abstentions. The
  general checks do not use that rule and are as the jobs wrote them. The row builders' reports in rows/ describe
  the rows as they were built, under the scorer before 5713b61; Not staged, at the end, gives the rows under the
  current scorer.

Rounding (AGENTS.md: never round a result in the participant's favour): every trained run rounds as the entry does,
  round 2 included: higher-is-better down, output tokens, latency and lower-is-better shares up; the base rounds
  against the trained run too (higher-is-better up, tokens, latency and lower-is-better shares down); in the
  general check, where the claim is closeness to the base, output tokens round away from the other side; a
  bootstrap difference and its bounds round against the trained run (a lead down, a shortfall to the larger
  magnitude), and the fixed base's difference from the malformed-prompt base rounds up, the fixed base being a
  baseline. Float noise below 1e-9 is cleared before rounding.

Folders
- partner-base-ministral3-8b/: the first base eval, on the malformed prompts the tokenizer fix removed: report,
  summary, eval.py metrics.json, meta.json (step seconds).
- ministral-fixed/: the base model (base.*, base/metrics.json), the headline baseline, and run 1, teacher rows only
  (tuned.*, tuned/metrics.json), scored in one job on the fixed prompts.
- ministral-tuned-replay/: run 2, teacher and replay rows at learning rate 5e-5: report, summary, metrics.json,
  meta.json.
- ministral-tuned-rft/: the entry (run 3, round 1 of self-distillation): same layout.
- ministral-tuned-r2/: round 2 of self-distillation, an ablation run on Modal: same layout.
- ministral-zero-check/: 60 items at seed 0, the base against an all-zero adapter, on the malformed prompts:
  reports, summaries, metrics.json, both runs' replies (the only trace of the 60-of-60 count) and
  compare_replies.py's output.
- general/: general checks, each the base and a trained run in one job: ministral-general (run 1),
  ministral-general-replay (run 2), ministral-general-rft (the entry), ministral-general-r2 (round 2, seeds 0-2)
  and ministral-general-r2-s345 (round 2, seeds 3-5), each with both sides' metrics.json, general_check.py
  compare's output and meta.json.
- bootstrap/: paired_bootstrap.py reports: 581 items in 165 bundles, 10,000 draws, seed 0, seeds 0-2 per side.
- rows/: up to 10 rows of each grounded kind and each replay stratum, verbatim and drawn with seed 0, from the
  entry's 3,256 rows the dataset publishes as ministral_sft, with an index of each row's line in the full file, its
  item or replay-prompt id and kind; the samplers' reports of both rounds' rollouts, the replay sampler's report,
  and the builders' reports of the entry's rows and mix, run 2's mix and round 2's rows and mix.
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
- result.baseline 78.4: the first point below.
- result.value 91.0: the first point below.

result.points (manifest value = unrounded source value, rounded as stated)
[1] grounded score
    baseline 78.4 = ministral-fixed/base.summary.json subsets.all.summary.grounded_score.mean = 78.3721, rounded up
    value 91.0 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.grounded_score.mean = 91.0486, rounded
      down
[2] content score (grounded without the format requirement)
    baseline 82.6 = ministral-fixed/base.summary.json subsets.all.summary.content_score.mean = 82.5123, rounded up
    value 92.5 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.content_score.mean = 92.5316, rounded
      down
[3] exact abstention on the 147 unanswerable and near-miss items, %
    baseline 82.8 = ministral-fixed/base.summary.json subsets.all.summary.abstain_exact.mean x 100 = 82.7664,
      rounded up
    value 92.7 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 92.7438,
      rounded down
[4] the abstention sentence anywhere in the reply, ignoring case and punctuation, on the same 147 items, %
    baseline 94.8 = ministral-fixed/base.summary.json subsets.all.summary.abstain_anywhere.mean x 100 = 94.7846,
      rounded up
    value 92.7 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.abstain_anywhere.mean x 100 = 92.7438,
      rounded down
[5] answerable items correct, %
    baseline 82.3 = ministral-fixed/base.summary.json subsets.all.summary.answerable_correct.mean x 100 = 82.2581,
      rounded up
    value 92.3 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.answerable_correct.mean x 100 =
      92.3195, rounded down
[6] answerable items opened with the abstention sentence, % (lower is better)
    baseline 12.8 = ministral-fixed/base.summary.json subsets.all.summary.false_abstain.mean x 100 = 12.8264,
      rounded down
    value 4.7 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.false_abstain.mean x 100 = 4.6851,
      rounded up
[7] citation precision, %
    baseline 84.1 = ministral-fixed/base.summary.json subsets.all.summary.citation_precision.mean x 100 = 84.0970,
      rounded up
    value 90.7 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.citation_precision.mean x 100 =
      90.7974, rounded down
[8] citation recall, %
    baseline 84.2 = ministral-fixed/base.summary.json subsets.all.summary.citation_recall.mean x 100 = 84.1014,
      rounded up
    value 88.4 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.citation_recall.mean x 100 = 88.4025,
      rounded down
[9] format compliance, %
    baseline 90.9 = ministral-fixed/base.summary.json subsets.all.summary.format_ok.mean x 100 = 90.8778, rounded
      up
    value 97.9 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.format_ok.mean x 100 = 97.9920, rounded
      down
[10] bridge items (35) correct and well formed, %
    baseline 30.5 = ministral-fixed/base.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 30.4762, rounded
      up
    value 51.4 = ministral-tuned-rft/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 51.4286,
      rounded down
[11] near-miss items (75) correct and well formed, %
    baseline 69.8 = ministral-fixed/base.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 69.7778,
      rounded up
    value 84.8 = ministral-tuned-rft/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 84.8889,
      rounded down
[12] output tokens per reply (lower is better)
    baseline 46.5 = ministral-fixed/base.summary.json subsets.all.summary.mean_output_tokens.mean = 46.5462,
      rounded down
    value 43.7 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 43.6661,
      rounded up
[13] latency per reply in seconds, one request at a time (lower is better; slower with the adapter)
    baseline 0.20 = ministral-fixed/base.summary.json run.latency.mean_seconds = 0.2030, rounded down
    value 0.31 = ministral-tuned-rft/tuned.summary.json run.latency.mean_seconds = 0.3041, rounded up
[14] general check, math (GSM8K, 150 items), %
    baseline 94.3 = general/ministral-general-rft/base/metrics.json summary.math.mean x 100 = 94.2222, rounded up
    value 92.8 = general/ministral-general-rft/tuned/metrics.json summary.math.mean x 100 = 92.8889, rounded down
[15] general check, knowledge (MMLU, 200 items), %
    baseline 76.5 = general/ministral-general-rft/base/metrics.json summary.knowledge.mean x 100 = 76.5000, rounded
      up
    value 76.8 = general/ministral-general-rft/tuned/metrics.json summary.knowledge.mean x 100 = 76.8333, rounded
      down
[16] general check, instruction following (IFEval, 120 items), %
    baseline 70.9 = general/ministral-general-rft/base/metrics.json summary.instruction_following.mean x 100 =
      70.8333, rounded up
    value 69.1 = general/ministral-general-rft/tuned/metrics.json summary.instruction_following.mean x 100 =
      69.1667, rounded down
[17] general check, tool use (BFCL simple, 60 items), %
    baseline 91.7 = general/ministral-general-rft/base/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded
      up
    value 91.6 = general/ministral-general-rft/tuned/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded
      down
[18] general check, output tokens per reply
    baseline 313.2 = general/ministral-general-rft/base/metrics.json summary.mean_output_tokens.mean = 313.2604,
      rounded down (away from the other side)
    value 321.5 = general/ministral-general-rft/tuned/metrics.json summary.mean_output_tokens.mean = 321.4447,
      rounded up (away from the other side)
[19] grounded score, baseline the base on malformed prompts before the tokenizer fix
    baseline 72.8 = partner-base-ministral3-8b/default.summary.json subsets.all.summary.grounded_score.mean =
      72.7964, rounded up
    value 91.0 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.grounded_score.mean = 91.0486, rounded
      down
[20] ablation, run 1 (teacher rows only, learning rate 1e-4): grounded score
    baseline 78.4 = ministral-fixed/base.summary.json subsets.all.summary.grounded_score.mean = 78.3721, rounded up
    value 96.9 = ministral-fixed/tuned.summary.json subsets.all.summary.grounded_score.mean = 96.9168, rounded down
[21] ablation, run 1: bridge items correct and well formed, %
    baseline 30.5 = ministral-fixed/base.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 30.4762, rounded
      up
    value 95.2 = ministral-fixed/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 95.2381, rounded
      down
[22] ablation, run 1: general check math, %
    baseline 94.5 = general/ministral-general/base/metrics.json summary.math.mean x 100 = 94.4444, rounded up
    value 91.3 = general/ministral-general/tuned/metrics.json summary.math.mean x 100 = 91.3333, rounded down
[23] ablation, run 1: general check knowledge, % (clear drop)
    baseline 76.5 = general/ministral-general/base/metrics.json summary.knowledge.mean x 100 = 76.5000, rounded up
    value 70.0 = general/ministral-general/tuned/metrics.json summary.knowledge.mean x 100 = 70.0000, rounded down
[24] ablation, run 1: general check instruction following, %
    baseline 71.7 = general/ministral-general/base/metrics.json summary.instruction_following.mean x 100 = 71.6667,
      rounded up
    value 64.1 = general/ministral-general/tuned/metrics.json summary.instruction_following.mean x 100 = 64.1667,
      rounded down
[25] ablation, run 1: general check tool use, % (clear drop)
    baseline 91.7 = general/ministral-general/base/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded up
    value 8.3 = general/ministral-general/tuned/metrics.json summary.tool_use.mean x 100 = 8.3333, rounded down
[26] ablation, run 1: general check output tokens per reply
    baseline 316.8 = general/ministral-general/base/metrics.json summary.mean_output_tokens.mean = 316.8327,
      rounded down (away from the other side)
    value 706.9 = general/ministral-general/tuned/metrics.json summary.mean_output_tokens.mean = 706.8774, rounded
      up (away from the other side)
[27] ablation, run 2 (teacher rows and replay rows, learning rate 5e-5): grounded score
    baseline 78.4 = ministral-fixed/base.summary.json subsets.all.summary.grounded_score.mean = 78.3721, rounded up
    value 95.6 = ministral-tuned-replay/tuned.summary.json subsets.all.summary.grounded_score.mean = 95.6166,
      rounded down
[28] ablation, run 2: bridge items correct and well formed, %
    baseline 30.5 = ministral-fixed/base.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 30.4762, rounded
      up
    value 94.2 = ministral-tuned-replay/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 94.2857,
      rounded down
[29] ablation, run 2: general check math, %
    baseline 93.4 = general/ministral-general-replay/base/metrics.json summary.math.mean x 100 = 93.3333, rounded
      up
    value 92.6 = general/ministral-general-replay/tuned/metrics.json summary.math.mean x 100 = 92.6667, rounded
      down
[30] ablation, run 2: general check knowledge, %
    baseline 76.7 = general/ministral-general-replay/base/metrics.json summary.knowledge.mean x 100 = 76.6667,
      rounded up
    value 77.0 = general/ministral-general-replay/tuned/metrics.json summary.knowledge.mean x 100 = 77.0000,
      rounded down
[31] ablation, run 2: general check instruction following, % (clear drop)
    baseline 70.3 = general/ministral-general-replay/base/metrics.json summary.instruction_following.mean x 100 =
      70.2778, rounded up
    value 65.0 = general/ministral-general-replay/tuned/metrics.json summary.instruction_following.mean x 100 =
      65.0000, rounded down
[32] ablation, run 2: general check tool use, %
    baseline 91.7 = general/ministral-general-replay/base/metrics.json summary.tool_use.mean x 100 = 91.6667,
      rounded up
    value 91.6 = general/ministral-general-replay/tuned/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded
      down
[33] ablation, run 2: general check output tokens per reply
    baseline 313.6 = general/ministral-general-replay/base/metrics.json summary.mean_output_tokens.mean = 313.5610,
      rounded up (away from the other side)
    value 304.6 = general/ministral-general-replay/tuned/metrics.json summary.mean_output_tokens.mean = 304.6925,
      rounded down (away from the other side)
[34] ablation, round 2 of self-distillation (the entry's own replies pooled with the base's, and replay rows, learning rate 1e-4): grounded score
    baseline 78.4 = ministral-fixed/base.summary.json subsets.all.summary.grounded_score.mean = 78.3721, rounded up
    value 91.2 = ministral-tuned-r2/tuned.summary.json subsets.all.summary.grounded_score.mean = 91.2497, rounded
      down
[35] ablation, round 2: bridge items correct and well formed, %
    baseline 30.5 = ministral-fixed/base.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 30.4762, rounded
      up
    value 69.5 = ministral-tuned-r2/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 69.5238,
      rounded down
[36] ablation, round 2: general check math, seeds 0 to 2, %
    baseline 93.4 = general/ministral-general-r2/base/metrics.json summary.math.mean x 100 = 93.3333, rounded up
    value 92.8 = general/ministral-general-r2/tuned/metrics.json summary.math.mean x 100 = 92.8889, rounded down
[37] ablation, round 2: general check knowledge, seeds 0 to 2, %
    baseline 76.7 = general/ministral-general-r2/base/metrics.json summary.knowledge.mean x 100 = 76.6667, rounded
      up
    value 75.5 = general/ministral-general-r2/tuned/metrics.json summary.knowledge.mean x 100 = 75.5000, rounded
      down
[38] ablation, round 2: general check instruction following, seeds 0 to 2, %
    baseline 70.3 = general/ministral-general-r2/base/metrics.json summary.instruction_following.mean x 100 =
      70.2778, rounded up
    value 66.1 = general/ministral-general-r2/tuned/metrics.json summary.instruction_following.mean x 100 =
      66.1111, rounded down
[39] ablation, round 2: general check tool use, seeds 0 to 2, %
    baseline 91.7 = general/ministral-general-r2/base/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded
      up
    value 91.6 = general/ministral-general-r2/tuned/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded
      down
[40] ablation, round 2: general check output tokens per reply, seeds 0 to 2
    baseline 313.5 = general/ministral-general-r2/base/metrics.json summary.mean_output_tokens.mean = 313.5610,
      rounded down (away from the other side)
    value 316.0 = general/ministral-general-r2/tuned/metrics.json summary.mean_output_tokens.mean = 315.9302,
      rounded up (away from the other side)
[41] ablation, round 2: general check math, seeds 3 to 5, %
    baseline 93.2 = general/ministral-general-r2-s345/base/metrics.json summary.math.mean x 100 = 93.1111, rounded
      up
    value 92.8 = general/ministral-general-r2-s345/tuned/metrics.json summary.math.mean x 100 = 92.8889, rounded
      down
[42] ablation, round 2: general check knowledge, seeds 3 to 5, %
    baseline 77.0 = general/ministral-general-r2-s345/base/metrics.json summary.knowledge.mean x 100 = 77.0000,
      rounded up
    value 75.5 = general/ministral-general-r2-s345/tuned/metrics.json summary.knowledge.mean x 100 = 75.5000,
      rounded down
[43] ablation, round 2: general check instruction following, seeds 3 to 5, % (clear drop)
    baseline 70.0 = general/ministral-general-r2-s345/base/metrics.json summary.instruction_following.mean x 100 =
      70.0000, rounded up
    value 65.0 = general/ministral-general-r2-s345/tuned/metrics.json summary.instruction_following.mean x 100 =
      65.0000, rounded down
[44] ablation, round 2: general check tool use, seeds 3 to 5, %
    baseline 91.7 = general/ministral-general-r2-s345/base/metrics.json summary.tool_use.mean x 100 = 91.6667,
      rounded up
    value 91.6 = general/ministral-general-r2-s345/tuned/metrics.json summary.tool_use.mean x 100 = 91.6667,
      rounded down
[45] ablation, round 2: general check output tokens per reply, seeds 3 to 5
    baseline 315.7 = general/ministral-general-r2-s345/base/metrics.json summary.mean_output_tokens.mean =
      315.7296, rounded down (away from the other side)
    value 317.4 = general/ministral-general-r2-s345/tuned/metrics.json summary.mean_output_tokens.mean = 317.3792,
      rounded up (away from the other side)
[46] fresh items (199, documents of Dec 3-4): grounded score
    baseline 77.0 = fresh/base.summary.json subsets.all.summary.grounded_score.mean = 76.9886, rounded up
    value 88.4 = fresh/tuned.summary.json subsets.all.summary.grounded_score.mean = 88.4891, rounded down

[47] attribution judge, DeepSeek-V4-Pro on Nebius: % of judged sentences unsupported by their cited passages, seed 0, baseline the base (lower is better)
    baseline 9.1 = judge-nebius/base_report.json runs.base/Ministral-3-8B-Instruct-2512-BF16.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 9.1765, rounded down
    value 6.2 = judge-nebius/entry_report.json runs.tuned/adapter.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 6.1947, rounded up

Numbers in notes and elsewhere with a staged source
- bootstrap lead over the base: 12.6, 95% interval 9.5 to 15.8 = bootstrap/bootstrap_ministral-base_vs_rft.json
  metrics.grounded_score.difference 12.6765, difference_ci [9.5224, 15.8247], each rounded down
- bootstrap difference against run 2 (the entry 4.6 below, interval 2.3 to 7.2): -4.6, 95% interval -7.2 to -2.3 =
  bootstrap/bootstrap_ministral-replay_vs_rft.json metrics.grounded_score.difference -4.5681, difference_ci
  [-7.1037, -2.2459], each rounded down
- bootstrap difference against run 1 (the entry 5.9 below, interval 3.6 to 8.5): -5.9, 95% interval -8.5 to -3.6 =
  bootstrap/bootstrap_ministral-teacher_vs_rft.json metrics.grounded_score.difference -5.8683, difference_ci
  [-8.4121, -3.5552], each rounded down
- bootstrap difference of the fixed base from the malformed-prompt base (interval +2.0 to +9.3): 5.6, 95% interval
  2.0 to 9.3 = bootstrap/bootstrap_ministral-malformed_vs_fixed_base.json metrics.grounded_score.difference
  5.5757, difference_ci [1.9758, 9.2192], each rounded up
- bootstrap lead of round 2 over the entry (against round 2): 0.2, 95% interval -1.9 to 2.2 =
  bootstrap/bootstrap_ministral-r1_vs_r2.json metrics.grounded_score.difference 0.2012, difference_ci [-1.8220,
  2.2266], each rounded down
- exact abstentions with an uncited second sentence: 62 of 344 (malformed-prompt base), 24 of 365 (fixed base), 8
  of 409 (entry), 20 of 416 (round 2) = partner-base-ministral3-8b/metrics.json, ministral-fixed/base/metrics.json,
  ministral-tuned-rft/metrics.json, ministral-tuned-r2/metrics.json: items of the 147 abstention items over seeds
  0-2 with abstained true, and of those the ones with format_ok false and nothing cited
- base run: 120 s = ministral-fixed/meta.json, step 'base' seconds
- entry run: 175 s = ministral-tuned-rft/meta.json, step 'tuned' seconds
- seed std 0.5 (base, down) and 0.5 (entry, up); unrounded means 78.3721 and 91.0486 =
  ministral-fixed/base.summary.json, ministral-tuned-rft/tuned.summary.json, subsets.all.summary.grounded_score
- bridge and near-miss shares of the 4.6 points between run 2 and the entry: 1.7 and 2.2 (descriptors, nearest;
  -1.7281 and -2.1542 of -4.5681) = ministral-tuned-rft/tuned.summary.json and
  ministral-tuned-replay/tuned.summary.json, subsets.all.kinds.<kind>.strict.mean, weighted 50 x items / 434 for
  answerable kinds and / 147 for unanswerable and near-miss
- 434 answerable and 147 abstention items = ministral-tuned-rft/metrics.json, items at seed 0, answerable
- exact abstention against the sentence anywhere in a reply, on the 441 replies to the 147 abstention items: 365
  and 418 for the base, 409 and 409 for the entry = ministral-fixed/base/metrics.json and
  ministral-tuned-rft/metrics.json, items.<seed>, abstained and abstained_anywhere
- self-distillation: 12,064 samples (4 per item over 3,016 items, sampling {'temperature': 0.8, 'top_p': 1.0,
  'top_k': 0, 'max_tokens': 1500, 'seed': 0}); pool 3,021 items, 2,279 rows, 638 of them abstentions, rows for 144
  of 391 multi and 51 of 208 bridge items = rows/rollouts_round1.jsonl.report.json,
  rows/sft_train_ministral_rft.jsonl.report.json
- replay: 1,450 prompts, 1,415 kept, 223 tool calls; the entry's mix 3,256 rows, 977 replay (30.0%), 163 tool rows,
  sha256 2bf90ee77e608367...; run 2's mix 4,309 rows, 1,293 replay, 206 tool rows =
  rows/replay_sft.jsonl.report.json, rows/sft_train_ministral_rft_replay.jsonl.report.json,
  rows/sft_train_ministral_replay.jsonl.report.json
- round 2: the entry sampled at seed 1 (12,064 samples, 12,064 kept), pooled with round 1: 2,566 rows with 93
  bridge and 198 multi; with 1,100 replay rows (30.0%, 179 tool rows) 3,666 rows =
  rows/rollouts_round2.jsonl.report.json, rows/sft_train_ministral_r2.jsonl.report.json,
  rows/sft_train_ministral_r2_replay.jsonl.report.json
- round 2's instruction following at seeds 0 to 2: -4.2 (SE 2.2; -4.1667, 2.2162; a drop rounds down and its SE
  down), not a clear drop = general/ministral-general-r2/{base,tuned}/metrics.json,
  general/ministral-general-r2/compare.txt
- round 2's instruction following at seeds 3 to 5: -5.0 (SE 2.3; -5.0000, 2.3221; a drop rounds down and its SE
  down), a clear drop = general/ministral-general-r2-s345/{base,tuned}/metrics.json,
  general/ministral-general-r2-s345/compare.txt
- run 1's tool replies at the 4,096-token cap: 57 of 60 at seed 0, 165 of 180 over seeds 0-2 =
  general/ministral-general/tuned/metrics.json, items.<seed>, task tool_use, output_tokens
- zero adapter: 60 of 60 replies identical = ministral-zero-check/compare_replies.txt (compare_replies.py over both
  runs' replies_seed0.jsonl)
- clear drops: ministral-general knowledge, tool_use; ministral-general-replay instruction_following;
  ministral-general-rft none; ministral-general-r2 none; ministral-general-r2-s345 instruction_following =
  general/<job>/compare.txt
- fresh items, bootstrap lead over the base: +11.5, 95% interval 6.7 to 16.5 = fresh/bootstrap_base_vs_entry.json
  metrics.grounded_score.difference 11.5004, difference_ci [6.7398, 16.5510], each rounded down
- fresh items, the lead with the dropped item kept (the job's 200 items): +11.8, 95% interval 6.9 to 16.9 =
  fresh/job/bootstrap_base_vs_entry_200.json metrics.grounded_score.difference 11.8077, difference_ci [6.9845,
  16.9200], each rounded down
- attribution judge, sentences judged unsupported at seed 0: the entry 28 of 452, the base 39 of 425 =
  judge-nebius/entry_report.json and base_report.json runs.<run>.judges.deepseek-ai/DeepSeek-V4-Pro-0813
  sentences x unsupported
- fresh items, how the set was made: 39 pages = fresh/set/split_report_eval.json documents (40 kept by the crawl,
  fresh/set/crawl_log_eval.json documents, less one that retells an original eval page,
  fresh/set/crawl_filter_report.json); 87% and 82% kept = fresh/set/items_eval.report.json kept_after_checks /
  generated = 180 / 207 = 0.8696 and fresh/set/items_hard_eval.report.json 180 / 219 = 0.8219; the 6,000-token cap =
  make_items.py --max-tokens default, which 3 default-effort calls reached with no reply (fresh/set/usage.jsonl,
  purpose generate:eval, completion_tokens 6000); 200 items run and 199 scored, 86 bundles =
  fresh/set/fresh_items.report.json selected, final; no overlap = fresh/overlap_check.json, every count 0
  (shared_doc_ids, shared_urls, near_duplicates, same_story_pairs, repeated_questions, similar_questions)

Not staged: job counts, minutes and dollars (HF Jobs listing; round 2 ran on Modal), the self-distillation pass
  shares (6,551 of 12,064 samples; 69.2%, 18.4% and 10.0% by kind: page_checks.py over the 55 MB rollouts), the 18
  extra prompt tokens (prompt renders), the [TOOL_CALLS] repetition and IFEval breakdowns (the replies), the
  weights' commit date and the replay prompts' provenance (Hub and dataset records) are not staged here. Nor are
  the self-distilled rows under the scorer at 5713b61 (6,446 of the 12,064 samples qualify, counted with each
  completion's multiplicity, and 39 of the entry's 2,279 rows, 12 unanswerable and 27 near-miss abstentions whose
  second sentence cites nothing, no longer do: build_rft.py's qualifies over the 55 MB rollouts and the rows'
  chosen replies), or the keyword check on the first sentence of the 441 replies to the 147 abstention items (the
  base: 51 opening with the sentence plus 'directly', 11 declining in other words, 14 answering; the entry: 6
  declining in other words, 26 answering; run 2: 18 answering), which reads the runs' replies.

GRPO pass 1c (the entry, run mistral-grpo-p1c, rank-96 fold on top of the SFT adapter ministral-sft-rft)
- Folders:
  - mistral-grpo-p1c-eval/: the entry (cand.*, cand/metrics.json) and the SFT adapter (shipped.*, shipped/metrics.json)
    scored in one Modal job on one H200, seeds 0, 1 and 2, with --latency-probe 20.
  - fresh/job-grpo/: the same pair on the 199 fresh items of Dec 3-4, 2026, in one Modal job on one H200.
  - general/mistral-grpo-p1c-general/: general check (530 items: GSM8K 150, MMLU 200, IFEval 120, BFCL simple 60),
    base and entry in one Modal job on one H200, with compare.txt from general_check.py compare.
  - train/mistral-grpo-p1c/: meta.json (merge 77 s, train 353 s, fold 4 s, total 436 s), trainer_state.json
    (global_step 13, 1.0 epoch), fold_adapter_config.json (r 96, lora_alpha 96), merge.log, train.log and fold.log.
  - rows/grpo_p1c.jsonl.report.json (104 kept groups, 416 rows: form 47, bridge 18, guard 14, trap 14, answer 11;
    min_spread 0.3, cap guard=14, temperature 0.15), plus grpo_p1.jsonl.report.json and grpo_p1b.jsonl.report.json for
    the two collapsed passes.
  - bootstrap/: bootstrap_ministral-sft-samejob_vs_grpo.json, bootstrap_ministral-sft-entryrun_vs_grpo.json,
    bootstrap_ministral-base_vs_grpo.json, plus collapsed-pass bootstraps bootstrap_ministral-sft-samejob_vs_grpo_p1.json
    and bootstrap_ministral-sft-samejob_vs_grpo_p1b.json.
- Main eval (mistral-grpo-p1c-eval/cand.summary.json and shipped.summary.json, subsets.all.summary):
  - grounded score: entry 93.4 (down; 93.4167, std 0.1760; per seed 93.6087, 93.3783, 93.2631), SFT in same job 91.1
    (up as baseline; 91.0851, std 0.2996), base 78.4 (up; 78.3721).
  - bootstrap lead over SFT in same job: +2.3, 95% CI +1.1 to +3.6 = bootstrap/bootstrap_ministral-sft-samejob_vs_grpo.json
    (2.3316, [1.1003, 3.6754], each rounded down); over base: +15.0, 95% CI +11.6 to +18.3 =
    bootstrap/bootstrap_ministral-base_vs_grpo.json (15.0446, [11.6362, 18.3801], each rounded down).
  - content score: 93.6 (down; 93.6087); format compliance: 99.4% (down; 99.4836); citation precision: 91.9% (down;
    91.9533); citation recall: 89.5% (down; 89.5929); exact abstention: 92.5% (down; 92.5170); abstention anywhere:
    92.7% (down; 92.7438); answerable correct: 94.7% (down; 94.7005); wrongful abstention: 2.6% (up; 2.5346%, 33 of
    1,302 answerable replies vs 64 of 1,302 = 4.9% for SFT in same job); answered traps: 33 of 441 vs 32 of 441 for
    SFT in same job (mistral-grpo-p1c-eval/{cand,shipped}/metrics.json items.<seed>).
  - bridge items (35) correct and well formed: 77.1% (down; 77.1429) vs 52.4% (up; 52.3810) for SFT in same job;
    near-miss items (75): 88.0% (88.0000) vs 85.4% (up; 85.3333).
  - output tokens per reply: 41.3 (up; 41.2570) vs 43.7 (down as baseline; 43.7149) for SFT in same job; latency per
    reply: 0.32 s (up; 0.3110 s) vs 0.28 s (down; 0.2853 s) for SFT in same job and 0.20 s for base
    (mistral-grpo-p1c-eval/{cand,shipped}/metrics.json run.latency.mean_seconds).
- Fresh items (199 items, fresh/job-grpo/{cand,shipped}.summary.json):
  - grounded score: entry 91.3 (down; 91.3047) vs SFT in same job 88.3 (up; 88.2576), bootstrap +3.0, 95% CI +0.2 to
    +6.2 = fresh/bootstrap_sft-samejob_vs_grpo.json (3.0471, [0.2661, 6.2299]); vs base (77.0 in earlier job): +14.3,
    95% CI +9.6 to +19.2 = fresh/bootstrap_base_vs_grpo.json (14.3161, [9.6131, 19.2221]).
- General check (general/mistral-grpo-p1c-general/compare.txt and {base,tuned}/metrics.json):
  - math 93.4 -> 92.6 (delta -0.7, SE 1.3), knowledge 76.7 -> 76.1 (delta -0.5, SE 1.2), instruction following
    70.3 -> 69.1 (delta -1.1, SE 2.4), tool use 91.7 -> 91.6 (delta 0.0, SE 0.0; tied before rounding), abstained 0.0,
    output tokens 313.6 -> 313.0 (delta -0.5, SE 8.5). No clear drop on any task.
- Collapsed earlier GRPO passes (both sampled at temperature 1.0 instead of eval temperature 0.15):
  - pass 1 (365 groups, 175 guard vs 100 trap, 1,460 rows): grounded 48.8 vs SFT 91.3 in same job (-42.4, 95% CI -45.5
    to -39.2; stopped abstaining) = bootstrap/bootstrap_ministral-sft-samejob_vs_grpo_p1.json.
  - pass 1b (394 groups, 175 guard vs 174 trap, 1,576 rows): grounded 59.7 vs SFT 91.0 in same job (-31.2, 95% CI -34.8
    to -27.6; answered traps) = bootstrap/bootstrap_ministral-sft-samejob_vs_grpo_p1b.json.
- Hub ID check: scoring published chinesepowered-halo/ministral-3-8b-cite-or-abstain (revision 95b48129) on Modal via
  ops/hub_check_modal.py at seed 0 gave 93.7239 on 581 items (vs 93.6087 for seed 0 in mistral-grpo-p1c-eval).

Retrain check (Dec 7: the fine-tuning command, run again from a clean checkout)
- retrain/train_meta.json: finetune.command as committed on Dec 7, from a clean checkout of this branch on one H200 on
  Modal in public.ecr.aws/whitecircle/halo:hopper-1.3.0, as run ministral-retrain-check-r2. It took 2,222 s, the model
  download included. That run merged into /tmp/run/merged and wrote its checkpoints under checkpoints/; the command
  now writes everything under /tmp/grounded-train, a form the ft-hf and ft-mistral retrains of Dec 8 ran end to end.
- retrain/sft_trainer_state.json against retrain/shipped_sft_trainer_state.json, from the shipped run
  ministral-sft-rft: the same rows in the same order, 100 steps, every step's token count equal and step 1's loss
  0.4545 in both; later steps drift apart, since GPU kernels are not deterministic.
- retrain/eval_meta.json and retrain/{shipped,retrained}.summary.json: the shipped adapter, run mistral-grpo-p1c, and
  the retrained one in one Modal job on one H200, on eval_items_v2.jsonl at seeds 0, 1 and 2 with the eval's default
  flags and --latency-probe 20: grounded score 93.4 for the shipped adapter and 93.2 for the retrained one, each
  rounded down from 93.4167 and 93.2265.
- retrain/bootstrap_shipped_vs_retrained.json: paired_bootstrap.py over both runs' replies, 581 items in 165 bundles,
  10,000 draws, seed 0: retrained minus shipped -0.2, 95% interval -0.8 to 0.2 (-0.1902, [-0.7161, 0.2713], each
  rounded down); the interval includes zero.

Counts the write-up derives (python3 competition/results/ft-mistral/writeup_counts.py prints each, rounded as above)
- eval items by kind: 278 single, 81 multi, 35 bridge, 40 conflict, 72 unanswerable and 75 near-miss =
  subsets.all.kinds.<kind>.items of any summary.json here; always answering or always abstaining scores at most 50 =
  result.metric's formula, 100 x 1/2 x (1 + 0)
- the SFT adapter in the entry's job, rounded as the entry's baseline: content score 92.4 (92.3780), answerable items
  correct 92.1% (92.0123), exact abstention 92.8% (92.7438), the sentence anywhere 92.8% (92.7438), citation
  precision 90.8% (90.7428), citation recall 88.7% (88.6329) and format compliance 98.1% (98.0493), each rounded up,
  and grounded score seed std 0.2 (down; 0.2996) = mistral-grpo-p1c-eval/shipped.summary.json
  subsets.all.summary.<metric>.mean (x 100) and grounded_score.std; the entry's seed std 0.2 (up; 0.1760) =
  mistral-grpo-p1c-eval/cand.summary.json
- latency probe, output tokens per second: the base 184 (up; 183.5230) and the entry 112 (down; 112.7075) =
  ministral-fixed/base.summary.json and mistral-grpo-p1c-eval/cand.summary.json run.latency.output_tokens_per_second
- the 441 replies to the 147 abstention items over seeds 0-2 (abstained, abstained_anywhere): the base opens 365 with
  the sentence, 53 hold it in another form and 23 hold none; the entry 408, 1 and 32; the SFT adapter in the entry's
  job 409, 0 and 32. Of the 225 replies to near-miss items the base opens 182 with the sentence and holds it in some
  form in 213, and 24 of its 182 openings add a sentence that cites nothing (format_ok false, cited empty); the entry
  198, 199 and none = ministral-fixed/base/metrics.json and mistral-grpo-p1c-eval/{cand,shipped}/metrics.json items
- answerable replies that open with the abstention sentence (abstained true): the base 167 of 1,302, among them 64 of
  its 105 bridge replies; the entry 33 and 22; the SFT adapter in the entry's job 64 and 42 = the same files
- attribution judge: every judged answer cites a passage, the base's 374 and the SFT adapter's 410 =
  judge-nebius/<run>_seed0_deepseek-ai_DeepSeek-V4-Pro-0813.jsonl verdicts joined by item id to seed 0 of
  ministral-fixed/base/metrics.json and ministral-tuned-rft/metrics.json (cited); the two runs took 806 calls and
  $2.67 (up; 2.6669) = calls and usd summed over judge-nebius/{base,entry}_report.json
- the entry's general check: general/mistral-grpo-p1c-general/compare.txt is empty, so the change and its paired
  standard error come from {base,tuned}/metrics.json items as general_check.py compare takes them, rounded against
  the entry (a change down, a drop's SE down): math -0.7 (1.3; -0.6667, 1.3180), knowledge -0.5 (1.2; -0.5000,
  1.2386), instruction following -1.2 (2.4; -1.1111, 2.4296) and tool use 0.0 (0.0). The GRPO pass 1c section above
  gives -1.1 for instruction following, which rounds -1.1111 to the nearest tenth.
- the SFT recipe: one epoch at 32 conversations per optimizer step (batch 1 x 32 accumulation) =
  competition/grounded/sft-ministral3-8b-grounded-lora.yaml num_train_epochs, per_device_train_batch_size and
  gradient_accumulation_steps
- the GRPO reward runs from 0 to 1: a correct, well-formed answer earns at most 1.0, a right answer with a citation
  fault 0.3 and the exact abstention 0.6, or 1.0 when well formed = competition/grounded/grpo_rewards.py's
  CORRECT_CREDIT, FORMAT_CREDIT, PRECISION_WEIGHT, RECALL_WEIGHT, CITATION_FAILURE_CREDIT and ABSTENTION_CREDIT
- fresh pass: Firecrawl ran 47 searches and 100 scrapes, kept 40 pages and used 349 credits =
  fresh/set/crawl_log_eval.json queries, scraped, documents and credits_total; GLM-5.3 on Nebius wrote the items in 98
  calls and 498,763 tokens = fresh/set/usage.jsonl, the rows with service nebius, prompt and completion tokens summed
- pinned dataset revisions: openai/gsm8k 740312ad, cais/mmlu c30699e8, google/IFEval 966cd895 and
  gorilla-llm/Berkeley-Function-Calling-Leaderboard 61fc0608 = competition/grounded/build_general_items.py;
  NousResearch/hermes-function-calling-v1 dae3e1d2 and allenai/tulu-3-sft-mixture b14afda6 =
  competition/grounded/build_replay_prompts.py
