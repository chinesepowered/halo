competition/results/ft-nemotron/README.txt

Where each number of competition/submission.yaml comes from. Paths are relative to this folder. Every eval score is
  on eval_items_v2.jsonl (581 items, sha256 83c309803d66dd6a...), the mean over sampling seeds 0, 1 and 2.

Scorer: every grounded number is the runs' saved replies rescored on CPU with competition/grounded at 5713b61, whose
  scorer counts an abstention as well formed only when its optional second sentence cites a passage the documents
  hold, as the prompt asks. Each <step>.report.log and <step>.summary.json is eval_report.py over the run directory,
  as hfjobs_eval.py's report step runs it on the standard and hard items; each metrics.json holds scoring.py
  --replies' per_seed, summary and items over the run's replies, with the run block the job wrote; each bootstrap
  report is paired_bootstrap.py over the two runs' replies. Run with the scorer before 5713b61, the same commands
  reproduce the jobs' own files byte for byte. The thinking-off and thinking-on bases change; the three tuned runs
  score as before, since the new rule fails none of their abstentions.

Rounding (AGENTS.md: never round a result in the participant's favour): the tuned side of a point rounds against us
  (higher-is-better down, output tokens and latency up); a baseline rounds against us too (higher-is-better up,
  tokens and latency down); in the general check fewer output tokens is the failure, so the tuned side rounds down
  and the base side up; a bootstrap lead and its interval bounds round down. A seed standard deviation rounds up
  for the tuned side and down for a baseline, and a general-check paired standard error rounds up beside a gain and
  down beside a drop. An attribution judge's share of unsupported sentences rounds like tokens (up for the tuned
  side, down for a baseline) and its share of answers fully supported like a score; two judges' agreement and Cohen's
  kappa round down; costs are to the nearest cent. Float noise below 1e-9 is cleared before rounding.

Folders
- partner-base-nemotron/: the base with thinking off, the headline baseline: report, summary, eval.py metrics.json,
  meta.json (step seconds), and the job's saved replies, replies_seed0.jsonl to replies_seed2.jsonl.
- partner-base-nemotron-think/: the base with thinking on, same layout without the replies. job/on.summary.json is
  the job's own summary, scored before 5713b61.
- nemotron-tuned/: first run, teacher rows only, one epoch (ablation).
- nemotron-tuned-replay/: teacher and replay rows, one epoch (ablation).
- nemotron-tuned-replay-2ep/: the entry: the same rows, two epochs, with the job's saved replies (replies_seed0.jsonl
  to replies_seed2.jsonl).
- grpo/: two offline GRPO passes on top of the entry, which did not ship (section "GRPO round" below).
- nemotron-general/, nemotron-general-replay/, nemotron-general-replay-2ep/: general check of each run: base and
  tuned metrics.json from one job and general_check.py compare's output.
- bootstrap/: paired_bootstrap.py reports: 581 items in 165 bundles, 10,000 draws, seed 0.
- judge-nebius/: DeepSeek-V4-Pro on Nebius Token Factory judging seed 0's answers to answerable items (judge_attribution.py): per run its verdicts, log and report.
- judge-meta/: Muse Spark 1.3 on Meta's API (base URL https://api.meta.ai/v1, model muse-spark-1.3), a second judge of
  the same seed-0 answers of the thinking-on base and the entry, run on Dec 9 with the same judge_attribution.py and
  rubric at its default 4,000-token output budget, pricing calls at --price-in 1.25 --price-out 4.25 (USD per million
  tokens): per run its verdicts, report, log and usage ledger (<run>_ledger.jsonl), named as in judge-nebius/ (the
  run wrote the thinking-on base's files as base_*). Every verdict's answer_sha256 equals that of DeepSeek-V4-Pro's
  verdict on the same item, 426 of 426 and 427 of 427, so both judges read the same answers. Both runs were stopped,
  after 119 and 109 answers, and resumed: each log covers the resumed run, and each ledger every call of both. The
  thinking-on base's ledger holds 451 calls, one more than its report's 450, because the stopped run had made the
  first try of an answer the resumed run sent again; the entry's holds its report's 450.
  <run>_two_judges_report.json is judge_attribution.py report over judge-nebius/<run>_seed0_*.jsonl and
  judge-meta/<run>_seed0_*.jsonl, which adds the two judges' agreement on the answers both rated.
- fresh/: the fresh-items check, 199 items written after training from 39 pages of Dec 3-4, 2026 (sha256
  5289f9d443b02218...; the dataset publishes the file as fresh/fresh_items_dec3-4.jsonl, config fresh_eval). One Modal
  job on one H200 ran off, on, tuned on 200 items with the headline flags; job/ keeps its meta.json, eval logs,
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
- result.baseline 11.4: the first point below.
- result.value 94.6: the first point below.

result.points (manifest value = unrounded source value, rounded as stated)
[1] grounded score
    baseline 11.4 = partner-base-nemotron/default.summary.json subsets.all.summary.grounded_score.mean = 11.3891,
      rounded up
    value 94.6 = nemotron-tuned-replay-2ep/tuned.summary.json subsets.all.summary.grounded_score.mean = 94.6163,
      rounded down
[2] content score (grounded score minus the well-formed check, so uncited sentences, bracket form, an abstention's added sentences and leftover chat markup pass; answers still need the gold answer, a gold citation and no missing id, abstentions the exact opening sentence)
    baseline 16.7 = partner-base-nemotron/default.summary.json subsets.all.summary.content_score.mean = 16.6831,
      rounded up
    value 94.8 = nemotron-tuned-replay-2ep/tuned.summary.json subsets.all.summary.content_score.mean = 94.8833,
      rounded down
[3] exact abstention on the 147 unanswerable and near-miss items, %
    baseline 21.8 = partner-base-nemotron/default.summary.json subsets.all.summary.abstain_exact.mean x 100 =
      21.7687, rounded up
    value 96.3 = nemotron-tuned-replay-2ep/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 =
      96.3719, rounded down
[4] answerable items correct, %
    baseline 11.6 = partner-base-nemotron/default.summary.json subsets.all.summary.answerable_correct.mean x 100 =
      11.5975, rounded up
    value 93.3 = nemotron-tuned-replay-2ep/tuned.summary.json subsets.all.summary.answerable_correct.mean x 100 =
      93.3948, rounded down
[5] citation precision, %
    baseline 91.1 = partner-base-nemotron/default.summary.json subsets.all.summary.citation_precision.mean x 100 =
      91.0564, rounded up
    value 94.5 = nemotron-tuned-replay-2ep/tuned.summary.json subsets.all.summary.citation_precision.mean x 100 =
      94.5725, rounded down
[6] citation recall, %
    baseline 10.1 = partner-base-nemotron/default.summary.json subsets.all.summary.citation_recall.mean x 100 =
      10.0230, rounded up
    value 90.7 = nemotron-tuned-replay-2ep/tuned.summary.json subsets.all.summary.citation_recall.mean x 100 =
      90.7834, rounded down
[7] format compliance, %
    baseline 13.8 = partner-base-nemotron/default.summary.json subsets.all.summary.format_ok.mean x 100 = 13.7120,
      rounded up
    value 99.5 = nemotron-tuned-replay-2ep/tuned.summary.json subsets.all.summary.format_ok.mean x 100 = 99.5984,
      rounded down
[8] output tokens per reply (lower is better; the base answers in a few words without citations)
    baseline 13.6 = partner-base-nemotron/default.summary.json subsets.all.summary.mean_output_tokens.mean =
      13.6804, rounded down
    value 39.4 = nemotron-tuned-replay-2ep/tuned.summary.json subsets.all.summary.mean_output_tokens.mean =
      39.3907, rounded up
[9] latency per reply in seconds, one request at a time (lower is better; slower with the adapter)
    baseline 0.07 = partner-base-nemotron/default.summary.json run.latency.mean_seconds = 0.0709, rounded down
    value 0.21 = nemotron-tuned-replay-2ep/tuned.summary.json run.latency.mean_seconds = 0.2064, rounded up
[10] grounded score, baseline the base with thinking on (enable_thinking true)
    baseline 75.8 = partner-base-nemotron-think/on.summary.json subsets.all.summary.grounded_score.mean = 75.7827,
      rounded up
    value 94.6 = nemotron-tuned-replay-2ep/tuned.summary.json subsets.all.summary.grounded_score.mean = 94.6163,
      rounded down
[11] output tokens per reply, baseline the base with thinking on (lower is better)
    baseline 1029 = partner-base-nemotron-think/on.summary.json subsets.all.summary.mean_output_tokens.mean =
      1029.2737, rounded down
    value 39.4 = nemotron-tuned-replay-2ep/tuned.summary.json subsets.all.summary.mean_output_tokens.mean =
      39.3907, rounded up
[12] latency per reply in seconds, baseline the base with thinking on (lower is better)
    baseline 2.27 = partner-base-nemotron-think/on.summary.json run.latency.mean_seconds = 2.2772, rounded down
    value 0.21 = nemotron-tuned-replay-2ep/tuned.summary.json run.latency.mean_seconds = 0.2064, rounded up
[13] general check, math (GSM8K, 150 items), %
    baseline 92.5 = nemotron-general-replay-2ep/base/metrics.json summary.math.mean x 100 = 92.4444, rounded up
    value 93.1 = nemotron-general-replay-2ep/tuned/metrics.json summary.math.mean x 100 = 93.1111, rounded down
[14] general check, knowledge (MMLU, 200 items), %
    baseline 81.4 = nemotron-general-replay-2ep/base/metrics.json summary.knowledge.mean x 100 = 81.3333, rounded
      up
    value 82.5 = nemotron-general-replay-2ep/tuned/metrics.json summary.knowledge.mean x 100 = 82.5000, rounded
      down
[15] general check, instruction following (IFEval, 120 items), %
    baseline 75.9 = nemotron-general-replay-2ep/base/metrics.json summary.instruction_following.mean x 100 =
      75.8333, rounded up
    value 74.4 = nemotron-general-replay-2ep/tuned/metrics.json summary.instruction_following.mean x 100 = 74.4444,
      rounded down
[16] general check, tool use (BFCL simple, 60 items), %
    baseline 76.7 = nemotron-general-replay-2ep/base/metrics.json summary.tool_use.mean x 100 = 76.6667, rounded up
    value 92.2 = nemotron-general-replay-2ep/tuned/metrics.json summary.tool_use.mean x 100 = 92.2222, rounded down
[17] general check, output tokens per reply
    baseline 244.2 = nemotron-general-replay-2ep/base/metrics.json summary.mean_output_tokens.mean = 244.1138,
      rounded up
    value 226.6 = nemotron-general-replay-2ep/tuned/metrics.json summary.mean_output_tokens.mean = 226.6893,
      rounded down
[18] ablation, teacher rows only, one epoch: grounded score
    baseline 11.4 = partner-base-nemotron/default.summary.json subsets.all.summary.grounded_score.mean = 11.3891,
      rounded up
    value 93.9 = nemotron-tuned/tuned.summary.json subsets.all.summary.grounded_score.mean = 93.9726, rounded down
[19] ablation, teacher rows only, one epoch: exact abstention, %
    baseline 21.8 = partner-base-nemotron/default.summary.json subsets.all.summary.abstain_exact.mean x 100 =
      21.7687, rounded up
    value 95.4 = nemotron-tuned/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 95.4649, rounded
      down
[20] ablation, teacher rows only, one epoch: general check math, %
    baseline 92.7 = nemotron-general/base/metrics.json summary.math.mean x 100 = 92.6667, rounded up
    value 90.6 = nemotron-general/tuned/metrics.json summary.math.mean x 100 = 90.6667, rounded down
[21] ablation, teacher rows only, one epoch: general check knowledge, % (clear drop)
    baseline 81.5 = nemotron-general/base/metrics.json summary.knowledge.mean x 100 = 81.5000, rounded up
    value 77.1 = nemotron-general/tuned/metrics.json summary.knowledge.mean x 100 = 77.1667, rounded down
[22] ablation, teacher rows only, one epoch: general check instruction following, %
    baseline 74.8 = nemotron-general/base/metrics.json summary.instruction_following.mean x 100 = 74.7222, rounded
      up
    value 75.0 = nemotron-general/tuned/metrics.json summary.instruction_following.mean x 100 = 75.0000, rounded
      down
[23] ablation, teacher rows only, one epoch: general check tool use, %
    baseline 76.2 = nemotron-general/base/metrics.json summary.tool_use.mean x 100 = 76.1111, rounded up
    value 95.0 = nemotron-general/tuned/metrics.json summary.tool_use.mean x 100 = 95.0000, rounded down
[24] ablation, teacher rows only, one epoch: general check output tokens per reply
    baseline 237.1 = nemotron-general/base/metrics.json summary.mean_output_tokens.mean = 237.0673, rounded up
    value 173.0 = nemotron-general/tuned/metrics.json summary.mean_output_tokens.mean = 173.0774, rounded down
[25] ablation, teacher and replay rows, one epoch: grounded score
    baseline 11.4 = partner-base-nemotron/default.summary.json subsets.all.summary.grounded_score.mean = 11.3891,
      rounded up
    value 87.4 = nemotron-tuned-replay/tuned.summary.json subsets.all.summary.grounded_score.mean = 87.4845,
      rounded down
[26] ablation, teacher and replay rows, one epoch: exact abstention, %
    baseline 21.8 = partner-base-nemotron/default.summary.json subsets.all.summary.abstain_exact.mean x 100 =
      21.7687, rounded up
    value 85.4 = nemotron-tuned-replay/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 85.4875,
      rounded down
[27] ablation, teacher and replay rows, one epoch: general check math, %
    baseline 93.2 = nemotron-general-replay/base/metrics.json summary.math.mean x 100 = 93.1111, rounded up
    value 92.8 = nemotron-general-replay/tuned/metrics.json summary.math.mean x 100 = 92.8889, rounded down
[28] ablation, teacher and replay rows, one epoch: general check knowledge, %
    baseline 81.7 = nemotron-general-replay/base/metrics.json summary.knowledge.mean x 100 = 81.6667, rounded up
    value 81.0 = nemotron-general-replay/tuned/metrics.json summary.knowledge.mean x 100 = 81.0000, rounded down
[29] ablation, teacher and replay rows, one epoch: general check instruction following, %
    baseline 75.9 = nemotron-general-replay/base/metrics.json summary.instruction_following.mean x 100 = 75.8333,
      rounded up
    value 77.2 = nemotron-general-replay/tuned/metrics.json summary.instruction_following.mean x 100 = 77.2222,
      rounded down
[30] ablation, teacher and replay rows, one epoch: general check tool use, %
    baseline 76.2 = nemotron-general-replay/base/metrics.json summary.tool_use.mean x 100 = 76.1111, rounded up
    value 92.7 = nemotron-general-replay/tuned/metrics.json summary.tool_use.mean x 100 = 92.7778, rounded down
[31] ablation, teacher and replay rows, one epoch: general check output tokens per reply
    baseline 236.0 = nemotron-general-replay/base/metrics.json summary.mean_output_tokens.mean = 235.9843, rounded
      up
    value 225.9 = nemotron-general-replay/tuned/metrics.json summary.mean_output_tokens.mean = 225.9038, rounded
      down
[32] fresh items (199, documents of Dec 3-4): grounded score, baseline the base with thinking off
    baseline 11.6 = fresh/off.summary.json subsets.all.summary.grounded_score.mean = 11.5004, rounded up
    value 92.1 = fresh/tuned.summary.json subsets.all.summary.grounded_score.mean = 92.1423, rounded down
[33] fresh items (199, documents of Dec 3-4): grounded score, baseline the base with thinking on
    baseline 74.1 = fresh/on.summary.json subsets.all.summary.grounded_score.mean = 74.0846, rounded up
    value 92.1 = fresh/tuned.summary.json subsets.all.summary.grounded_score.mean = 92.1423, rounded down
[34] fresh items: output tokens per reply, baseline the base with thinking on (lower is better)
    baseline 1097.8 = fresh/on.summary.json subsets.all.summary.mean_output_tokens.mean = 1097.8392, rounded down
    value 38.4 = fresh/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 38.3585, rounded up

[35] attribution judge, DeepSeek-V4-Pro on Nebius: % of judged sentences unsupported by their cited passages, seed 0, baseline the base with thinking off (lower is better); 375 of the base's 380 unsupported sentences are in answers that cite no passage, and in answers that cite one the base has 8.6% unsupported and the tuned model 6.2%
    baseline 87.5 = judge-nebius/base-think-off_report.json runs.default/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 87.5576, rounded down
    value 6.2 = judge-nebius/entry_report.json runs.tuned/adapter.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 6.1896, rounded up
    label: 375 of the base's 380 unsupported sentences are in answers that cite no passage, and in answers that cite
      one 8.6 (down from 8.6207) for the base against 6.2 (up from 6.1896) for the tuned model = the verdicts of
      judge-nebius/base-think-off_seed0_*.jsonl and entry_seed0_*.jsonl joined by item id to seed 0 of
      partner-base-nemotron/metrics.json and nemotron-tuned-replay-2ep/metrics.json items, cited empty or not
      (writeup_counts.py)

[36] attribution judge, DeepSeek-V4-Pro on Nebius: % of judged sentences unsupported by their cited passages, seed 0, baseline the base with thinking on (lower is better); 51 of the base's 82 unsupported sentences are in answers that cite no passage, and in answers that cite one the base has 7.6% unsupported and the tuned model 6.2%
    baseline 17.9 = judge-nebius/base-think-on_report.json runs.on/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 17.9039, rounded down
    value 6.2 = judge-nebius/entry_report.json runs.tuned/adapter.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 6.1896, rounded up
    label: 51 of the base's 82 unsupported sentences are in answers that cite no passage, and in answers that cite one
      7.6 (down from 7.6167) for the base against 6.2 (up from 6.1896) for the tuned model = the verdicts of
      judge-nebius/base-think-on_seed0_*.jsonl joined by item id to seed 0 of partner-base-nemotron-think/metrics.json
      items, as for [35] (writeup_counts.py)

Numbers in notes and elsewhere with a staged source
- bootstrap lead over the thinking-off base: +83.2, 95% interval 80.6 to 85.7 =
  bootstrap/bootstrap_nemotron-baseoff_vs_2ep.json metrics.grounded_score.difference 83.2273, difference_ci
  [80.6344, 85.7244], each rounded down
- bootstrap lead over the thinking-on base: +18.8, 95% interval 15.4 to 22.3 =
  bootstrap/bootstrap_nemotron-baseon_vs_2ep.json metrics.grounded_score.difference 18.8337, difference_ci
  [15.4553, 22.3369], each rounded down
- bootstrap lead over the one-epoch replay run: +7.1, 95% interval 5.1 to 9.2 =
  bootstrap/bootstrap_replay1ep-vs-2ep.json metrics.grounded_score.difference 7.1319, difference_ci [5.1719,
  9.2129], each rounded down
- bootstrap lead over the run without replay: +0.6, 95% interval -0.7 to 1.9 =
  bootstrap/bootstrap_teacheronly-vs-2ep.json metrics.grounded_score.difference 0.6437, difference_ci [-0.6579,
  1.9785], each rounded down
- base run: 245 s = partner-base-nemotron/meta.json, step 'default' seconds
- thinking-on run: 420 s = partner-base-nemotron-think/meta.json, step 'on' seconds
- adapter run: 291 s = nemotron-tuned-replay-2ep/meta.json, step 'tuned' seconds
- seed std 2.0 (base, down) and 0.8 (entry, up); unrounded means 11.3891 and 94.6163 =
  partner-base-nemotron/default.summary.json, nemotron-tuned-replay-2ep/tuned.summary.json,
  subsets.all.summary.grounded_score
- the sentence anywhere in a reply: 21.8% (base, up) and 96.3% (entry, down), the same as exact abstention =
  partner-base-nemotron/default.summary.json and nemotron-tuned-replay-2ep/tuned.summary.json,
  subsets.all.summary.abstain_anywhere.mean x 100 = 21.7687 and 96.3719
- thinking-on base: 38 of 1,743 replies cut at 4,096 tokens = partner-base-nemotron-think/on.summary.json,
  run.truncated_replies
- limitations: instruction following 1.4 below the base at paired SE 2.2, tool use +15.5 =
  nemotron-general-replay-2ep/{base,tuned}/metrics.json, nemotron-general-replay-2ep/compare.txt,
  summary.<task>.mean; paired SE from general_check.py compare
- fresh items, bootstrap lead over the thinking-off base: +80.6, 95% interval 76.3 to 84.7 =
  fresh/bootstrap_base-off_vs_entry.json metrics.grounded_score.difference 80.6418, difference_ci [76.3367, 84.7486],
  each rounded down
- fresh items, bootstrap lead over the thinking-on base: +18.0, 95% interval 12.8 to 23.5 =
  fresh/bootstrap_base-on_vs_entry.json metrics.grounded_score.difference 18.0577, difference_ci [12.8769, 23.5123],
  each rounded down
- fresh items, the leads with the dropped item kept (the job's 200 items): +80.4 (76.1 to 84.5) over the
  thinking-off base and +17.7 (12.5 to 23.2) over the thinking-on base =
  fresh/job/bootstrap_base-{off,on}_vs_entry_200.json metrics.grounded_score.difference 80.4702 and 17.7743,
  difference_ci [76.1607, 84.5348] and [12.5604, 23.2799], each rounded down
- fresh items, output tokens per reply of the thinking-off base: 13.1 (down) = fresh/off.summary.json
  subsets.all.summary.mean_output_tokens.mean = 13.1558
- conflict replies that name the prior belief beside the documents' answer: 19 of 120, none giving it instead =
  nemotron-tuned-replay-2ep/metrics.json items, kind conflict, prior_mentioned and adopted_prior
- the one-epoch replay run against the first run: 6.5 points lost, 4.9 of them in the abstention half (nearest;
  6.4882 and 4.8753) = nemotron-tuned/tuned.summary.json and nemotron-tuned-replay/tuned.summary.json
  subsets.all.kinds.<kind>.strict.mean weighted by items, x 50 per half
- fresh items, output tokens per reply: tuned 38.4 (up), thinking-on base 1,097.8 (down) = fresh/tuned.summary.json,
  fresh/on.summary.json subsets.all.summary.mean_output_tokens.mean = 38.358, 1097.839
- fresh items, how the set was made: 39 pages = fresh/set/split_report_eval.json documents (40 kept by the crawl,
  fresh/set/crawl_log_eval.json documents, less one that retells an original eval page,
  fresh/set/crawl_filter_report.json); 87% and 82% kept = fresh/set/items_eval.report.json kept_after_checks /
  generated = 180 / 207 = 0.8696 and fresh/set/items_hard_eval.report.json 180 / 219 = 0.8219; the 6,000-token cap =
  make_items.py --max-tokens default, which 3 default-effort calls reached with no reply (fresh/set/usage.jsonl,
  purpose generate:eval, completion_tokens 6000); 200 items run and 199 scored, 86 bundles =
  fresh/set/fresh_items.report.json selected, final; no overlap = fresh/overlap_check.json, every count 0
  (shared_doc_ids, shared_urls, near_duplicates, same_story_pairs, repeated_questions, similar_questions)
- second attribution judge, Muse Spark 1.3 on Meta's API, seed 0: sentences unsupported 17.0% for the thinking-on
  base (down; 17.0843) and 6.3% for the tuned model (up; 6.2500) = judge-meta/<run>_report.json
  runs.<run>.judges.muse-spark-1.3.unsupported x 100; in answers that cite a passage 7.6% (down; 7.6142) and 6.3%
  (up; 6.2500) = judge-meta/<run>_seed0_muse-spark-1.3.jsonl joined by item id to seed 0 of each run's metrics.json,
  as for [36] (writeup_counts.py); answers fully supported 81.6% (up; 81.5534) and 90.3% (down; 90.3614) =
  fully_supported x 100; beside DeepSeek-V4-Pro's 17.9%, 6.2%, 7.6% and 6.2% (point [36] and its label)
- answers it left without a verdict: 14 of the thinking-on base's 426 and 12 of the tuned model's 427 =
  judge-meta/<run>_report.json unparsed and replies; each took 2 calls and 8,000 output tokens, both tries at the
  default 4,000-token budget (judge_attribution.py --max-tokens) with no verdict text = those records' calls,
  completion_tokens and unparsed (no_content)
- agreement on the answers both judges rated, 412 and 415: 98.6% and 97.9% of the sentences (down; 98.6333 and
  97.9839), Cohen's kappa 0.95 and 0.87 (down; 0.9553 and 0.8724) = judge-meta/<run>_two_judges_report.json
  runs.<run>.agreement sentence_agreement x 100 and sentence_kappa
- Muse Spark's two runs: 901 calls and $6.68 (6.6768) = the rows of judge-meta/{base-think-on,entry}_ledger.jsonl,
  451 and 450, and their prompt and completion tokens at $1.25 and $4.25 per million, $3.43 (3.4285) and $3.25
  (3.2483); the reports count the calls behind their verdicts, 450 and 450, and $3.4107 and $3.2483

Not staged: the HuggingFace Jobs counts, minutes and dollars (its job listing), replay row counts and the
  zero-adapter check come from the team's run records and the dataset's report files, not staged here.

GRPO round (Dec 4, after the fresh items: two offline GRPO passes on top of the entry, on Modal; neither shipped)
- grpo/modal_billing.json: the round's ten jobs in Modal's billing report for Dec 4 (modal billing report --for today
  --json), each with its run label, what it ran and its cost, $13.91 in all. They are the two samplings, a smoke
  test, a first launch of pass 1 stopped before any checkpoint when the runs dataset's storage filled
  (nemotron-grpo-p1), pass 1 (nemotron-grpo-p1b), pass 2 on top of it (nemotron-grpo-p2), each pass's eval beside the
  shipped adapter in one job, and pass 2's general check and fresh-items job. grpo/runs/<label>/meta.json holds each
  job's steps and seconds. The round's recipe, offline-grpo-nemotron-3.5-lightning-grounded.yaml, is not on this
  branch.
- grpo/bootstrap/: paired_bootstrap.py, 10,000 draws, seed 0, seeds 0-2 per side; base is the shipped adapter and ours
  the pass, scored in the same job. p1b_vs_shipped-samejob.json: pass 1 minus the entry +0.4645, 95% interval
  [-0.3213, 1.2478]; p2_vs_shipped-samejob.json: pass 2 minus the entry +0.4663, [-0.4482, 1.3995]; on the 199 fresh
  items, p2_vs_fresh-shipped-samejob.json: +1.5488, [-0.1671, 3.3810]. These are leads over the entry, so the
  write-up and the manifest round them and their bounds up: +0.5 (-0.3 to 1.3), +0.5 (-0.4 to 1.4) and +1.6 (-0.1 to
  3.4). A pass ships only when the lower bound on the eval is above zero, and neither's is.

Retrain check (Dec 7: the fine-tuning command, run again from a clean checkout)
- retrain/train_meta.json: finetune.command as committed on Dec 7, from a clean checkout of this branch on one H200 on
  Modal in public.ecr.aws/whitecircle/halo:hopper-1.3.0, as run nemotron-retrain-check-r2. It took 3,895 s, the model
  download included. It wrote its checkpoints under checkpoints/; the command now writes everything under
  /tmp/grounded-train, a form the ft-hf and ft-mistral retrains of Dec 8 ran end to end.
- retrain/sft_trainer_state.json against retrain/shipped_sft_trainer_state.json, from the shipped run
  nemotron-sft-replay-2ep: the same rows in the same order, 258 steps, every step's token count equal and step 1's
  loss 0.7751 in both; later steps drift apart, since GPU kernels are not deterministic.
- retrain/eval_meta.json and retrain/{shipped,retrained}.summary.json: the shipped adapter, run
  nemotron-sft-replay-2ep, and the retrained one in one Modal job on one H200, on eval_items_v2.jsonl at seeds 0, 1
  and 2 with the eval's default flags and --latency-probe 20: grounded score 95.0 for the shipped adapter and 94.9 for
  the retrained one, each rounded down from 95.0369 and 94.9638.
- retrain/bootstrap_shipped_vs_retrained.json: paired_bootstrap.py over both runs' replies, 581 items in 165 bundles,
  10,000 draws, seed 0: retrained minus shipped -0.1, 95% interval -0.8 to 0.6 (-0.0731, [-0.7540, 0.6034], each
  rounded down); the interval includes zero.

Counts the write-up derives (python3 competition/results/ft-nemotron/writeup_counts.py prints each, rounded as above)
- eval items by kind: 178 single, 81 multi and 72 unanswerable of the 331 standard items, 100 single, 35 bridge, 40
  conflict and 75 near-miss of the 250 hard ones = subsets.{standard,hard}.kinds.<kind>.items of any summary.json
- per-item records, <run>/metrics.json items over seeds 0-2: the thinking-off base cites no passage in 1,140 of its
  1,302 replies to answerable items and cites one in 162. The thinking-on base misses 204: 167 hold the gold answer
  (103 cite no passage, 62 cite no gold passage, 2 cite a missing id), 29 lack it and 8 abstain. The tuned model
  misses 86: 39 lack the gold answer, 23 cite no gold passage, 21 abstain and 3 cite a missing id. Of the 441
  replies to abstention items the thinking-on base opens 363 with the sentence; of the other 78, 4 give it later, 35
  cite a passage and 39 cite nothing. The tuned model opens 425, and its other 16 cite a passage. The one-epoch
  replay run has 65 wrong replies to abstention items, 64 of them without the sentence
- subsets.all.summary of <run>/<step>.summary.json (thinking off, thinking on, tuned): gold_containment 97.3, 97.2,
  95.3; sentence_citation_rate 12.1, 86.1, 99.6; false_abstain 0.0, 0.6, 1.7; for the thinking-on base content_score
  83.4, answerable_correct 84.4, abstain_exact 82.4, citation_precision 89.7, citation_recall 76.3 and grounded score
  std 1.1; kinds.near_miss.strict 7.2, 53.8, 93.3; the hard and standard subsets' grounded score 63.2 and 87.2 for
  the thinking-on base, 92.6 and 96.4 for the tuned model
- a twenty-sixth of the tokens: 1,029.2737 / 39.3907 = 26.13, rounded down to 26
- judge, seed 0: DeepSeek-V4-Pro judged 433, 426 and 427 answers, of which 376, 43 and 0 cite no passage (verdicts
  joined to seed 0 of each run's metrics.json, as under [35]); answers fully supported 11.8, 79.4 and 88.7 =
  judge-nebius/<run>_report.json fully_supported x 100; this entry's three runs took 1,291 calls and $2.89 =
  calls and usd summed over the three reports, $0.68, $1.13 and $1.08 a run (0.6772, 1.1294 and 1.0835)
- second judge: Muse Spark judged 412 of the thinking-on base's 426 answers and 415 of the tuned model's 427; 41 of
  the base's 412 cite no passage and hold 45 of its 75 unsupported sentences, joined the same way. On the answers
  both judges rated they split on 6 of the base's 439 sentences (4 partial for DeepSeek-V4-Pro and supported for
  Muse Spark, 1 supported and partial, 1 supported and unsupported) and 10 of the tuned model's 496 (6, 2 and 2),
  and every sentence DeepSeek-V4-Pro rates unsupported Muse Spark rates unsupported too = both verdict files joined
  by item id and answer_sha256. Muse Spark wrote 1,575 and 1,475 output tokens a call, 98.0% and 97.7% of them
  reasoning, 3.9 and 4.1 times DeepSeek-V4-Pro's on the same run = completion and reasoning tokens over the rows of
  judge-meta/<run>_ledger.jsonl, against completion_tokens over calls in judge-nebius/<run>_report.json
- fresh items, fresh/{off,on,tuned}.summary.json: content score 16.4, 80.4, 92.3; abstention on the 55 near-miss and
  unanswerable items 80.0 (thinking on) and 90.3 (tuned); near-miss replies opened with the sentence 65.5 and 85.1
- general check, change and paired standard error as general_check.py compare takes them, rounded as above: the
  entry's job math +0.6 (1.1), knowledge +1.1 (1.2), instruction following -1.4 (2.2), tool use +15.5 (4.2); the
  first run's knowledge -4.4 (1.6) and the one-epoch replay run's -0.7 (1.3) = nemotron-general*/{base,tuned}/
  metrics.json items. The first run's MMLU replies fell from 143.3 to 91.3 output tokens on average = items of task
  knowledge in nemotron-general/{base,tuned}/metrics.json. In the entry's job the base answers 33 of its 180 tool
  replies without a call and the tuned model 7, and 9 and 7 calls carry wrong arguments = items of task tool_use in
  nemotron-general-replay-2ep/{base,tuned}/metrics.json, parsed empty, or parsed and not correct
- the abstentions' share of the rows, 24.1% for the teacher rows and 17.4% for the mix = 727 / 3,016 and 727 / 4,184,
  the row counts in the manifest's notes
- the shipped run's trainer time, 3,435 s = retrain/shipped_sft_trainer_state.json log_history train_runtime at step
  258
- Modal job seconds on one H200: fresh items 788 = fresh/job/meta.json seconds; retrain eval 520 =
  retrain/eval_meta.json seconds
- GLM-5.3 on Nebius wrote the fresh items in 98 calls and 498,763 tokens = fresh/set/usage.jsonl, the rows with
  service nebius, prompt and completion tokens summed
- the keyword check on the 441 replies to the 147 abstention items: a reply that metrics.json does not mark abstained
  declines in its own words when its first sentence, up to the first . ! or ?, matches writeup_counts.py's DECLINE
  pattern, and answers otherwise. The thinking-off base: 96 open with the sentence, 118 decline in their own words,
  214 decline in any wording, 227 answer; the entry: 425, 1, 426 and 15 = <run>/replies_seed<N>.jsonl joined by item
  id and seed to <run>/metrics.json items
- the thinking-on base's 38 replies cut at 4,096 tokens counted correct and well formed: grounded score 78.9 at most
  (78.8914, up) = partner-base-nemotron-think/metrics.json items whose output_tokens equal the run's max_tokens, each
  seed's two halves taken as scoring.summarize takes them, then the mean over seeds
- the thinking-on base's content score with its replies to abstention items counted as declines: 88.2 (88.1976, up)
  when the 4 that give the sentence later and the 39 that cite nothing count, 92.2 (92.1659, up) when all 78 that do
  not open with it count, against the tuned model's 94.8 = the same records (abstained_anywhere, cited), as above
- the scorer before 5713b61: grounded score 80.3 for the thinking-on base (80.2044, up) =
  partner-base-nemotron-think/job/on.summary.json subsets.all.summary.grounded_score.mean, and 94.6 for the entry
  (94.6163, down), whose job's own summary is nemotron-tuned-replay-2ep/tuned.summary.json unchanged
- Modal, one H200 a job: the GRPO round's 10 jobs took 7,662 s and $13.91, and with the fresh-items job, the retrain check's two jobs and the Dec 11 trial's job Modal ran 14 jobs in
  13,341 s, about 3.7 hours = grpo/runs/<label>/meta.json seconds, grpo/modal_billing.json cost, fresh/job/meta.json,
  retrain/{train,eval}_meta.json and real-applications-more/runs/realapp-ftnemotron-20261211/meta.json seconds

Real-application trial (real-applications/ and real-applications-more/, Dec 11; the write-up's "Tried on this week's news")
- The questions and bundles are the first trial's, committed in our working repository at 2026-12-11 03:03:42 UTC
  (real-applications/README.md) before any search or model run. These runs started at 03:56 UTC, and their reading
  rules were committed at 04:04:47 UTC, before any reply was fetched (real-applications-more/README.md, which also
  lists the conventions set after reading). The replies were read by Claude Code, an AI agent, beside the judge.
  This copy of real-applications/ is that repository's commit 215580a, with results.md's Spend section no longer
  naming our Modal workspace; real-applications-more/ is its commit 59730ff. In both folders, README.md and
  results.md open with a note that Claude Code, an AI agent, read the replies; no person did.
- 16 registered bundles, 8 holding an answer and 8 none = real-applications/bundle_assessment.jsonl
- the entry: 7 answered, 8 with the fixed sentence, 1 declined in its own words; 7 of 7 answers with every sentence cited,
  6 supported; 16 right calls. The base: 11 answered, 3 with the fixed sentence, 2 in its own words; 6 of 11
  cited, 4 supported; 13 right calls = real-applications-more/assessment.jsonl, entry ft-nemotron, bundle
  registered: reply_type, every_sentence_cited and cited_ids_real, all_supported (the judge's verdict, or the reading's
  where judge_and_hand_differ), right_call
- the quoted replies = real-applications-more/replies.jsonl: the base's q11 (Heisman), q14 (Golden Globes) and q13 (Bank of Japan), the entry's q13
