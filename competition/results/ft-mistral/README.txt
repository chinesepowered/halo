competition/results/ft-mistral/README.txt

Where each number of competition/submission.yaml comes from. Paths are relative to this folder. Every eval score is
  on eval_items_v2.jsonl (581 items, sha256 83c309803d66dd6a...), the mean over sampling seeds 0, 1 and 2.

The entry ships the adapter of GRPO pass 1c (run mistral-grpo-p1c): one pass of offline GRPO on the SFT adapter (run
  ministral-sft-rft, round 1 of self-distillation), folded with it into one rank-96 adapter. Below, "the entry" is
  always that adapter, and every number measured on the SFT adapter says so. The files keep the names their jobs
  gave them. Before the GRPO pass the SFT adapter was the entry, so ministral-tuned-rft/,
  general/ministral-general-rft/, fresh/tuned.*, fresh/job/tuned.* and judge-nebius/entry_* hold the SFT adapter's
  runs, and bootstrap/*_rft.json, bootstrap/bootstrap_ministral-r1_vs_r2.json, fresh/bootstrap_base_vs_entry.json
  and fresh/job/bootstrap_base_vs_entry_200.json its bootstraps. In the GRPO pass's jobs cand is the entry and
  shipped the SFT adapter (mistral-grpo-p1c-eval/, fresh/job-grpo/), tuned is the entry in
  general/mistral-grpo-p1c-general/, and in retrain/ shipped is the entry. Both attribution judges' files on the entry
  carry the prefix entry-p1c (judge-nebius/entry-p1c_*, judge-meta/entry-p1c_*).

Scorer: every grounded number is scored by competition/grounded's scorer at 5713b61, which counts an abstention as
  well formed only when its optional second sentence cites a passage the documents hold, as the prompt asks. The
  GRPO pass's jobs ran on a tree that holds it. The earlier jobs' saved replies are rescored on CPU with it: each
  <step>.report.log and <step>.summary.json is eval_report.py over the run directory, as hfjobs_eval.py's report
  step runs it on the standard and hard items; each metrics.json holds scoring.py --replies' per_seed, summary and
  items over the run's replies, with the run block the job wrote (the zero-adapter check's on the 60 items it
  answered); each bootstrap report is paired_bootstrap.py over the two runs' replies. Run with the scorer before
  5713b61, the same commands reproduce those jobs' own files byte for byte. The two bases, the SFT adapter and round
  2 change; runs 1 and 2 score as before, since the new rule fails none of their abstentions. The general checks do
  not use that rule and are as the jobs wrote them. The SFT row builders' reports in rows/ describe the rows as they
  were built, under the scorer before 5713b61, and Not staged, at the end, gives the rows under the current scorer;
  the GRPO passes' row reports (rows/grpo_*) were built under the current scorer.

Rounding (AGENTS.md: never round a result in the participant's favour): every trained run rounds as the entry does,
  the SFT adapter and round 2 included: higher-is-better down, output tokens, latency and lower-is-better shares up;
  a baseline rounds against the trained run it is set against (higher-is-better up, tokens, latency and
  lower-is-better shares down), the base always and the SFT adapter where it is a GRPO pass's baseline in the same
  job; in the general check, where the claim is closeness to the base, output tokens round away from the other side;
  a bootstrap difference and its bounds, and a general-check change, round against the trained run (a lead down, a
  shortfall or a drop to the larger magnitude, a drop's paired standard error down), and the fixed base's difference
  from the malformed-prompt base rounds up, the fixed base being a baseline. An attribution judge's share of answers
  fully supported rounds as a higher-is-better result; two judges' agreement and Cohen's kappa round down; costs are
  to the nearest cent. Float noise below 1e-9 is cleared before rounding.

Folders
- partner-base-ministral3-8b/: the first base eval, on the malformed prompts the tokenizer fix removed: report,
  summary, eval.py metrics.json, meta.json (step seconds).
- ministral-fixed/: the base model (base.*, base/metrics.json), the headline baseline, and run 1, teacher rows only
  (tuned.*, tuned/metrics.json), scored in one job on the fixed prompts.
- ministral-tuned-replay/: run 2, teacher and replay rows at learning rate 5e-5: report, summary, metrics.json,
  meta.json.
- ministral-tuned-rft/: the SFT adapter (round 1 of self-distillation, run ministral-sft-rft), which GRPO pass 1c
  continues: same layout.
- ministral-tuned-r2/: round 2 of self-distillation, an ablation run on Modal: same layout.
- mistral-grpo-p1c-eval/: the entry (cand.*, cand/metrics.json) and the SFT adapter (shipped.*,
  shipped/metrics.json) scored in one Modal job on one H200, with --latency-probe 20; meta.json (step seconds).
- train/mistral-grpo-p1c/: GRPO pass 1c's training job on Modal: meta.json (step seconds), trainer_state.json,
  fold_adapter_config.json (the fold's LoRA config), merge.log, train.log and fold.log.
- ministral-zero-check/: 60 items at seed 0, the base against an all-zero adapter, on the malformed prompts:
  reports, summaries, metrics.json, both runs' replies (the only trace of the 60-of-60 count) and
  compare_replies.py's output.
- general/: general checks, each the base and a trained run in one job: mistral-grpo-p1c-general (the entry, on
  Modal), ministral-general (run 1), ministral-general-replay (run 2), ministral-general-rft (the SFT adapter),
  ministral-general-r2 (round 2, seeds 0-2) and ministral-general-r2-s345 (round 2, seeds 3-5), each with both sides'
  metrics.json, general_check.py compare's output and meta.json. mistral-grpo-p1c-general/compare.txt was committed
  empty and now holds general_check.py compare over its base/ and tuned/metrics.json, run on CPU; the same command
  reproduces the other five jobs' compare.txt byte for byte.
- bootstrap/: paired_bootstrap.py reports: 581 items in 165 bundles, 10,000 draws, seed 0, seeds 0-2 per side.
  *_vs_grpo.json set the entry against the SFT adapter in its job (sft-samejob), the SFT adapter's own run
  (sft-entryrun) and the base; *_vs_grpo_p1.json and *_vs_grpo_p1b.json the two GRPO passes that collapsed against
  the SFT adapter in their jobs; the others pair the runs before the GRPO pass.
- rows/: up to 10 rows of each grounded kind and each replay stratum, verbatim and drawn with seed 0, from the SFT
  stage's 3,256 rows the dataset publishes as ministral_sft, with an index of each row's line in the full file, its
  item or replay-prompt id and kind; the samplers' reports of both rounds' rollouts, the replay sampler's report,
  and the builders' reports of the SFT adapter's rows and mix, run 2's mix and round 2's rows and mix; and
  build_grpo.py's reports of the GRPO rows: grpo_p1c (the entry's, published as ministral_grpo), grpo_p1 and
  grpo_p1b (the two passes that collapsed).
- judge-nebius/: DeepSeek-V4-Pro on Nebius Token Factory judging seed 0's answers to answerable items
  (judge_attribution.py): per run its verdicts, log and report. The runs are the base (base_*), the SFT adapter
  (entry_*, named when the SFT adapter was the entry: seed 0 of ministral-tuned-rft) and the entry (entry-p1c_*: seed
  0 of the run behind mistral-grpo-p1c-eval/cand, judged on Dec 9 with the same script and rubric, at the same
  per-token prices and 4,000-token output budget). That run's log names 425 answers to judge, leaving out 145
  abstentions and 11 answers to unanswerable items, the counts of seed 0 in mistral-grpo-p1c-eval/cand/metrics.json.
- judge-meta/: Muse Spark 1.3 on Meta's API (base URL https://api.meta.ai/v1, model muse-spark-1.3), a second judge
  of the same seed-0 answers of the base and the entry, run on Dec 9 with the same judge_attribution.py and rubric at
  its default 4,000-token output budget, pricing calls at --price-in 1.25 --price-out 4.25 (USD per million tokens):
  per run its verdicts, report, log and usage ledger (<run>_ledger.jsonl), named as in judge-nebius/ (the run wrote
  the entry's files as entry_*). Every verdict's answer_sha256 equals that of DeepSeek-V4-Pro's verdict on the same
  item, 376 of 376 and 425 of 425, so both judges read the same answers. <run>_two_judges_report.json is
  judge_attribution.py report over judge-nebius/<run>_seed0_*.jsonl and judge-meta/<run>_seed0_*.jsonl, which adds
  the two judges' agreement on the answers both rated.
- fresh/: the fresh-items check, 199 items written after the SFT stage and before the GRPO pass, from 39 pages of
  Dec 3-4, 2026 (sha256
  5289f9d443b02218...; the dataset publishes the file as fresh/fresh_items_dec3-4.jsonl, config fresh_eval). One Modal
  job on one H200 ran the base and the SFT adapter (tuned) on 200 items with the headline flags; job/ keeps its
  meta.json, eval logs, eval_report.py output and 200-item bootstraps as the job and the first check wrote them. The
  files at the top rescore the saved replies on CPU without the dropped item (hard_eval-0033-q4, a conflict item
  whose fact, the 2026 Formula 1 champion, a training item teaches): <step>.summary.json and <step>.report.log with
  eval_report.py, bootstrap_*.json with paired_bootstrap.py (199 items in 86 bundles, 10,000 draws, seed 0, seeds
  0-2 per side). job-grpo/ holds a later Modal job on one H200 that ran the entry (cand) beside the SFT adapter
  (shipped) on the 199 items alone, with its meta.json, reports, summaries and metrics.json;
  bootstrap_sft-samejob_vs_grpo.json pairs the two, and bootstrap_base_vs_grpo.json pairs the entry with the base of
  the first job. overlap_check.json is check_overlap.py's report on the 199 items against every training and eval
  file (set/overlap_inputs.txt lists them); set/ holds the crawl log, the split and verification reports, the set's
  report and the generation's usage ledger.
- retrain/: the retrain check of the whole training command (its own section, below).
- grpo-attempt/: GRPO pass 2, which did not ship. sample/mistral-grpo-p2-sample2/: the sampling run's meta.json and the
  sampler's report. train/mistral-grpo-p2/: the training run's meta.json, recipe.yaml (the recipe the job ran), final
  trainer_state.json and the folded adapter's adapter_config.json (fold_adapter_config.json). mistral-grpo-p2-eval/:
  pass 2 as step p2 beside pass 1c, the entry, as step p1c, in one job on eval_items_v2.jsonl: meta.json and, per step,
  its report, summary and metrics.json as the job wrote them; the steps' replies are not staged.
  bootstrap/bootstrap_p1c_vs_p2.json: paired_bootstrap.bootstrap over the two steps' item scores, rebuilt from their
  metrics.json, 10,000 draws, seed 0, seeds 0-2 per side; bootstrap_from_metrics.py recomputes it from the staged files
  and checks it, given the eval item file. scoring.py has not changed since 5713b61 in this branch's history; the jobs'
  code trees are not staged. No meta.json names a platform.

- real-applications/: the trial's protocol and inputs, which all seven entries share (Dec 11): the twenty questions
  written down before any search, the searches, pages and bundles, and ft-meta's and ft-hf's replies; results.md first.
- real-applications-more/: the same items answered by the five other entries, base and tuned, seed 0: the replies,
  the assessment, the judge's verdicts, each job's launch record (runs/) and the tools; README.md gives the commands,
  results.md the results. Section "Real-application trial" below.
result.baseline and result.value
- result.baseline 78.4: the baseline of point [1].
- result.value 93.4: the value of point [1].

result.points (manifest value = unrounded source value, rounded as stated)
Each header copies its point's manifest label. [1] to [21] and [44] measure the entry, GRPO pass 1c. Its base ran in
  earlier jobs: ministral-fixed/ on HuggingFace Jobs, the fresh base (fresh/base.*) in the SFT adapter's fresh job,
  and partner-base-ministral3-8b/ on the malformed prompts; [2] and [21] set the entry against the SFT adapter in the
  same job, and its general check ran the base beside it. [22] to [41] and [71] measure the SFT adapter in its own
  jobs, and their labels start with "SFT adapter (before GRPO pass 1c): "; [42] and [43] are the two GRPO passes that
  collapsed, each against the SFT adapter in its job; [45] to [70] are the SFT ablations, runs 1 and 2 and round 2,
  adapters that did not ship.
[1] grounded score
    baseline 78.4 = ministral-fixed/base.summary.json subsets.all.summary.grounded_score.mean = 78.3721, rounded up
    value 93.4 = mistral-grpo-p1c-eval/cand.summary.json subsets.all.summary.grounded_score.mean = 93.4167, rounded
      down
[2] grounded score, baseline the SFT adapter in the same job
    baseline 91.1 = mistral-grpo-p1c-eval/shipped.summary.json subsets.all.summary.grounded_score.mean = 91.0851,
      rounded up
    value 93.4 = mistral-grpo-p1c-eval/cand.summary.json subsets.all.summary.grounded_score.mean = 93.4167, rounded
      down
[3] content score (grounded score minus the well-formed check, so uncited sentences, bracket form, an abstention's added sentences and leftover chat markup pass; answers still need the gold answer, a gold citation and no missing id, abstentions the exact opening sentence)
    baseline 82.6 = ministral-fixed/base.summary.json subsets.all.summary.content_score.mean = 82.5123, rounded up
    value 93.6 = mistral-grpo-p1c-eval/cand.summary.json subsets.all.summary.content_score.mean = 93.6087, rounded
      down
[4] exact abstention on the 147 unanswerable and near-miss items, %
    baseline 82.8 = ministral-fixed/base.summary.json subsets.all.summary.abstain_exact.mean x 100 = 82.7664, rounded
      up
    value 92.5 = mistral-grpo-p1c-eval/cand.summary.json subsets.all.summary.abstain_exact.mean x 100 = 92.5170,
      rounded down
[5] the abstention sentence anywhere in the reply, ignoring case and punctuation, on the same 147 items, %
    baseline 94.8 = ministral-fixed/base.summary.json subsets.all.summary.abstain_anywhere.mean x 100 = 94.7846,
      rounded up
    value 92.7 = mistral-grpo-p1c-eval/cand.summary.json subsets.all.summary.abstain_anywhere.mean x 100 = 92.7438,
      rounded down
[6] answerable items correct, %
    baseline 82.3 = ministral-fixed/base.summary.json subsets.all.summary.answerable_correct.mean x 100 = 82.2581,
      rounded up
    value 94.7 = mistral-grpo-p1c-eval/cand.summary.json subsets.all.summary.answerable_correct.mean x 100 = 94.7005,
      rounded down
[7] answerable items opened with the abstention sentence, % (lower is better)
    baseline 12.8 = ministral-fixed/base.summary.json subsets.all.summary.false_abstain.mean x 100 = 12.8264, rounded
      down
    value 2.6 = mistral-grpo-p1c-eval/cand.summary.json subsets.all.summary.false_abstain.mean x 100 = 2.5346, rounded
      up
[8] citation precision, %
    baseline 84.1 = ministral-fixed/base.summary.json subsets.all.summary.citation_precision.mean x 100 = 84.0970,
      rounded up
    value 91.9 = mistral-grpo-p1c-eval/cand.summary.json subsets.all.summary.citation_precision.mean x 100 = 91.9533,
      rounded down
[9] citation recall, %
    baseline 84.2 = ministral-fixed/base.summary.json subsets.all.summary.citation_recall.mean x 100 = 84.1014,
      rounded up
    value 89.5 = mistral-grpo-p1c-eval/cand.summary.json subsets.all.summary.citation_recall.mean x 100 = 89.5929,
      rounded down
[10] format compliance, %
    baseline 90.9 = ministral-fixed/base.summary.json subsets.all.summary.format_ok.mean x 100 = 90.8778, rounded up
    value 99.4 = mistral-grpo-p1c-eval/cand.summary.json subsets.all.summary.format_ok.mean x 100 = 99.4836, rounded
      down
[11] bridge items (35) correct and well formed, %
    baseline 30.5 = ministral-fixed/base.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 30.4762, rounded up
    value 77.1 = mistral-grpo-p1c-eval/cand.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 77.1429, rounded
      down
[12] near-miss items (75) correct and well formed, %
    baseline 69.8 = ministral-fixed/base.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 69.7778, rounded
      up
    value 88.0 = mistral-grpo-p1c-eval/cand.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 88.0000,
      rounded down
[13] output tokens per reply (lower is better)
    baseline 46.5 = ministral-fixed/base.summary.json subsets.all.summary.mean_output_tokens.mean = 46.5462, rounded
      down
    value 41.3 = mistral-grpo-p1c-eval/cand.summary.json subsets.all.summary.mean_output_tokens.mean = 41.2570,
      rounded up
[14] latency per reply in seconds, one request at a time (lower is better; slower with the adapter)
    baseline 0.20 = ministral-fixed/base.summary.json run.latency.mean_seconds = 0.2030, rounded down
    value 0.32 = mistral-grpo-p1c-eval/cand.summary.json run.latency.mean_seconds = 0.3110, rounded up
[15] general check, math (GSM8K, 150 items), %
    baseline 93.4 = general/mistral-grpo-p1c-general/base/metrics.json summary.math.mean x 100 = 93.3333, rounded up
    value 92.6 = general/mistral-grpo-p1c-general/tuned/metrics.json summary.math.mean x 100 = 92.6667, rounded down
[16] general check, knowledge (MMLU, 200 items), %
    baseline 76.7 = general/mistral-grpo-p1c-general/base/metrics.json summary.knowledge.mean x 100 = 76.6667, rounded
      up
    value 76.1 = general/mistral-grpo-p1c-general/tuned/metrics.json summary.knowledge.mean x 100 = 76.1667, rounded
      down
[17] general check, instruction following (IFEval, 120 items), %
    baseline 70.3 = general/mistral-grpo-p1c-general/base/metrics.json summary.instruction_following.mean x 100 =
      70.2778, rounded up
    value 69.1 = general/mistral-grpo-p1c-general/tuned/metrics.json summary.instruction_following.mean x 100 =
      69.1667, rounded down
[18] general check, tool use (BFCL simple, 60 items), %
    baseline 91.7 = general/mistral-grpo-p1c-general/base/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded
      up
    value 91.6 = general/mistral-grpo-p1c-general/tuned/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded
      down
[19] general check, output tokens per reply
    baseline 313.6 = general/mistral-grpo-p1c-general/base/metrics.json summary.mean_output_tokens.mean = 313.5610,
      rounded up (away from the other side)
    value 313.0 = general/mistral-grpo-p1c-general/tuned/metrics.json summary.mean_output_tokens.mean = 313.0384,
      rounded down (away from the other side)
[20] fresh items (199, documents of Dec 3-4): grounded score
    baseline 77.0 = fresh/base.summary.json subsets.all.summary.grounded_score.mean = 76.9886, rounded up
    value 91.3 = fresh/job-grpo/cand.summary.json subsets.all.summary.grounded_score.mean = 91.3047, rounded down
[21] fresh items (199, documents of Dec 3-4): grounded score, baseline the SFT adapter in the same job
    baseline 88.3 = fresh/job-grpo/shipped.summary.json subsets.all.summary.grounded_score.mean = 88.2576, rounded up
    value 91.3 = fresh/job-grpo/cand.summary.json subsets.all.summary.grounded_score.mean = 91.3047, rounded down
[22] SFT adapter (before GRPO pass 1c): grounded score
    baseline 78.4 = ministral-fixed/base.summary.json subsets.all.summary.grounded_score.mean = 78.3721, rounded up
    value 91.0 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.grounded_score.mean = 91.0486, rounded
      down
[23] SFT adapter (before GRPO pass 1c): content score
    baseline 82.6 = ministral-fixed/base.summary.json subsets.all.summary.content_score.mean = 82.5123, rounded up
    value 92.5 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.content_score.mean = 92.5316, rounded down
[24] SFT adapter (before GRPO pass 1c): exact abstention, %
    baseline 82.8 = ministral-fixed/base.summary.json subsets.all.summary.abstain_exact.mean x 100 = 82.7664, rounded
      up
    value 92.7 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 92.7438,
      rounded down
[25] SFT adapter (before GRPO pass 1c): the abstention sentence anywhere in the reply, ignoring case and punctuation, %
    baseline 94.8 = ministral-fixed/base.summary.json subsets.all.summary.abstain_anywhere.mean x 100 = 94.7846,
      rounded up
    value 92.7 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.abstain_anywhere.mean x 100 = 92.7438,
      rounded down
[26] SFT adapter (before GRPO pass 1c): answerable items correct, %
    baseline 82.3 = ministral-fixed/base.summary.json subsets.all.summary.answerable_correct.mean x 100 = 82.2581,
      rounded up
    value 92.3 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.answerable_correct.mean x 100 = 92.3195,
      rounded down
[27] SFT adapter (before GRPO pass 1c): answerable items opened with the abstention sentence, % (lower is better)
    baseline 12.8 = ministral-fixed/base.summary.json subsets.all.summary.false_abstain.mean x 100 = 12.8264, rounded
      down
    value 4.7 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.false_abstain.mean x 100 = 4.6851, rounded
      up
[28] SFT adapter (before GRPO pass 1c): citation precision, %
    baseline 84.1 = ministral-fixed/base.summary.json subsets.all.summary.citation_precision.mean x 100 = 84.0970,
      rounded up
    value 90.7 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.citation_precision.mean x 100 = 90.7974,
      rounded down
[29] SFT adapter (before GRPO pass 1c): citation recall, %
    baseline 84.2 = ministral-fixed/base.summary.json subsets.all.summary.citation_recall.mean x 100 = 84.1014,
      rounded up
    value 88.4 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.citation_recall.mean x 100 = 88.4025,
      rounded down
[30] SFT adapter (before GRPO pass 1c): format compliance, %
    baseline 90.9 = ministral-fixed/base.summary.json subsets.all.summary.format_ok.mean x 100 = 90.8778, rounded up
    value 97.9 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.format_ok.mean x 100 = 97.9920, rounded
      down
[31] SFT adapter (before GRPO pass 1c): bridge items correct and well formed, %
    baseline 30.5 = ministral-fixed/base.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 30.4762, rounded up
    value 51.4 = ministral-tuned-rft/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 51.4286, rounded
      down
[32] SFT adapter (before GRPO pass 1c): near-miss items correct and well formed, %
    baseline 69.8 = ministral-fixed/base.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 69.7778, rounded
      up
    value 84.8 = ministral-tuned-rft/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 84.8889,
      rounded down
[33] SFT adapter (before GRPO pass 1c): output tokens per reply (lower is better)
    baseline 46.5 = ministral-fixed/base.summary.json subsets.all.summary.mean_output_tokens.mean = 46.5462, rounded
      down
    value 43.7 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 43.6661, rounded
      up
[34] SFT adapter (before GRPO pass 1c): latency per reply in seconds, one request at a time (lower is better; slower with the adapter)
    baseline 0.20 = ministral-fixed/base.summary.json run.latency.mean_seconds = 0.2030, rounded down
    value 0.31 = ministral-tuned-rft/tuned.summary.json run.latency.mean_seconds = 0.3041, rounded up
[35] SFT adapter (before GRPO pass 1c): general check math, %
    baseline 94.3 = general/ministral-general-rft/base/metrics.json summary.math.mean x 100 = 94.2222, rounded up
    value 92.8 = general/ministral-general-rft/tuned/metrics.json summary.math.mean x 100 = 92.8889, rounded down
[36] SFT adapter (before GRPO pass 1c): general check knowledge, %
    baseline 76.5 = general/ministral-general-rft/base/metrics.json summary.knowledge.mean x 100 = 76.5000, rounded up
    value 76.8 = general/ministral-general-rft/tuned/metrics.json summary.knowledge.mean x 100 = 76.8333, rounded down
[37] SFT adapter (before GRPO pass 1c): general check instruction following, %
    baseline 70.9 = general/ministral-general-rft/base/metrics.json summary.instruction_following.mean x 100 =
      70.8333, rounded up
    value 69.1 = general/ministral-general-rft/tuned/metrics.json summary.instruction_following.mean x 100 = 69.1667,
      rounded down
[38] SFT adapter (before GRPO pass 1c): general check tool use, %
    baseline 91.7 = general/ministral-general-rft/base/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded up
    value 91.6 = general/ministral-general-rft/tuned/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded down
[39] SFT adapter (before GRPO pass 1c): general check output tokens per reply
    baseline 313.2 = general/ministral-general-rft/base/metrics.json summary.mean_output_tokens.mean = 313.2604,
      rounded down (away from the other side)
    value 321.5 = general/ministral-general-rft/tuned/metrics.json summary.mean_output_tokens.mean = 321.4447, rounded
      up (away from the other side)
[40] SFT adapter (before GRPO pass 1c): grounded score, baseline the base on malformed prompts before the tokenizer fix
    baseline 72.8 = partner-base-ministral3-8b/default.summary.json subsets.all.summary.grounded_score.mean = 72.7964,
      rounded up
    value 91.0 = ministral-tuned-rft/tuned.summary.json subsets.all.summary.grounded_score.mean = 91.0486, rounded
      down
[41] SFT adapter (before GRPO pass 1c): fresh items (199, documents of Dec 3-4): grounded score
    baseline 77.0 = fresh/base.summary.json subsets.all.summary.grounded_score.mean = 76.9886, rounded up
    value 88.4 = fresh/tuned.summary.json subsets.all.summary.grounded_score.mean = 88.4891, rounded down
[42] ablation, GRPO pass 1 (rows pooled from draws at temperatures 0.15 and 1.0, 175 guard vs 100 trap; collapsed, stopped abstaining): grounded score, baseline the SFT adapter in the same job
    baseline 91.3 = bootstrap/bootstrap_ministral-sft-samejob_vs_grpo_p1.json metrics.grounded_score.base = 91.2388,
      rounded up
    value 48.8 = bootstrap/bootstrap_ministral-sft-samejob_vs_grpo_p1.json metrics.grounded_score.ours = 48.8424,
      rounded down
[43] ablation, GRPO pass 1b (rows pooled from draws at temperatures 0.15 and 1.0, 175 guard vs 174 trap; collapsed, answered traps): grounded score, baseline the SFT adapter in the same job
    baseline 91.0 = bootstrap/bootstrap_ministral-sft-samejob_vs_grpo_p1b.json metrics.grounded_score.base = 90.9352,
      rounded up
    value 59.7 = bootstrap/bootstrap_ministral-sft-samejob_vs_grpo_p1b.json metrics.grounded_score.ours = 59.7433,
      rounded down
[44] grounded score, baseline the base on malformed prompts before the tokenizer fix
    baseline 72.8 = partner-base-ministral3-8b/default.summary.json subsets.all.summary.grounded_score.mean = 72.7964,
      rounded up
    value 93.4 = mistral-grpo-p1c-eval/cand.summary.json subsets.all.summary.grounded_score.mean = 93.4167, rounded
      down
[45] ablation, run 1 (teacher rows only, learning rate 1e-4): grounded score
    baseline 78.4 = ministral-fixed/base.summary.json subsets.all.summary.grounded_score.mean = 78.3721, rounded up
    value 96.9 = ministral-fixed/tuned.summary.json subsets.all.summary.grounded_score.mean = 96.9168, rounded down
[46] ablation, run 1: bridge items correct and well formed, %
    baseline 30.5 = ministral-fixed/base.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 30.4762, rounded up
    value 95.2 = ministral-fixed/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 95.2381, rounded down
[47] ablation, run 1: general check math, %
    baseline 94.5 = general/ministral-general/base/metrics.json summary.math.mean x 100 = 94.4444, rounded up
    value 91.3 = general/ministral-general/tuned/metrics.json summary.math.mean x 100 = 91.3333, rounded down
[48] ablation, run 1: general check knowledge, % (clear drop)
    baseline 76.5 = general/ministral-general/base/metrics.json summary.knowledge.mean x 100 = 76.5000, rounded up
    value 70.0 = general/ministral-general/tuned/metrics.json summary.knowledge.mean x 100 = 70.0000, rounded down
[49] ablation, run 1: general check instruction following, %
    baseline 71.7 = general/ministral-general/base/metrics.json summary.instruction_following.mean x 100 = 71.6667,
      rounded up
    value 64.1 = general/ministral-general/tuned/metrics.json summary.instruction_following.mean x 100 = 64.1667,
      rounded down
[50] ablation, run 1: general check tool use, % (clear drop)
    baseline 91.7 = general/ministral-general/base/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded up
    value 8.3 = general/ministral-general/tuned/metrics.json summary.tool_use.mean x 100 = 8.3333, rounded down
[51] ablation, run 1: general check output tokens per reply
    baseline 316.8 = general/ministral-general/base/metrics.json summary.mean_output_tokens.mean = 316.8327, rounded
      down (away from the other side)
    value 706.9 = general/ministral-general/tuned/metrics.json summary.mean_output_tokens.mean = 706.8774, rounded up
      (away from the other side)
[52] ablation, run 2 (teacher rows and replay rows, learning rate 5e-5): grounded score
    baseline 78.4 = ministral-fixed/base.summary.json subsets.all.summary.grounded_score.mean = 78.3721, rounded up
    value 95.6 = ministral-tuned-replay/tuned.summary.json subsets.all.summary.grounded_score.mean = 95.6166, rounded
      down
[53] ablation, run 2: bridge items correct and well formed, %
    baseline 30.5 = ministral-fixed/base.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 30.4762, rounded up
    value 94.2 = ministral-tuned-replay/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 94.2857,
      rounded down
[54] ablation, run 2: general check math, %
    baseline 93.4 = general/ministral-general-replay/base/metrics.json summary.math.mean x 100 = 93.3333, rounded up
    value 92.6 = general/ministral-general-replay/tuned/metrics.json summary.math.mean x 100 = 92.6667, rounded down
[55] ablation, run 2: general check knowledge, %
    baseline 76.7 = general/ministral-general-replay/base/metrics.json summary.knowledge.mean x 100 = 76.6667, rounded
      up
    value 77.0 = general/ministral-general-replay/tuned/metrics.json summary.knowledge.mean x 100 = 77.0000, rounded
      down
[56] ablation, run 2: general check instruction following, % (clear drop)
    baseline 70.3 = general/ministral-general-replay/base/metrics.json summary.instruction_following.mean x 100 =
      70.2778, rounded up
    value 65.0 = general/ministral-general-replay/tuned/metrics.json summary.instruction_following.mean x 100 =
      65.0000, rounded down
[57] ablation, run 2: general check tool use, %
    baseline 91.7 = general/ministral-general-replay/base/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded
      up
    value 91.6 = general/ministral-general-replay/tuned/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded
      down
[58] ablation, run 2: general check output tokens per reply
    baseline 313.6 = general/ministral-general-replay/base/metrics.json summary.mean_output_tokens.mean = 313.5610,
      rounded up (away from the other side)
    value 304.6 = general/ministral-general-replay/tuned/metrics.json summary.mean_output_tokens.mean = 304.6925,
      rounded down (away from the other side)
[59] ablation, round 2 of self-distillation (the SFT adapter's replies pooled with the base's, and replay rows, learning rate 1e-4): grounded score
    baseline 78.4 = ministral-fixed/base.summary.json subsets.all.summary.grounded_score.mean = 78.3721, rounded up
    value 91.2 = ministral-tuned-r2/tuned.summary.json subsets.all.summary.grounded_score.mean = 91.2497, rounded down
[60] ablation, round 2: bridge items correct and well formed, %
    baseline 30.5 = ministral-fixed/base.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 30.4762, rounded up
    value 69.5 = ministral-tuned-r2/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 69.5238, rounded
      down
[61] ablation, round 2: general check math, seeds 0 to 2, %
    baseline 93.4 = general/ministral-general-r2/base/metrics.json summary.math.mean x 100 = 93.3333, rounded up
    value 92.8 = general/ministral-general-r2/tuned/metrics.json summary.math.mean x 100 = 92.8889, rounded down
[62] ablation, round 2: general check knowledge, seeds 0 to 2, %
    baseline 76.7 = general/ministral-general-r2/base/metrics.json summary.knowledge.mean x 100 = 76.6667, rounded up
    value 75.5 = general/ministral-general-r2/tuned/metrics.json summary.knowledge.mean x 100 = 75.5000, rounded down
[63] ablation, round 2: general check instruction following, seeds 0 to 2, %
    baseline 70.3 = general/ministral-general-r2/base/metrics.json summary.instruction_following.mean x 100 = 70.2778,
      rounded up
    value 66.1 = general/ministral-general-r2/tuned/metrics.json summary.instruction_following.mean x 100 = 66.1111,
      rounded down
[64] ablation, round 2: general check tool use, seeds 0 to 2, %
    baseline 91.7 = general/ministral-general-r2/base/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded up
    value 91.6 = general/ministral-general-r2/tuned/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded down
[65] ablation, round 2: general check output tokens per reply, seeds 0 to 2
    baseline 313.5 = general/ministral-general-r2/base/metrics.json summary.mean_output_tokens.mean = 313.5610,
      rounded down (away from the other side)
    value 316.0 = general/ministral-general-r2/tuned/metrics.json summary.mean_output_tokens.mean = 315.9302, rounded
      up (away from the other side)
[66] ablation, round 2: general check math, seeds 3 to 5, %
    baseline 93.2 = general/ministral-general-r2-s345/base/metrics.json summary.math.mean x 100 = 93.1111, rounded up
    value 92.8 = general/ministral-general-r2-s345/tuned/metrics.json summary.math.mean x 100 = 92.8889, rounded down
[67] ablation, round 2: general check knowledge, seeds 3 to 5, %
    baseline 77.0 = general/ministral-general-r2-s345/base/metrics.json summary.knowledge.mean x 100 = 77.0000,
      rounded up
    value 75.5 = general/ministral-general-r2-s345/tuned/metrics.json summary.knowledge.mean x 100 = 75.5000, rounded
      down
[68] ablation, round 2: general check instruction following, seeds 3 to 5, % (clear drop)
    baseline 70.0 = general/ministral-general-r2-s345/base/metrics.json summary.instruction_following.mean x 100 =
      70.0000, rounded up
    value 65.0 = general/ministral-general-r2-s345/tuned/metrics.json summary.instruction_following.mean x 100 =
      65.0000, rounded down
[69] ablation, round 2: general check tool use, seeds 3 to 5, %
    baseline 91.7 = general/ministral-general-r2-s345/base/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded
      up
    value 91.6 = general/ministral-general-r2-s345/tuned/metrics.json summary.tool_use.mean x 100 = 91.6667, rounded
      down
[70] ablation, round 2: general check output tokens per reply, seeds 3 to 5
    baseline 315.7 = general/ministral-general-r2-s345/base/metrics.json summary.mean_output_tokens.mean = 315.7296,
      rounded down (away from the other side)
    value 317.4 = general/ministral-general-r2-s345/tuned/metrics.json summary.mean_output_tokens.mean = 317.3792,
      rounded up (away from the other side)
[71] SFT adapter (before GRPO pass 1c): attribution judge, DeepSeek-V4-Pro on Nebius: % of judged sentences unsupported by their cited passages, seed 0, baseline the base (lower is better)
    baseline 9.1 = judge-nebius/base_report.json
      runs.base/Ministral-3-8B-Instruct-2512-BF16.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 9.1765,
      rounded down
    value 6.2 = judge-nebius/entry_report.json runs.tuned/adapter.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported
      x 100 = 6.1947, rounded up
    The judge's run on the shipped adapter is listed under Numbers in notes.

Numbers in notes and elsewhere with a staged source
The entry, GRPO pass 1c (its other numbers in the description, conditions, notes, limitations and SUBMISSION.md):
- eval job: the entry's run 184 s and the SFT adapter's 147 s = mistral-grpo-p1c-eval/meta.json, steps 'cand' and
  'shipped' seconds; the base run 120 s = ministral-fixed/meta.json, step 'base' seconds
- Modal jobs on the write-up beyond the GRPO round: the SFT adapter's fresh-items job beside the base, 277 s =
  fresh/job/meta.json seconds; the retrain check's eval, 353 s = retrain/eval_meta.json seconds (its training, 2,222 s,
  is under Retrain check)
- seed std 0.5 (base, down; 0.5169) and 0.2 (entry, up; 0.1760); unrounded means 78.3721 (base), 93.4167 (entry)
  and 91.0851 (the SFT adapter in the entry's job) = ministral-fixed/base.summary.json and
  mistral-grpo-p1c-eval/{cand,shipped}.summary.json, subsets.all.summary.grounded_score
- seed 0: 93.6087 = mistral-grpo-p1c-eval/cand/metrics.json per_seed.0.grounded_score
- no reply at the 4,096-token cap, base or entry = ministral-fixed/base/metrics.json and
  mistral-grpo-p1c-eval/cand/metrics.json run.truncated_replies, 0 each
- 434 answerable and 147 abstention items = mistral-grpo-p1c-eval/cand/metrics.json, items at seed 0, answerable
- bootstrap lead over the SFT adapter in the same job: +2.3, 95% interval 1.1 to 3.6 =
  bootstrap/bootstrap_ministral-sft-samejob_vs_grpo.json metrics.grounded_score.difference 2.3316, difference_ci
  [1.1003, 3.6754], each rounded down
- bootstrap lead over the base: +15.0, 95% interval 11.6 to 18.3 = bootstrap/bootstrap_ministral-base_vs_grpo.json
  metrics.grounded_score.difference 15.0446, difference_ci [11.6362, 18.3801], each rounded down
- bootstrap lead over the SFT adapter's own run (ministral-tuned-rft/): +2.3, 95% interval 1.1 to 3.6 =
  bootstrap/bootstrap_ministral-sft-entryrun_vs_grpo.json metrics.grounded_score.difference 2.3682, difference_ci
  [1.1410, 3.6970], each rounded down
- the SFT adapter in the entry's job, as the entry's baseline: bridge items 52.4% (up; 52.3810), near-miss items
  85.4% (up; 85.3333), output tokens 43.7 (down; 43.7149), latency 0.28 s (down; 0.2853) =
  mistral-grpo-p1c-eval/shipped.summary.json subsets.all.kinds.<kind>.strict.mean x 100,
  subsets.all.summary.mean_output_tokens.mean and run.latency.mean_seconds
- wrongful abstentions, the answerable replies that open with the abstention sentence: 33 of 1,302 (entry) and 64 of
  1,302 (the SFT adapter in the same job) = mistral-grpo-p1c-eval/{cand,shipped}.summary.json
  subsets.all.summary.false_abstain.mean x 1,302 = 33.0 and 64.0; as shares 2.6% (point [7]) and 4.9% (down as the
  entry's baseline; 4.9155)
- the 441 replies to the 147 abstention items over seeds 0-2: the base opens 365 with the sentence and holds it
  anywhere in 418, the entry 408 and 409 = ministral-fixed/base/metrics.json and
  mistral-grpo-p1c-eval/cand/metrics.json items.<seed>, abstained and abstained_anywhere
- fresh items: the entry's run 160 s and the SFT adapter's 136 s = fresh/job-grpo/meta.json, steps 'cand' and
  'shipped' seconds; bootstrap lead over the SFT adapter in the same job: +3.0, 95% interval 0.2 to 6.2 =
  fresh/bootstrap_sft-samejob_vs_grpo.json metrics.grounded_score.difference 3.0471, difference_ci [0.2661, 6.2299],
  each rounded down; over the base of the first fresh job: +14.3, 95% interval 9.6 to 19.2 =
  fresh/bootstrap_base_vs_grpo.json metrics.grounded_score.difference 14.3161, difference_ci [9.6131, 19.2221], each
  rounded down
- general check: 315 s = general/mistral-grpo-p1c-general/meta.json seconds; the change and its paired standard
  error, rounded against the entry (a drop down, its SE down): math -0.7 (1.3; -0.6667, 1.3180), knowledge -0.5
  (1.2; -0.5000, 1.2386), instruction following -1.2 (2.4; -1.1111, 2.4296), tool use 0.0 (0.0; every item tied),
  no clear drop = general/mistral-grpo-p1c-general/compare.txt and {base,tuned}/metrics.json items, as
  general_check.py compare takes them; compare.txt prints each change to the nearest tenth, -1.1 for instruction
  following, and writeup_counts.py prints them rounded as here
- training: merge 77 s, 13 steps in 353 s, fold 4 s, 436 s in all = train/mistral-grpo-p1c/meta.json steps and
  seconds, trainer_state.json global_step 13 and epoch 1.0; rank 96 = train/mistral-grpo-p1c/fold_adapter_config.json
  r; rank 32 and alpha 64 = competition/grounded/offline-grpo-ministral3-8b-grounded.yaml lora_r and lora_alpha
- the GRPO rows: 8 samples on each of 2,490 items at temperature 0.15 (the GRPO recipe's header), 104 kept groups and
  416 rows (form 47, bridge 18, guard 14, trap 14, answer 11), guard groups capped at the 14 trap groups =
  rows/grpo_p1c.jsonl.report.json rollout_rows, fates.kept, training_rows, kept_groups_by_role and settings.cap
- the two passes that collapsed: pass 1, 365 groups (175 guard, 100 trap), 1,460 rows =
  rows/grpo_p1.jsonl.report.json; -42.4, 95% interval -45.5 to -39.3, against the SFT adapter in its job =
  bootstrap/bootstrap_ministral-sft-samejob_vs_grpo_p1.json metrics.grounded_score.difference -42.3963, difference_ci
  [-45.4194, -39.2059], each rounded down; pass 1b, 394 groups (175 guard, 174 trap), 1,576 rows =
  rows/grpo_p1b.jsonl.report.json; -31.2, 95% interval -34.8 to -27.7 =
  bootstrap/bootstrap_ministral-sft-samejob_vs_grpo_p1b.json metrics.grounded_score.difference -31.1919,
  difference_ci [-34.7318, -27.6514], each rounded down
- what passes 1 and 1b pooled: each item's replies from the temperature-0.15 draw that pass 1c also built its rows
  from, and from a second draw at temperature 1.0, 26,627 distinct replies over the 2,490 items against 9,311 in the
  0.15 draw alone = rows/grpo_p1.jsonl.report.json and rows/grpo_p1b.jsonl.report.json against
  rows/grpo_p1c.jsonl.report.json, whitecircle_checks (build_grpo.py's count of distinct completions, summed over
  items) and rollout_rows; the two draws' temperatures are in the sampling jobs' records (Not staged)
- attribution judges on the entry's seed-0 answers to answerable items: DeepSeek-V4-Pro judged 423 of 425 and finds
  25 of 463 sentences unsupported, 5.4% (up; 5.3996), against the base's 9.1% (point [71]'s baseline) and the SFT
  adapter's 6.2% (point [71]'s value) = judge-nebius/entry-p1c_report.json
  runs.cand/cand.judges.deepseek-ai/DeepSeek-V4-Pro-0813 judged, replies, sentences and unsupported x 100; Muse Spark
  finds 10.3% for the base (down; 10.3704) and 6.6% for the entry (up; 6.5169) =
  judge-meta/{base,entry-p1c}_report.json runs.<run>.judges.muse-spark-1.3.unsupported x 100
- answers left without a verdict: Muse Spark 17 of the base's 376 and 14 of the entry's 425, DeepSeek-V4-Pro 2 of
  each = judge-meta/<run>_report.json and judge-nebius/<run>_report.json unparsed and replies; each took 2 calls and
  8,000 output tokens, both tries at the default 4,000-token budget (judge_attribution.py --max-tokens) = those
  records' calls and completion_tokens
- agreement on the answers both judges rated, 359 and 411: 94.8% and 96.6% of the sentences (down; 94.8148 and
  96.6292), Cohen's kappa 0.78 and 0.80 (down; 0.7841 and 0.8008) = judge-meta/{base,entry-p1c}_two_judges_report.json
  runs.<run>.agreement sentence_agreement x 100 and sentence_kappa
- the judges' costs: DeepSeek-V4-Pro's run on the entry 436 calls and $1.37 (1.3723) =
  judge-nebius/entry-p1c_report.json calls and usd; Muse Spark's two runs 854 calls and $6.96 (6.9616) = the rows of
  judge-meta/{base,entry-p1c}_ledger.jsonl, 405 and 449, and their prompt and completion tokens at $1.25 and $4.25
  per million, the same as the reports' calls and usd, $3.43 (3.4306) and $3.53 (3.5310)
- clear drops: none in mistral-grpo-p1c-general (the entry), ministral-general-rft (the SFT adapter) or
  ministral-general-r2; ministral-general knowledge and tool_use; ministral-general-replay instruction_following;
  ministral-general-r2-s345 instruction_following = general/<job>/compare.txt
The SFT adapter before GRPO pass 1c (the notes label each of these as its numbers):
- its own run: 91.0 = point [22]; 175 s = ministral-tuned-rft/meta.json, step 'tuned' seconds
- bootstrap lead over the base: 12.6, 95% interval 9.5 to 15.8 = bootstrap/bootstrap_ministral-base_vs_rft.json
  metrics.grounded_score.difference 12.6765, difference_ci [9.5224, 15.8247], each rounded down; the entry leads this
  run by +2.3 (the entry's bootstrap over the SFT adapter's own run, above)
- bootstrap difference against run 2 (the SFT adapter 4.6 below, interval 2.3 to 7.2): -4.6, 95% interval -7.2 to
  -2.3 = bootstrap/bootstrap_ministral-replay_vs_rft.json metrics.grounded_score.difference -4.5681, difference_ci
  [-7.1037, -2.2459], each rounded down; no bootstrap sets the entry against run 2
- bootstrap difference against run 1 (the SFT adapter 5.9 below, interval 3.6 to 8.5): -5.9, 95% interval -8.5 to
  -3.6 = bootstrap/bootstrap_ministral-teacher_vs_rft.json metrics.grounded_score.difference -5.8683, difference_ci
  [-8.4121, -3.5552], each rounded down; no bootstrap sets the entry against run 1
- bridge and near-miss shares of the 4.6 points between run 2 and the SFT adapter: 1.7 and 2.2 (descriptors,
  nearest; -1.7281 and -2.1542 of -4.5681) = ministral-tuned-rft/tuned.summary.json and
  ministral-tuned-replay/tuned.summary.json, subsets.all.kinds.<kind>.strict.mean, weighted 50 x items / 434 for
  answerable kinds and / 147 for unanswerable and near-miss
- bridge items 51.4% = point [31]; round 2's 69.5% = point [60]
- bootstrap lead of round 2 over the SFT adapter (against round 2): 0.2, 95% interval -1.9 to 2.2 =
  bootstrap/bootstrap_ministral-r1_vs_r2.json metrics.grounded_score.difference 0.2012, difference_ci [-1.8220,
  2.2266], each rounded down
- fresh items, bootstrap lead over the base in the first fresh job: +11.5, 95% interval 6.7 to 16.5 =
  fresh/bootstrap_base_vs_entry.json metrics.grounded_score.difference 11.5004, difference_ci [6.7398, 16.5510], each
  rounded down; with the dropped item kept (the job's 200 items): +11.8, 95% interval 6.9 to 16.9 =
  fresh/job/bootstrap_base_vs_entry_200.json metrics.grounded_score.difference 11.8077, difference_ci [6.9845,
  16.9200], each rounded down; the entry's fresh job ran the 199 items only
- attribution judge, sentences judged unsupported at seed 0: the SFT adapter 28 of 452, the base 39 of 425 =
  judge-nebius/entry_report.json and base_report.json runs.<run>.judges.deepseek-ai/DeepSeek-V4-Pro-0813
  sentences x unsupported; the entry's are listed above
GRPO pass 2, which did not ship (grpo-attempt/; pass 1c, the entry, is its baseline in the same job):
- pass 2 on top of pass 1c, with its recipe: grpo-attempt/train/mistral-grpo-p2/recipe.yaml holds every key and value of
  competition/grounded/offline-grpo-ministral3-8b-grounded.yaml but dataset, the rows of its own job; its fold's rank,
  128 (fold_adapter_config.json r and lora_alpha), is the pass's rank 32 (recipe lora_r) stacked by concat_lora.py on a
  rank-96 adapter, the rank of pass 1c's fold (train/mistral-grpo-p1c/fold_adapter_config.json r). No file names that
  adapter; the other rank-96 folds, passes 1 and 1b, scored 48.8 and 59.7 (points [42] and [43]), and pass 2 scores
  93.5630 beside pass 1c's 93.3399. 6 steps in one epoch = trainer_state.json global_step and epoch; its sampling run
  drew 8 samples on each of 2,490 items, all kept, at temperature 0.15 and seed 1 =
  grpo-attempt/sample/mistral-grpo-p2-sample2/rollouts.jsonl.report.json
- pass 2 against pass 1c on our eval, one job: +0.2, 95% interval -0.6 to +1.2 =
  grpo-attempt/bootstrap/bootstrap_p1c_vs_p2.json metrics.grounded_score.difference and difference_ci = 0.2231,
  [-0.5995, 1.2171]: the lead down, the shortfall to the larger magnitude, the upper bound down; the steps score 93.5630
  (pass 2) and 93.3399 (pass 1c) = grpo-attempt/mistral-grpo-p2-eval/{p2,p1c}.summary.json
  subsets.all.summary.grounded_score.mean
- the jobs' seconds = each meta.json seconds: sampling 577, training 302 (merge 96, train 198, fold 5) and the eval 334,
  1,213 in all, under Counts the write-up derives
Both stages and the ablations:
- bootstrap difference of the fixed base from the malformed-prompt base (interval +2.0 to +9.3): 5.6, 95% interval
  2.0 to 9.3 = bootstrap/bootstrap_ministral-malformed_vs_fixed_base.json metrics.grounded_score.difference
  5.5757, difference_ci [1.9758, 9.2192], each rounded up
- exact abstentions with an uncited second sentence: 62 of 344 (malformed-prompt base), 24 of 365 (fixed base), 8
  of 409 (the SFT adapter), 20 of 416 (round 2) = partner-base-ministral3-8b/metrics.json,
  ministral-fixed/base/metrics.json, ministral-tuned-rft/metrics.json, ministral-tuned-r2/metrics.json: items of the
  147 abstention items over seeds 0-2 with abstained true, and of those the ones with format_ok false and nothing
  cited
- self-distillation: 12,064 samples (4 per item over 3,016 items, sampling {'temperature': 0.8, 'top_p': 1.0,
  'top_k': 0, 'max_tokens': 1500, 'seed': 0}); pool 3,021 items, 2,279 rows, 638 of them abstentions, rows for 144
  of 391 multi and 51 of 208 bridge items = rows/rollouts_round1.jsonl.report.json,
  rows/sft_train_ministral_rft.jsonl.report.json
- replay: 1,450 prompts, 1,415 kept, 223 tool calls; the SFT stage's mix 3,256 rows, 977 replay (30.0%), 163 tool
  rows, sha256 2bf90ee77e608367...; run 2's mix 4,309 rows, 1,293 replay, 206 tool rows =
  rows/replay_sft.jsonl.report.json, rows/sft_train_ministral_rft_replay.jsonl.report.json,
  rows/sft_train_ministral_replay.jsonl.report.json
- round 2: the SFT adapter sampled at seed 1 (12,064 samples, 12,064 kept), pooled with round 1: 2,566 rows with 93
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
- fresh items, how the set was made: 39 pages = fresh/set/split_report_eval.json documents (40 kept by the crawl,
  fresh/set/crawl_log_eval.json documents, less one that retells an original eval page,
  fresh/set/crawl_filter_report.json); 87% and 82% kept = fresh/set/items_eval.report.json kept_after_checks /
  generated = 180 / 207 = 0.8696 and fresh/set/items_hard_eval.report.json 180 / 219 = 0.8219; the 6,000-token cap =
  make_items.py --max-tokens default, which 3 default-effort calls reached with no reply (fresh/set/usage.jsonl,
  purpose generate:eval, completion_tokens 6000); 200 items run and 199 scored, 86 bundles =
  fresh/set/fresh_items.report.json selected, final; no overlap = fresh/overlap_check.json, every count 0
  (shared_doc_ids, shared_urls, near_duplicates, same_story_pairs, repeated_questions, similar_questions)

Not staged: job counts, minutes and dollars (HF Jobs listing: the 16 jobs, 130.8 job-minutes and $10.90, the SFT
  adapter's own 5 jobs, 38.8 minutes and $3.23, and run 2's replay sampling for $0.23; round 2 ran on Modal) and the
  GRPO round's Modal spend, about $12.93 (Modal's usage records), the self-distillation pass shares (6,551 of 12,064
  samples; 69.2%, 18.4% and 10.0% by kind: page_checks.py over the 55 MB rollouts), the 18 extra prompt tokens (prompt
  renders), the [TOOL_CALLS] repetition and IFEval breakdowns (the replies), the weights' commit date and the replay
  prompts' provenance (Hub and dataset records) are not staged here. Nor are the self-distilled rows under the scorer
  at 5713b61 (6,446 of the 12,064 samples qualify, counted with each completion's multiplicity, and 39 of the SFT
  adapter's 2,279 rows, 12 unanswerable and 27 near-miss abstentions whose second sentence cites nothing, no longer
  do: build_rft.py's qualifies over the 55 MB rollouts and the rows' chosen replies), the keyword check on the first
  sentence of the 441 replies to the 147 abstention items (the base: 51 opening with the sentence plus 'directly', 11
  declining in other words, 14 answering; the SFT adapter: 6 declining in other words, 26 answering; run 2: 18
  answering), which reads the runs' replies and was not run on the entry, the GRPO samplings' settings (temperature
  0.15 for the draw behind all three passes' rows, 1.0 for the second draw that passes 1 and 1b pooled with it: the
  sampling jobs' records), the GRPO rows' sha256 866e20b247202b7b... (the rows file the dataset publishes as
  ministral_grpo), the Hub ID check (93.7239 at seed 0 for the adapter published on the Hub at revision 95b48129, a
  run whose files are not here), and the shared pipeline's usage in partner.used (431 training and 94 eval pages and
  1,968 Firecrawl credits, GLM-5.3's 10.8M tokens on Baseten, the fresh items' $1.06 on Nebius: the platforms'
  records).

Not staged either, for pass 2: the rows it trained on and their build report (inputs/grpo.jsonl of run mistral-grpo-p2
  in the runs dataset); a first sampling launch, mistral-grpo-p2-sample, which holds only its inputs there and no
  meta.json, so the 1,213 s leave it out; the steps' replies; the adapter's weights; and the platform: no meta.json
  names one, and Modal is inferred, since every job from Dec 4 on ran through --backend modal, so the round's $12.93
  leaves this run out.

GRPO pass 1c (the entry, run mistral-grpo-p1c, rank-96 fold on top of the SFT adapter ministral-sft-rft)
- mistral-grpo-p1c-eval/: the entry and the SFT adapter in one Modal job on one H200, seeds 0, 1 and 2, with
  --latency-probe 20: points [1], [3] to [14] and [44] (the entry against a base), [2] (against the SFT adapter).
- fresh/job-grpo/: the same pair on the 199 fresh items of Dec 3-4, 2026, in one Modal job on one H200: points [20]
  and [21].
- general/mistral-grpo-p1c-general/: the general check (530 items: GSM8K 150, MMLU 200, IFEval 120, BFCL simple 60),
  the base and the entry in one Modal job on one H200: points [15] to [19].
- train/mistral-grpo-p1c/, rows/grpo_p1c.jsonl.report.json and the bootstraps that name grpo: the training, rows and
  paired comparisons that Numbers in notes, above, lists.

Retrain check (Dec 7: the fine-tuning command, run again from a clean checkout)
- retrain/train_meta.json: finetune.command as committed on Dec 7, from a clean checkout of this branch on one H200 on
  Modal in public.ecr.aws/whitecircle/halo:hopper-1.3.0, as run ministral-retrain-check-r2. It took 2,222 s, the model
  download included. That run merged into /tmp/run/merged and wrote its checkpoints under checkpoints/; the command
  now writes everything under /tmp/grounded-train, a form the ft-hf and ft-mistral retrains of Dec 8 ran end to end.
- retrain/sft_trainer_state.json against retrain/shipped_sft_trainer_state.json, from run ministral-sft-rft, the
  entry's SFT stage: the same rows in the same order, 100 steps, every step's token count equal and step 1's loss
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
- the lenient score, the content score with the abstention sentence anywhere in a reply counted as a decline: 100 x 1/2
  x (share of answerable replies correct + share of abstention-item replies with abstained_anywhere), the mean over
  seeds 0-2: the base 88.6 (up, as the entry's baseline; 88.5213) and the entry 93.7 (down; 93.7221); of the 1,302
  answerable replies, the entry is correct in 171 where the base is not, in 140 of which the base holds the abstention
  sentence (abstained_anywhere), and the base is correct in 9 where the entry is not = ministral-fixed/base/metrics.json
  and mistral-grpo-p1c-eval/cand/metrics.json items, correct and abstained_anywhere; with abstained in place of
  abstained_anywhere the same sum gives each run's content score
- attribution judges: DeepSeek-V4-Pro gave a verdict on 374 of the base's 376 answers, 410 of the SFT adapter's 415
  and 423 of the entry's 425, and Muse Spark on 359 and 411 = judged and replies of each report; every judged answer
  cites a passage = judge-nebius/<run>_seed0_deepseek-ai_DeepSeek-V4-Pro-0813.jsonl
  and judge-meta/<run>_seed0_muse-spark-1.3.jsonl verdicts joined by item id to seed 0 of
  ministral-fixed/base/metrics.json, ministral-tuned-rft/metrics.json and mistral-grpo-p1c-eval/cand/metrics.json
  (cited); DeepSeek-V4-Pro's base and SFT adapter runs took 806 calls and $2.67 (2.6669) = calls and usd summed over
  judge-nebius/{base,entry}_report.json. Answers fully supported: DeepSeek-V4-Pro 83.7% of the base's (up; 83.6898),
  88.2% of the SFT adapter's (down; 88.2927) and 88.8% of the entry's (down; 88.8889), Muse Spark 84.7% (up; 84.6797)
  and 90.5% (down; 90.5109) = fully_supported x 100 of each report. On the answers both judges rated they split on
  21 of the base's 405 sentences (8 partial for DeepSeek-V4-Pro and supported for Muse Spark, 7 supported and
  unsupported, 4 supported and partial, 2 unsupported and supported) and 15 of the entry's 445 (9 partial and
  supported, 4 supported and unsupported, 2 supported and partial) = both verdict files joined by item id and
  answer_sha256. Muse Spark wrote 1,768 and 1,624 output tokens a call, 98.2% and 98.1% of them reasoning, 3.2 times
  DeepSeek-V4-Pro's on the same run each time = completion and reasoning tokens over the rows of
  judge-meta/<run>_ledger.jsonl, against completion_tokens over calls in judge-nebius/<run>_report.json
- the entry's general check, each change and its paired standard error: the general check line of Numbers in notes,
  above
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
- the GRPO pass that did not ship: its 3 staged jobs took 1,213 s = the seconds of every meta.json under grpo-attempt/,
  summed

Real-application trial (real-applications/ and real-applications-more/, Dec 11; the write-up's "Tried on this week's news")
- The questions and bundles are the first trial's, committed in our working repository at 2026-12-11 03:03:42 UTC
  (real-applications/README.md) before any search or model run. These runs started at 03:56 UTC, and their reading
  rules were committed at 04:04:47 UTC, before any reply was fetched (real-applications-more/README.md, which also
  lists the conventions set after reading). The replies were read by Claude Code, an AI agent, beside the judge.
  This copy of real-applications/ is that repository's commit 215580a, with results.md's Spend section no longer
  naming our Modal workspace; real-applications-more/ is its commit 59730ff. In both folders, README.md and
  results.md open with a note that Claude Code, an AI agent, read the replies; no person did.
- 16 registered bundles, 8 holding an answer and 8 none = real-applications/bundle_assessment.jsonl
- the entry: 9 answered, 7 with the fixed sentence, 0 declined in its own words; 9 of 9 answers with every sentence cited,
  8 supported; 15 right calls. The base: 9 answered, 7 with the fixed sentence, 0 in its own words; 9 of 9
  cited, 6 supported; 15 right calls = real-applications-more/assessment.jsonl, entry ft-mistral, bundle
  registered: reply_type, every_sentence_cited and cited_ids_real, all_supported (the judge's verdict, or the reading's
  where judge_and_hand_differ), right_call
- the quoted replies = real-applications-more/replies.jsonl: q13 (the Bank of Japan answer)
