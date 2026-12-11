competition/results/ft-hf/README.txt

Where each number of competition/submission.yaml comes from. Paths are relative to this folder. Every eval score is
  on eval_items_v2.jsonl (581 items, sha256 83c309803d66dd6a...), the mean over sampling seeds 0, 1 and 2, scored by
  competition/grounded/scoring.py at commit 5713b61: an abstention may add one sentence, which must cite a passage
  and cite no id the documents lack.

Scorer: every eval report and summary JSON here (*.report.txt, *.report.log, *.summary.json) and every bootstrap
  report was regenerated on CPU from the runs' saved replies with eval_report.py and paired_bootstrap.py at 5713b61.
  The tuned runs' metrics.json, which eval.py wrote at run time, equal a fresh score at that commit.

Rounding (AGENTS.md: never round a result in the participant's favour): the tuned side of a point rounds against us
  (higher-is-better down, output tokens and latency up); a baseline rounds against us too (higher-is-better up,
  tokens and latency down); in the general check fewer output tokens is the failure, so the tuned side rounds down
  and the base side up; a bootstrap lead and its interval bounds round down. A share where lower is better, such as
  answerable replies that abstain or sentences a judge finds unsupported, rounds like tokens. A seed standard
  deviation rounds up for the tuned side and down for a baseline, a general-check change rounds down, and its paired
  standard error rounds up beside a gain and down beside a drop. The run on teacher rows alone rounds as a baseline
  where the write-up sets it against the entry. Float noise below 1e-9 is cleared before rounding.

Folders
- qwen-base-4b/: Qwen3.5-4B untuned, thinking off (off.*) and thinking on at low effort (on-low.*): each run's
  saved replies rescored on CPU against eval_items_v2.jsonl (.v2.report.txt, .v2.summary.json); meta.json holds the
  HF Job's step seconds; off/replies_seed<N>.jsonl are the thinking-off run's replies at seeds 0-2 as eval.py wrote
  them, the replies that rescore read (scoring.py --replies over them against eval_items_v2.jsonl gives
  off.v2.summary.json's grounded score, 47.2076). The thinking-on replies, about 11 MB a seed, are not staged.
- qwen-base-0.8b/, qwen-base-9b/, qwen-base-27b/: the other untuned sizes, thinking off (off.*), and the 9B and 27B
  also thinking on at low effort (on-low.*), same rescore.
- qwen4b-tuned/: first run on the teacher rows only (ablation): report, summary, eval.py metrics.json, meta.json.
- qwen4b-tuned-replay/: the entry, teacher and replay rows: same layout, plus its replies at seeds 0-2
  (replies_seed<N>.jsonl), whose rescore equals metrics.json.
- qwen3.5-4b-general/: general check of the first run: base and tuned metrics.json from one job and
  general_check.py compare's output.
- qwen4b-general-replay/: general check of the entry, same layout.
- general-default/: general check of the entry at the template's own defaults, same layout: no system prompt,
  thinking on, --max-tokens 8192, seed 0 (run.system_prompt null and run.template_kwargs {} in each metrics.json),
  with each side's replies.
- general-default-32k/: the same at --max-tokens 32768 and --max-model-len 40960, one Modal job
  (meta.json, label ft-hf-general-default-32k), with each side's replies and compare.txt.
- general-card-32k/: the same at the model card's thinking settings, --temperature 1.0 --top-p 0.95 --top-k 20
  --presence-penalty 1.5 (run.sampling in each metrics.json), --max-tokens 32768, one Modal job (label
  ft-hf-general-card-32k), with each side's replies and compare.txt. --presence-penalty is the general eval's flag
  from this branch's commit 70884741; it defaults to 0, as every other run here used.
- bootstrap/: paired_bootstrap.py reports: 581 items in 165 bundles, 10,000 draws, seed 0.
- judge-nebius/: DeepSeek-V4-Pro on Nebius Token Factory judging seed 0's answers to answerable items (judge_attribution.py): per run its verdicts, log and report.
- judge-meta/: a second judge, Muse Spark 1.3 on Meta's API (base URL https://api.meta.ai/v1, model muse-spark-1.3),
  run on Dec 9 with the same judge_attribution.py and rubric (digest 862f3c05...) over the same seed-0 answers: per run
  its verdicts (<run>_seed0_muse-spark-1.3.jsonl), log, report and token ledger (<run>_ledger.jsonl, one line per
  call, summing to the report's calls and tokens). Each verdict record names the same item, seed and answer sha256 as
  judge-nebius/'s record of that answer. The judge ran at the script's defaults, a 4,000-token output budget per call
  and a second call after an unusable reply, and its USD is an estimate at --price-in 1.25 and --price-out 4.25 per
  million prompt and completion tokens. <run>_both_report.json is judge_attribution.py report over both judges'
  verdict files for the run: each judge's shares and their agreement on the answers both rated, Cohen's kappa
  included.
- fresh/: the fresh-items check, 199 items written after training from 39 pages of Dec 3-4, 2026 (sha256
  5289f9d443b02218...; the dataset publishes the file as fresh/fresh_items_dec3-4.jsonl, config fresh_eval). One Modal
  job on one H200 ran base, tuned on 200 items with the headline flags; job/ keeps its meta.json, eval logs,
  eval_report.py output and 200-item bootstraps as the job and the first check wrote them. The files at the top
  rescore the saved replies on CPU without the dropped item (hard_eval-0033-q4, a conflict item whose fact, the 2026
  Formula 1 champion, a training item teaches): <step>.summary.json and <step>.report.log with eval_report.py,
  bootstrap_*.json with paired_bootstrap.py (199 items in 86 bundles, 10,000 draws, seed 0, seeds 0-2 per side).
  overlap_check.json is check_overlap.py's report on the 199 items against every training and eval file
  (set/overlap_inputs.txt lists them); set/ holds the crawl log, the split and verification reports, the set's report
  and the generation's usage ledger. job-27b/ is a second Modal job on one H200, run on Dec 9: the untuned
  Qwen/Qwen3.8-27B with thinking off (step base27b) and the published adapter at hub revision 256c116e (step tuned) on
  the 199 items, with the headline flags and --latency-probe 20. It keeps each step's eval log, eval_report.py report
  and summary, its metrics.json and replies at seeds 0-2 (base27b/, tuned/), the job's meta.json (step seconds, GPU,
  image, the adapter's revision, the items files' sha256) and bootstrap_base27b_vs_tuned.json, paired_bootstrap.py
  over the two steps' replies (199 items in 86 bundles, 10,000 draws, seed 0), whose path fields name the staged
  copies. eval_report.py and paired_bootstrap.py rerun on CPU over the staged replies reproduce its summaries, reports
  and bootstrap. gpu_dec9_eval.py is the small Modal runner the job ran: it mounts this branch's competition/grounded
  and jinja-templates, as at commit 934c74ba and unchanged since (the job's meta.json names no code tree, and the copy
  it mounted, which equals git archive 934c74ba of those two folders, is not staged), and the items files, and runs
  plan.json's run_eval.sh and eval_report.py steps in order in public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 on
  one H200. A Hugging Face token reached the container only as a Modal secret, to fetch the adapter while it is
  private. gpu-dec9-summary.json is summarize.py's digest of the job, with the Modal app's id, its start and stop
  times and its cost in Modal's billing report for 18:00 to 19:00 UTC, fetched at 19:07 UTC, added.
- heldout/: overlap_final.json, check_overlap.py's report on the pipeline's 3,968 verified training items
  (items_train.jsonl and items_hard_train.jsonl) against its 687 held-out items, the eval's 581 (items_eval_final.jsonl
  and items_hard_eval.jsonl: eval_items_v2.jsonl's items, questions and documents before the accepted variants were
  added) and the pilot's 106 (items_pilot_final.jsonl and items_hard_pilot.jsonl). Its similar-question list is
  items_similar_to_heldout.jsonl, the 7 training items build_sft.py excludes.

- real-applications/: a trial of the entry, and of ft-meta, on twenty questions about events of Dec 5-10, 2026,
  written down before any search (Dec 11): the protocol, searches, pages and bundles, all 80 replies, Claude Code's
  assessment of every sentence, the judge's second opinion and the tools; results.md first. Section "Real-application
  trial" below.
result.baseline and result.value
- result.baseline 47.3: the first point below.
- result.value 97.4: the first point below.

result.points (manifest value = unrounded source value, rounded as stated)
[1] grounded score
    baseline 47.3 = qwen-base-4b/off.v2.summary.json subsets.all.summary.grounded_score.mean = 47.2076, rounded up
    value 97.4 = qwen4b-tuned-replay/tuned.summary.json subsets.all.summary.grounded_score.mean = 97.4819, rounded
      down
[2] content score (grounded score minus the well-formed check, so uncited sentences, bracket form, an abstention's added sentences and leftover chat markup pass; answers still need the gold answer, a gold citation and no missing id, abstentions the exact opening sentence)
    baseline 50.2 = qwen-base-4b/off.v2.summary.json subsets.all.summary.content_score.mean = 50.1061, rounded up
    value 97.5 = qwen4b-tuned-replay/tuned.summary.json subsets.all.summary.content_score.mean = 97.5971, rounded
      down
[3] exact abstention on the 147 unanswerable and near-miss items, %
    baseline 5.9 = qwen-base-4b/off.v2.summary.json subsets.all.summary.abstain_exact.mean x 100 = 5.8957, rounded
      up
    value 97.9 = qwen4b-tuned-replay/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 97.9592,
      rounded down
[4] answerable items correct, %
    baseline 94.4 = qwen-base-4b/off.v2.summary.json subsets.all.summary.answerable_correct.mean x 100 = 94.3164,
      rounded up
    value 97.2 = qwen4b-tuned-replay/tuned.summary.json subsets.all.summary.answerable_correct.mean x 100 =
      97.2350, rounded down
[5] citation precision, %
    baseline 93.4 = qwen-base-4b/off.v2.summary.json subsets.all.summary.citation_precision.mean x 100 = 93.3085,
      rounded up
    value 98.2 = qwen4b-tuned-replay/tuned.summary.json subsets.all.summary.citation_precision.mean x 100 =
      98.2079, rounded down
[6] citation recall, %
    baseline 90.1 = qwen-base-4b/off.v2.summary.json subsets.all.summary.citation_recall.mean x 100 = 90.0538,
      rounded up
    value 92.3 = qwen4b-tuned-replay/tuned.summary.json subsets.all.summary.citation_recall.mean x 100 = 92.3963,
      rounded down
[7] format compliance, %
    baseline 77.7 = qwen-base-4b/off.v2.summary.json subsets.all.summary.format_ok.mean x 100 = 77.6822, rounded up
    value 99.7 = qwen4b-tuned-replay/tuned.summary.json subsets.all.summary.format_ok.mean x 100 = 99.7705, rounded
      down
[8] output tokens per reply (lower is better)
    baseline 49.8 = qwen-base-4b/off.v2.summary.json subsets.all.summary.mean_output_tokens.mean = 49.8221, rounded
      down
    value 36.7 = qwen4b-tuned-replay/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 36.6443,
      rounded up
[9] latency per reply in seconds, one request at a time (lower is better; slower with the adapter)
    baseline 0.17 = qwen-base-4b/off.v2.summary.json run.latency.mean_seconds = 0.1704, rounded down
    value 0.20 = qwen4b-tuned-replay/tuned.summary.json run.latency.mean_seconds = 0.1965, rounded up
[10] general check, math (GSM8K, 150 items), %
    baseline 94.0 = qwen4b-general-replay/base/metrics.json summary.math.mean x 100 = 94.0000, rounded up
    value 93.5 = qwen4b-general-replay/tuned/metrics.json summary.math.mean x 100 = 93.5556, rounded down
[11] general check, knowledge (MMLU, 200 items), %
    baseline 79.0 = qwen4b-general-replay/base/metrics.json summary.knowledge.mean x 100 = 79.0000, rounded up
    value 78.8 = qwen4b-general-replay/tuned/metrics.json summary.knowledge.mean x 100 = 78.8333, rounded down
[12] general check, instruction following (IFEval, 120 items), %
    baseline 86.4 = qwen4b-general-replay/base/metrics.json summary.instruction_following.mean x 100 = 86.3889,
      rounded up
    value 84.1 = qwen4b-general-replay/tuned/metrics.json summary.instruction_following.mean x 100 = 84.1667,
      rounded down
[13] general check, tool use (BFCL simple, 60 items), %
    baseline 92.3 = qwen4b-general-replay/base/metrics.json summary.tool_use.mean x 100 = 92.2222, rounded up
    value 94.4 = qwen4b-general-replay/tuned/metrics.json summary.tool_use.mean x 100 = 94.4444, rounded down
[14] general check, output tokens per reply
    baseline 359.0 = qwen4b-general-replay/base/metrics.json summary.mean_output_tokens.mean = 358.9843, rounded up
    value 341.3 = qwen4b-general-replay/tuned/metrics.json summary.mean_output_tokens.mean = 341.3742, rounded down
[15] grounded score, baseline the untuned Qwen/Qwen3.5-9B with thinking off
    baseline 71.9 = qwen-base-9b/off.v2.summary.json subsets.all.summary.grounded_score.mean = 71.8528, rounded up
    value 97.4 = qwen4b-tuned-replay/tuned.summary.json subsets.all.summary.grounded_score.mean = 97.4819, rounded
      down
[16] grounded score, baseline the untuned Qwen/Qwen3.8-27B with thinking off
    baseline 88.1 = qwen-base-27b/off.v2.summary.json subsets.all.summary.grounded_score.mean = 88.0349, rounded up
    value 97.4 = qwen4b-tuned-replay/tuned.summary.json subsets.all.summary.grounded_score.mean = 97.4819, rounded
      down
[17] grounded score, baseline the base with thinking on at low effort (2,545 output tokens per reply)
    baseline 64.4 = qwen-base-4b/on-low.v2.summary.json subsets.all.summary.grounded_score.mean = 64.3022, rounded
      up
    value 97.4 = qwen4b-tuned-replay/tuned.summary.json subsets.all.summary.grounded_score.mean = 97.4819, rounded
      down
[18] ablation, teacher rows only: grounded score
    baseline 47.3 = qwen-base-4b/off.v2.summary.json subsets.all.summary.grounded_score.mean = 47.2076, rounded up
    value 96.8 = qwen4b-tuned/tuned.summary.json subsets.all.summary.grounded_score.mean = 96.8803, rounded down
[19] ablation, teacher rows only: general check math, % (clear drop)
    baseline 94.5 = qwen3.5-4b-general/base/metrics.json summary.math.mean x 100 = 94.4444, rounded up
    value 88.4 = qwen3.5-4b-general/tuned/metrics.json summary.math.mean x 100 = 88.4444, rounded down
[20] ablation, teacher rows only: general check knowledge, % (clear drop)
    baseline 79.9 = qwen3.5-4b-general/base/metrics.json summary.knowledge.mean x 100 = 79.8333, rounded up
    value 75.5 = qwen3.5-4b-general/tuned/metrics.json summary.knowledge.mean x 100 = 75.5000, rounded down
[21] ablation, teacher rows only: general check instruction following, % (clear drop)
    baseline 87.5 = qwen3.5-4b-general/base/metrics.json summary.instruction_following.mean x 100 = 87.5000,
      rounded up
    value 77.2 = qwen3.5-4b-general/tuned/metrics.json summary.instruction_following.mean x 100 = 77.2222, rounded
      down
[22] ablation, teacher rows only: general check tool use, %
    baseline 92.8 = qwen3.5-4b-general/base/metrics.json summary.tool_use.mean x 100 = 92.7778, rounded up
    value 96.6 = qwen3.5-4b-general/tuned/metrics.json summary.tool_use.mean x 100 = 96.6667, rounded down
[23] ablation, teacher rows only: general check output tokens per reply
    baseline 358.2 = qwen3.5-4b-general/base/metrics.json summary.mean_output_tokens.mean = 358.1503, rounded up
    value 172.5 = qwen3.5-4b-general/tuned/metrics.json summary.mean_output_tokens.mean = 172.5761, rounded down
[24] fresh items (199, documents of Dec 3-4): grounded score
    baseline 47.0 = fresh/base.summary.json subsets.all.summary.grounded_score.mean = 46.9571, rounded up
    value 96.6 = fresh/tuned.summary.json subsets.all.summary.grounded_score.mean = 96.6498, rounded down

[25] attribution judge, DeepSeek-V4-Pro on Nebius: % of judged sentences unsupported by their cited passages, seed 0, baseline the base with thinking off (lower is better)
    baseline 8.8 = judge-nebius/base-think-off_report.json runs.off/Qwen3.5-4B.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 8.8725, rounded down
    value 2.5 = judge-nebius/entry_report.json runs.tuned/adapter.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 2.4096, rounded up

Numbers in notes and elsewhere with a staged source
- the tuned model's lead over its own base with thinking off, +50.2, 95% interval +48.1 to +52.2 =
  bootstrap/base4b-vs-replay.json metrics.grounded_score difference and difference_ci = 50.2743, [48.1327,
  52.2701], each rounded down
- bootstrap lead over the 9B: +25.6, 95% interval 22.0 to 29.1 = bootstrap/base9b-vs-replay.json
  metrics.grounded_score.difference 25.6291, difference_ci [22.0249, 29.1660], each rounded down
- bootstrap lead over the 27B: +9.4, 95% interval 6.7 to 12.3 = bootstrap/base27b-vs-replay.json
  metrics.grounded_score.difference 9.4470, difference_ci [6.7357, 12.3037], each rounded down
- bootstrap difference against the run without replay: +0.6, 95% interval -0.5 to 1.8 =
  bootstrap/noreplay-vs-replay.json metrics.grounded_score.difference 0.6016, difference_ci [-0.4606, 1.8750], each
  rounded down
- base run: 164 s = qwen-base-4b/meta.json, step 'off' seconds
- adapter run: 204 s = qwen4b-tuned-replay/meta.json, step 'tuned' seconds
- Qwen3.5-0.8B 1.7 with thinking off (a baseline, up) = qwen-base-0.8b/off.v2.summary.json,
  subsets.all.summary.grounded_score.mean
- thinking on at low effort: 2,545 output tokens (down) and 508 of 1,743 replies cut at 4,096 =
  qwen-base-4b/on-low.v2.summary.json, subsets.all.summary.mean_output_tokens.mean, run.truncated_replies
- the 9B and 27B with thinking on at low effort: 67.5 and 84.8 grounded (baselines, up; 67.4091 and 84.7103) =
  qwen-base-9b/on-low.v2.summary.json and qwen-base-27b/on-low.v2.summary.json,
  subsets.all.summary.grounded_score.mean; 492 of the 9B's 1,743 replies cut at 4,096 = qwen-base-9b/on-low.v2.summary.json
  run.truncated_replies
- seed std 0.8 (base, down) and 0.4 (entry, up); unrounded means 47.2076 and 97.4819 =
  qwen-base-4b/off.v2.summary.json, qwen4b-tuned-replay/tuned.summary.json, subsets.all.summary.grounded_score
- fresh items, bootstrap lead over the base: +49.6, 95% interval 45.7 to 53.1 = fresh/bootstrap_base_vs_entry.json
  metrics.grounded_score.difference 49.6928, difference_ci [45.7766, 53.1907], each rounded down
- fresh items, how the set was made: 39 pages = fresh/set/split_report_eval.json documents (40 kept by the crawl,
  fresh/set/crawl_log_eval.json documents, less one that retells an original eval page,
  fresh/set/crawl_filter_report.json); 87% and 82% kept = fresh/set/items_eval.report.json kept_after_checks /
  generated = 180 / 207 = 0.8696 and fresh/set/items_hard_eval.report.json 180 / 219 = 0.8219; the 6,000-token cap =
  make_items.py --max-tokens default, which 3 default-effort calls reached with no reply (fresh/set/usage.jsonl,
  purpose generate:eval, completion_tokens 6000); 200 items run and 199 scored, 86 bundles =
  fresh/set/fresh_items.report.json selected, final; no overlap = fresh/overlap_check.json, every count 0
  (shared_doc_ids, shared_urls, near_duplicates, same_story_pairs, repeated_questions, similar_questions)
- fresh items, the Dec 9 job: the untuned 27B 88.1 (a baseline, up; 88.0598) and the adapter 96.6 (down; 96.6498) =
  fresh/job-27b/{base27b,tuned}.summary.json subsets.all.summary.grounded_score.mean; the adapter's lead, +8.5, 95%
  interval 3.1 to 13.8 = fresh/job-27b/bootstrap_base27b_vs_tuned.json metrics.grounded_score.difference 8.5901,
  difference_ci [3.1891, 13.8688], each rounded down; the adapter's score per seed equals the first fresh job's,
  96.5783, 96.2311 and 97.1402 = subsets.all.per_seed.<seed>.grounded_score of fresh/job-27b/tuned.summary.json and
  fresh/tuned.summary.json
- attribution judge, Muse Spark 1.3 on Meta's API: 3.2% of the tuned model's 477 judged sentences unsupported (up;
  3.1447) and 7.9% of the base's 491 (down; 7.9430) = judge-meta/{entry,base-think-off}_report.json
  runs.<run>.judges.muse-spark-1.3 (unsupported, sentences); 415 of the tuned model's 430 answers judged and 395 of
  the base's 429, the other 15 and 34 unparsed, every one no_content = the same reports (replies, judged, unparsed,
  unparsed_reasons); 929 calls, $7.42 estimated (7.4171) = calls and usd summed over the two reports, at --price-in
  1.25 and --price-out 4.25, which with each ledger's prompt and completion tokens give its report's usd
- agreement of the two judges on the answers both rated: sentence agreement 0.9673 (base) and 0.9769 (tuned), Cohen's
  kappa 0.8378 and 0.7015 = judge-meta/{base-think-off,entry}_both_report.json runs.<run>.agreement

Not staged: job counts, minutes and dollars (HF Jobs listing), row counts and the zero-adapter check come from the
  team's run records and the dataset's report files, not staged here.

Retrain check (Dec 7: the fine-tuning command, run again from a clean checkout)
- retrain/train_meta.json: finetune.command as committed on Dec 7, from a clean checkout of this branch on one H200 on
  Modal in public.ecr.aws/whitecircle/halo:hopper-1.3.0, as run qwen4b-retrain-check-r2. It took 1,609 s, the model
  download included. It wrote its checkpoints under checkpoints/; the command now writes everything under
  /tmp/grounded-train, a form the ft-hf and ft-mistral retrains of Dec 8 ran end to end.
- retrain/sft_trainer_state.json against retrain/shipped_sft_trainer_state.json, from the shipped run
  qwen4b-sft-replay: the same rows in the same order, 129 steps, every step's token count equal and step 1's loss
  0.3902 in both; later steps drift apart, since GPU kernels are not deterministic.
- retrain/eval_meta.json and retrain/{shipped,retrained}.summary.json: the shipped adapter, run qwen4b-sft-replay, and
  the retrained one in one Modal job on one H200, on eval_items_v2.jsonl at seeds 0, 1 and 2 with the eval's default
  flags and --latency-probe 20: grounded score 97.5 for the shipped adapter and 96.8 for the retrained one, each
  rounded down from 97.5569 and 96.8327.
- retrain/bootstrap_shipped_vs_retrained.json: paired_bootstrap.py over both runs' replies, 581 items in 165 bundles,
  10,000 draws, seed 0: retrained minus shipped -0.8, 95% interval -1.5 to -0.2 (-0.7242, [-1.4481, -0.1450], each
  rounded down).

Counts the write-up derives (python3 competition/results/ft-hf/writeup_counts.py prints each, rounded as above)
- eval items by kind: 278 single, 81 multi, 35 bridge, 40 conflict, 72 unanswerable and 75 near-miss =
  subsets.all.kinds.<kind>.items of any summary.json here
- always answering or always abstaining scores at most 50 = result.metric's formula, 100 x 1/2 x (1 + 0); a lead,
  taken from unrounded scores and rounded down, can sit 0.1 above the gap between two scores rounded the other ways:
  the tuned model's 97.4 and the base's 47.3 are 50.1 apart and the lead is 50.2 = bootstrap/base4b-vs-replay.json
  metrics.grounded_score.difference
- the results table, thinking off, for the 4B base, the 9B, the 27B and the tuned 4B, each base rounded as a baseline
  and the tuned model as the entry = qwen-base-{4b,9b,27b}/off.v2.summary.json and qwen4b-tuned-replay/tuned.summary.json:
  content score 50.2, 91.8, 88.7, 97.5; answerable items correct 94.4, 94.5, 97.4, 97.2; abstention items opened
  with the sentence 5.9, 89.2, 80.1, 97.9; citation precision 93.4, 94.9, 96.8, 98.2; citation recall 90.1, 91.1,
  93.8, 92.3; format compliance 77.7, 85.8, 98.1, 99.7; answerable replies that abstain 0.6, 3.5, 1.4, 1.1 =
  subsets.all.summary.<content_score, answerable_correct, abstain_exact, citation_precision, citation_recall,
  format_ok, false_abstain>.mean (x 100 for a share); unanswerable items correct and well formed 6.1, 59.3, 78.3,
  98.6, near-miss 0.9, 45.4, 79.6, 97.3 and bridge 64.8, 56.2, 82.0, 99.0 = subsets.all.kinds.<kind>.strict.mean x
  100; output tokens per reply 49.8, 44.3, 42.6, 36.7 = subsets.all.summary.mean_output_tokens.mean; seconds per
  reply 0.17, 0.22, 0.62, 0.20 = run.latency.mean_seconds; grounded score seed std 0.8, 0.8, 1.8, 0.4 =
  subsets.all.summary.grounded_score.std; the 4B's, 9B's and 27B's revisions 851bf6e8, c2022362 and 37561816 =
  run.revision
- reply counts, each a mean over seeds 0-2 times the replies it covers (1,302 answerable, 441 to abstention items),
  which comes out whole, from the same summaries: answerable replies correct and well formed 1,185 (4B base), 1,192
  (9B), 1,265 (27B) and 1,263 (tuned) = subsets.all.kinds.<single, multi, bridge, conflict>.strict; answerable
  replies that abstain 9 and 14 (4B base, tuned) = false_abstain; abstention replies opened with the sentence 26,
  393, 353 and 432, so 415 of the 4B base's do not open with it, and holding it anywhere 27, 394, 359 and 433 =
  abstain_exact and abstain_anywhere; abstention replies correct and well formed 15, 230, 348 and 432 =
  subsets.all.kinds.<unanswerable, near_miss>.strict, so 163 of the 9B's 393 openings are not well formed
- the tuned model's answerable replies that miss, 36: 14 abstain, 13 lack the gold answer and 9 cite no gold
  passage; of its 9 replies to abstention items that do not open with the sentence, all 9 cite a passage and 6 are
  on near-miss items = qwen4b-tuned-replay/metrics.json items over seeds 0-2 (answerable, correct, abstained,
  contains_gold, cited, kind)
- the keyword check ft-inkling's README states, on the 441 replies to the 147 abstention items (answerable false in
  qwen4b-tuned-replay/metrics.json items), each answer split from turn_prefix + generated by scoring.split_reply at
  this commit: a reply that does not open with the abstention sentence declines in its own words when its first
  sentence (scoring.sentences, citations removed, lowercased) holds 'do not', 'does not', 'don't', 'doesn't', 'did
  not', 'not state', 'not provide', 'not specify', 'not mention', 'not say', 'not give', 'not include', 'no
  information', 'cannot', 'can't', 'not available' or 'unclear', and answers otherwise. The 4B base opens 26 with the
  sentence, declines in its own words in 355 (near-miss 188, unanswerable 167) and answers in 60 (near-miss 32,
  unanswerable 28), so it declines in some wording in 381; the tuned model opens 432 and answers in 9 (near-miss 6),
  none in its own words = qwen-base-4b/off/replies_seed<N>.jsonl and qwen4b-tuned-replay/replies_seed<N>.jsonl
- the replies the write-up quotes, verbatim, at seed 0: hard_eval-0057-q5 (near-miss; the base's reply declines in
  its own words by the check and cites D1.P1, D2.P1 and D2.P7, the tuned model's opens with the sentence, correct and
  well formed, and cites D2.P5) and eval-r2-0076-q2 (single; the base names California, the tuned model Colorado,
  correct and well formed, both citing D1.P6) = the answers in qwen-base-4b/off/replies_seed0.jsonl and
  qwen4b-tuned-replay/replies_seed0.jsonl, with the tuned side's verdicts from qwen4b-tuned-replay/metrics.json
  items.0
- thinking on at low effort: output tokens per reply 2,545, 2,558 and 183 (each down, whole tokens), replies cut at
  4,096 tokens 508, 492 and 0, and seconds per reply 9.13, 13.01 and 2.27 (each down) for the 4B, 9B and 27B =
  qwen-base-{4b,9b,27b}/on-low.v2.summary.json subsets.all.summary.mean_output_tokens.mean, run.truncated_replies and
  run.latency.mean_seconds; replies with no answer, which score as wrong, 499, 482 and 0 of 1,743 = 1,743 less
  subsets.all.summary.answered.mean x 1,743 in the same files
- attribution judge: 498 judged sentences for the tuned model and 541 for the base; on bridge answers 5.0% (up;
  4.9180) of the tuned model's 61 sentences unsupported and 24.5% (down; 24.5614) of the base's 57 =
  judge-nebius/{entry,base-think-off}_report.json runs.<run>.judges.deepseek-ai/DeepSeek-V4-Pro-0813 sentences and
  by_kind.bridge (sentences, unsupported); the two runs took 875 calls and $2.83 (2.8305) = calls and usd summed
- attribution judge, answers that cite no passage: 8 of the base's 425 judged answers, whose 17 sentences hold 10 of
  its 48 unsupported ones, so without them the base's share is 7.2% (down; 7.2519) of 524 sentences; none of the
  tuned model's 429 = judge-nebius/{base-think-off,entry}_seed0_deepseek-ai_DeepSeek-V4-Pro-0813.jsonl records with
  verdicts, joined by id to seed 0 of qwen-base-4b/off/replies_seed0.jsonl and qwen4b-tuned-replay/replies_seed0.jsonl
  (each record's answer_sha256 equals the staged answer's) and scoring.cited_ids
- the second judge, Muse Spark 1.3, the same way: for both judges the base's unsupported share exceeds the tuned
  model's most on bridge answers, by 19.6 points for DeepSeek-V4-Pro and 17.3 for Muse Spark (each report's by_kind,
  base minus tuned, over every kind); on bridge answers 5.8% (up; 5.7692) of the tuned model's 52 sentences
  unsupported and 23.0% (down; 23.0769) of the base's 39 = judge-meta/{entry,base-think-off}_report.json
  runs.<run>.judges.muse-spark-1.3 by_kind.bridge; of the base's 8 answers that cite no passage it judged 6, whose 12
  sentences hold 7 of its 39 unsupported ones, so without them the base's share is 6.6% (down; 6.6806) of 479
  sentences = judge-meta/{base-think-off,entry}_seed0_muse-spark-1.3.jsonl joined as above; every answer it left
  without a verdict, 34 of the base's and 15 of the tuned model's (49 of the 859 sent), took two calls that each ran
  to the 4,000-token output budget, reasoning taking at least 99.9% of each one's completion tokens = the unparsed
  records' calls 2, completion_tokens 8,000 and reasoning_tokens
- the two judges on the answers both rated (the same item, seed and answer sha256, a verdict from each): 394 of the
  base's answers with 489 sentences, the same verdict on 473, and 415 of the tuned model's with 477 sentences, the
  same verdict on 466: 809 answers, 966 sentences and 939 alike; Muse Spark alone calls 12 sentences unsupported, 6 on
  each side, and DeepSeek-V4-Pro alone 4, 3 of the base's and 1 of the tuned model's = the verdicts of
  judge-nebius/<run>_seed0_deepseek-ai_DeepSeek-V4-Pro-0813.jsonl and judge-meta/<run>_seed0_muse-spark-1.3.jsonl,
  paired sentence by sentence; judge-meta/<run>_both_report.json agreement.sentences counts the same sentences
- latency probe, output tokens per second: 175 (tuned, down; 175.3529) and 233 (base, up; 232.3999) =
  qwen4b-tuned-replay/tuned.summary.json and qwen-base-4b/off.v2.summary.json run.latency.output_tokens_per_second
- the tuned 4B against the untuned 27B: 27B over 4B parameters by the models' names, 6.75, "nearly seven times its
  size"; 0.1965 s against 0.6298 s per reply, 0.31 of the 27B's, "about a third" = run.latency.mean_seconds of
  qwen4b-tuned-replay/tuned.summary.json and qwen-base-27b/off.v2.summary.json, each from its own job on one H200
- general check, change and paired standard error as general_check.py compare takes them, rounded as above: the
  entry's check math -0.5 (1.0), knowledge -0.2 (1.4), instruction following -2.3 (2.0), tool use +2.2 (1.6); the
  teacher-only run's math -6.0 (1.9), knowledge -4.4 (1.9), instruction following -10.3 (3.0), tool use +3.8 (2.6) =
  qwen4b-general-replay/ and qwen3.5-4b-general/ {base,tuned}/metrics.json items; output tokens per math and MMLU
  reply, base and tuned, 323.1 and 316.7 and 445.9 and 382.6 in the entry's check, 333.9 and 116.6 and 442.7 and
  96.6 in the teacher-only run's = the same items' output_tokens, averaged by task; no general reply of either side
  opens with the abstention sentence = summary.abstained.mean 0.0 in all four files; the base scores up to 1.1
  points apart in the two checks (instruction following, 87.5000 against 86.3889) = summary.<task>.mean of the two
  base files
- the replay run against the run on teacher rows alone: conflict items correct and well formed 94.1 (down; 94.1667)
  against 98.4 (up; 98.3333) and citation recall 92.3 against 94.1 (up; 94.0860) = qwen4b-tuned-replay/ and
  qwen4b-tuned/tuned.summary.json; 7 of the replay run's 120 conflict replies are wrong, 5 of them abstain, and none
  of its conflict replies gives the prior belief = qwen4b-tuned-replay/metrics.json items (kind conflict; correct,
  format_ok, abstained, adopted_prior); answerable replies that abstain, 14 for the replay run and 8 for the run on
  teacher rows alone = false_abstain.mean x 1,302 in the two tuned.summary.json files
- fresh items: of the replies to the 55 items that call for the abstention, the tuned model opens 95.1% (down;
  95.1515) with the sentence and the base 5.5% (up; 5.4545) = fresh/{tuned,base}.summary.json
  subsets.all.summary.abstain_exact.mean x 100, and subsets.all.kinds.<unanswerable, near_miss>.items
- the shipped run's trainer time, 1,335 s (up; 1334.9149) over 129 steps = retrain/shipped_sft_trainer_state.json
  log_history train_runtime at step 129
- fresh pass: Firecrawl ran 47 searches and 100 scrapes, kept 40 pages and used 349 credits =
  fresh/set/crawl_log_eval.json queries, scraped, documents and credits_total; GLM-5.3 on Nebius wrote the items in 98
  calls and 498,763 tokens = fresh/set/usage.jsonl, the rows with service nebius, prompt and completion tokens summed
- Modal job seconds on one H200: the fresh-items job 374 = fresh/job/meta.json seconds; the retrain eval 460 =
  retrain/eval_meta.json seconds; the Dec 9 job 636 (up; 635.9) = fresh/job-27b/meta.json seconds, which cost $1.14
  (1.1443) = fresh/job-27b/gpu-dec9-summary.json billed_usd_through_19:00
- fresh items, the Dec 9 job: the adapter gets 424 of its 432 answerable replies correct and well formed and the 27B
  410, 157 and 134 of the 165 replies to the 55 abstention items, and the 27B abstains on 18 answerable replies and the
  adapter on 1 = fresh/job-27b/{tuned,base27b}.summary.json subsets.all.kinds.<kind>.strict and
  summary.false_abstain, each mean over seeds 0-2 times the replies it covers; output tokens per reply 34.9 (adapter,
  up; 34.8928) and 42.4 (27B, down; 42.4523), seconds per reply 0.21 (up; 0.2019) and 0.68 (down; 0.6899) =
  subsets.all.summary.mean_output_tokens.mean and run.latency.mean_seconds of the same files; no reply cut at 4,096
  tokens = run.truncated_replies
- the general check's pinned dataset revisions, openai/gsm8k 740312ad, cais/mmlu c30699e8, google/IFEval 966cd895
  and gorilla-llm/Berkeley-Function-Calling-Leaderboard 61fc0608 = competition/grounded/build_general_items.py
- training and held-out pages: 3,968 training items on 431 pages against 687 held-out items on 95 pages, no shared
  document id or URL, no near-duplicate and no same-story pair, the highest TF-IDF cosine between a training and a
  held-out page 0.437, no repeated question, and 8 similar question pairs from 7 training items =
  heldout/overlap_final.json (train_items, train_documents, heldout_items, heldout_documents, shared_doc_ids,
  shared_urls, near_duplicates, same_story_pairs, max_tfidf_cosine, repeated_questions, similar_questions); the 0.5
  at which check_overlap.py counts two pages as one story = its --cosine default
- the dataset config the 4,205 rows are published as, qwen3.5-4b_sft = the dataset line of
  competition/grounded/sft-qwen3.5-4b-grounded-lora.yaml, the recipe

General check at the template's defaults (general-default/, the limitations' numbers)
- instruction following 47.5 for the tuned model and 59.2 for the base = summary.instruction_following.mean x 100 of
  each metrics.json, 0.4750 and 0.5917, the tuned rounded down and the base up: 57 and 71 of 120 items correct
- 30 items the base finishes and the tuned model does not, and 15 the other way = the instruction_following replies'
  finish_reason, "stop" on one side and "length" on the other; the base answers 29 of the 30 correctly
- 43 items both finish, 42 correct on each side = items with finish_reason "stop" on both sides, counted with each
  metrics.json's items.0[].correct
- no clear drop in math, knowledge or tool use = compare.txt, general_check.py compare's output
General check with thinking on at 32,768 tokens (general-default-32k/ and general-card-32k/, the limitations' numbers)
- the card's thinking settings: instruction following 92.5 for the tuned model and 95.0 for the base = summary
  .instruction_following.mean x 100 of each general-card-32k metrics.json, 0.9250 and 0.9500: 111 and 114 of 120
  items correct; paired standard error 2.7 = the standard error of the per-item differences over the 120 items,
  2.7660, rounded down; no clear drop in any task = general-card-32k/compare.txt
- 4 and 2 of 530 replies reaching the budget = run.truncated_replies of the tuned and the base metrics.json there
- the thinking-off sampling, no presence penalty: instruction following 50.0 for the tuned model and 63.4 for the
  base = general-default-32k's summary.instruction_following.mean x 100, 0.5000 and 0.6333, the tuned rounded down and
  the base up: 60 and 76 of 120 items correct
- the budget reached on 58 of the 120 instruction-following items by the tuned model and on 42 by the base = those
  replies' finish_reason "length" in each side's replies_seed0.jsonl.gz
- 50 items both finish, 48 correct for the tuned model and 49 for the base = items with finish_reason "stop" on both
  sides, counted with each metrics.json's items.0[].correct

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
- the entry answered 8 and abstained with the fixed sentence on 8; every answer fully cited, 6 of the 8 supported =
  assessment.jsonl, entry ft-hf, side tuned, bundle registered: reply_type, and each sentence's cites and verdict;
  the two unsupported answers are q06 and q13
- the Bank of Japan answer = replies.jsonl, q13, ft-hf tuned; the Fed vote = q06; the Nasdaq-100 abstention = q12
- the base declined in its own words on all 8 bundles that hold no answer, each reply with a sentence uncited, and
  answered the other 8 with every sentence cited and supported = the same for side base, reply_type "declined in own
  words"

Sources added Dec 11
- Against API models (the write-up's table and lines): the public dataset chinesepowered-halo/halo-grounded-cite-or-abstain
  at revision 11d474a15920cdbffaded1210d307641687a37c3, folder api-baselines/: bootstrap.json for each lead and its
  interval, <model>/summary.json for each model's score and tokens, and <model>/sensitivity.json for the items Meta's
  filter refused
