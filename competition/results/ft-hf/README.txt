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
  and the base side up; a bootstrap lead and its interval bounds round down. Float noise below 1e-9 is cleared
  before rounding.

Folders
- qwen-base-4b/: Qwen3.5-4B untuned, thinking off (off.*) and thinking on at low effort (on-low.*): each run's
  saved replies rescored on CPU against eval_items_v2.jsonl (.v2.report.txt, .v2.summary.json); meta.json holds the
  HF Job's step seconds.
- qwen-base-0.8b/, qwen-base-9b/, qwen-base-27b/: the other untuned sizes, thinking off (off.*), and the 9B and 27B
  also thinking on at low effort (on-low.*), same rescore.
- qwen4b-tuned/: first run on the teacher rows only (ablation): report, summary, eval.py metrics.json, meta.json.
- qwen4b-tuned-replay/: the entry, teacher and replay rows: same layout.
- qwen3.5-4b-general/: general check of the first run: base and tuned metrics.json from one job and
  general_check.py compare's output.
- qwen4b-general-replay/: general check of the entry, same layout.
- bootstrap/: paired_bootstrap.py reports: 581 items in 165 bundles, 10,000 draws, seed 0.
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
- result.baseline 47.3: the first point below.
- result.value 97.4: the first point below.

result.points (manifest value = unrounded source value, rounded as stated)
[1] grounded score
    baseline 47.3 = qwen-base-4b/off.v2.summary.json subsets.all.summary.grounded_score.mean = 47.2076, rounded up
    value 97.4 = qwen4b-tuned-replay/tuned.summary.json subsets.all.summary.grounded_score.mean = 97.4819, rounded
      down
[2] content score (grounded without the format requirement)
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
