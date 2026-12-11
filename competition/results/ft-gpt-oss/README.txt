competition/results/ft-gpt-oss/README.txt

Where each number of competition/submission.yaml comes from. Paths are relative to this folder. Every eval score is
  on eval_items_v2.jsonl (581 items, sha256 83c309803d66dd6a...), the mean over sampling seeds 0, 1 and 2, at low
  reasoning effort (but gptoss-base-efforts/, the base at medium and high), in vLLM 0.32.0
  (public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0) on one H200.

Runs: each folder carries its job's label in our runs dataset, as its meta.json does. The entry is GRPO pass 2's folded
  adapter (training run gptoss-grpo-p2), scored as cand in gptoss-grpo-p2-eval/, where the SFT adapter both passes
  start from (training run gptoss-r2s-sft, the previous entry) is shipped, in one job on the same seeds. Pass 1
  (training run gptoss-grpo-p1) is cand in gptoss-grpo-p1-eval/, again beside the SFT adapter as shipped.
  gptoss-r2s-tuned/ is the SFT adapter's own eval run, an earlier job; gptoss-r2-tuned/ is round 2 and gptoss-tuned/
  round 1. In file names grpo is the entry, grpo-p1 pass 1, r2s the SFT adapter (r2s-samejob in the entry's job,
  r2s-p1job in pass 1's), plainbase the base without an adapter, basezero the control and high the base at
  high reasoning effort.

Scorer: every grounded number is the runs' saved replies rescored on CPU with competition/grounded at 5713b61, whose
  scorer counts an abstention as well formed only when its optional second sentence cites a passage the documents
  hold, as the prompt asks; scoring.py, eval_report.py and paired_bootstrap.py are unchanged from 5713b61 to aa697b7.
  Each <step>.report.log and <step>.summary.json is eval_report.py over the run directory, as hfjobs_eval.py's report
  step runs it on the standard and hard items; each metrics.json holds scoring.py --replies' per_seed, summary and
  items over the run's replies, with the run block the job wrote (the zero-adapter check's on the 60 items it
  answered); each bootstrap report is paired_bootstrap.py over the two runs' replies. The SFT adapter's job and every
  GRPO job ran that scorer. For the GRPO jobs, gptoss-grpo-p2-eval, gptoss-grpo-p1-eval and fresh/job-grpo, the
  rescoring reproduces each step's report and summary byte for byte and its metrics.json's per_seed, summary and items
  exactly, and for the SFT adapter's own job its report, summary and metrics.json. Run with the scorer before
  5713b61, eval_report.py reproduces each earlier job's own report and summary byte for byte. The general checks do
  not use that rule and are as the jobs wrote them. The row builders' reports in rows/ describe the rows as they were
  built: round 1's and round 2's under the scorer before 5713b61, the SFT adapter's and the GRPO rows under 5713b61's.

Code: the GRPO round ran the gptoss-grpo branch. Pass 1's sampling and its smoke test ran tree 7ae7ba8f3999990f, and
  pass 1's training tree 10e761a77ea4869d: working trees from before d72d60f, which adds the pass-1 recipe and was
  committed a minute after the training started. No commit reproduces them; both are in the runs dataset. Pass 1's
  trainer_state.json and run.log show the recipe's schedule: one epoch of 26 steps, the learning rate peaking at 2e-5,
  eval and save every 20 steps, live frozen sinks. Pass 1's eval, pass 2's sampling and pass 2's training ran d72d60f
  (tree be0df80d39f491d9). The entry's eval, its general check and the fresh-items job ran 4b1168c with the recipe
  comments 86cfbf1 commits, before its README line (tree 788c4925857a6175). The staged meta.json files name each job's
  tree, and hf_runs.tree_digest over these trees reproduces those names. From 5713b61 to aa697b7, eval.py, run_eval.sh,
  images.py and model_profiles.py change only for Inkling-2-Mini and Gemma 4: gpt-oss is served from the same image with
  the same profile. aa697b7, the commit that names the GRPO rows, changes the pass-1 recipe's dataset line and comments,
  adds the pass-2 recipe with the same keys, and changes two tests and the README; both passes trained on these recipes'
  keys with the uploaded rows in place of the published configs, pass 2 through a copy of the pass-1 recipe.

Rounding (AGENTS.md: never round a result in the participant's favour): the entry rounds higher-is-better down and
  output tokens, latency and false abstention up; a baseline rounds against the trained run it is compared with
  (higher-is-better up, tokens, latency and false abstention down), so the SFT adapter rounds up as the entry's or
  pass 1's baseline and down as an ablation, round 2 up as the SFT adapter's baseline, and pass 1 and rounds 1 and 2
  down as ablations; in the general check, where fewer output tokens is the failure, the trained side rounds down
  and the base side up, a drop's paired SE rounds down and a gain's up, and a delta rounds down; a bootstrap
  difference and its bounds round against the trained run (a score difference down, a token difference up, toward
  more tokens written); the judge's unsupported share is lower-is-better, so the trained side rounds up and the base
  down; dollar costs round up. On the fresh items the SFT adapter's score in the entry's job rounds up where it is the
  entry's baseline (87.2) and down where it is its own result (87.1). Counts are exact. Float noise below 1e-9 is
  cleared before rounding.

Folders
- partner-base-gpt-oss-20b/: the base without an adapter, the headline baseline, on HuggingFace Jobs: report,
  summary, metrics.json, meta.json (step seconds) and its replies at seeds 0-2 (replies_seed<N>.jsonl).
- gptoss-grpo-p2-eval/: the entry's eval job on Modal, the entry as cand and the SFT adapter as shipped: each step's
  eval log (<step>.log), report and summary, its metrics.json and replies at seeds 0-2 (<step>/), and meta.json (step
  seconds, code tree).
- gptoss-grpo-p1-eval/: GRPO pass 1 as cand beside the SFT adapter as shipped, in one Modal job: the same files.
- gptoss-base-zero/: the control: the base through an all-zero LoRA adapter, on HuggingFace Jobs: report, summary,
  metrics.json, meta.json.
- gptoss-zero-check/: 60 items at seed 0, the base against the zero adapter, on HuggingFace Jobs: reports,
  summaries, metrics.json, both runs' replies (the only trace of the 31-of-60 count) and compare_replies.py's output.
- gptoss-r2s-tuned/: the SFT adapter's own eval run, the previous entry, on Modal: report, summary, metrics.json,
  meta.json and its replies at seeds 0-2.
- gptoss-r2-tuned/: round 2, its rows picked under the scorer before 5713b61, on HuggingFace Jobs: report, summary,
  metrics.json, meta.json.
- gptoss-tuned/: round 1, on HuggingFace Jobs: the same layout.
- general/: general checks, each with its sides' metrics.json, general_check.py compare's output (compare.txt) and
  meta.json: gptoss-grpo-p2-general (the base and the entry in one Modal job; its compare.txt is general_check.py
  compare at aa697b7 over the two metrics.json), gptoss-r2s-general (the base and the SFT adapter in one Modal job),
  gptoss-general-tools (the base and round 1 in one HuggingFace job), gptoss-r2-general (round 2 alone; its
  compare.txt is against gptoss-general-tools' base) and gptoss-general (round 1's first check, 470 items without the
  tool items).
- bootstrap/: paired_bootstrap.py reports, 581 items in 165 bundles, 10,000 draws, seed 0 (seeds 1 to 3 where the
  name ends in _seed<N>), seeds 0-2 per side. The _vs_grpo files set the entry against the SFT adapter in its job,
  the SFT adapter's own run, the base and the control; the _vs_grpo-p1 files set pass 1 against the SFT adapter in
  pass 1's job, the SFT adapter's own run and the base; the _vs_r2s files set the SFT adapter against the base, the
  control and round 2. bootstrap_gptoss-basezero_vs_grpo.json was run for this staging, on the control's replies in
  our runs dataset and the entry's. bootstrap_gptoss-high_vs_grpo.json sets the entry against the base at high
  reasoning effort, whose replies come from a later job (gptoss-base-efforts/), so its interval spans two jobs; its
  path fields name the staged copies.
- rows/: up to 20 rows of each kind, verbatim and drawn with seed 0, from the SFT adapter's 2,425 rows the dataset
  publishes as gpt-oss_sft, with an index of each row's line in the full file, its item id and kind; the samplers'
  reports of the SFT rounds' rollouts (rollouts_round1.jsonl, rollouts_round2.jsonl) and of the GRPO passes'
  (rollouts_grpo_pass1.jsonl, the SFT adapter at seed 2; rollouts_grpo_pass2.jsonl, pass 1's fold at seed 3); the
  SFT builders' reports of round 1's, round 2's and the SFT adapter's rows (sft_train_gptoss.jsonl,
  sft_train_gptoss_r2.jsonl, sft_train_gptoss_r2s.jsonl); and build_grpo.py's reports of the GRPO rows,
  grpo_gptoss_pass1.jsonl and grpo_gptoss_pass2.jsonl, from the --cap builds that reproduce the trained rows.
- train/: each training's trainer_state.json and meta.json: gptoss-r2s-sft (the SFT adapter); for the GRPO passes
  gptoss-grpo-p1 and gptoss-grpo-p2 also the trainer's run.log, the fold step's log (fold.log) and the folded
  adapter's adapter_config.json (fold_adapter_config.json).
- judge-nebius/: DeepSeek-V4-Pro on Nebius Token Factory judging seed 0's answers to answerable items
  (judge_attribution.py): per run its verdicts, log and report. entry-grpo is the entry, entry-r2s the SFT adapter's
  own run and base the base. The entry's pass wrote its token ledger beside its verdicts and the earlier passes to a
  shared ledger; neither is staged.
- judge-meta/: a second judge, Muse Spark 1.3 on Meta's API (base URL https://api.meta.ai/v1, model muse-spark-1.3),
  run on Dec 9 with the same judge_attribution.py and rubric (digest 862f3c05...) over the same seed-0 answers of
  the base and the entry (base, entry-grpo): per run its verdicts (<run>_seed0_muse-spark-1.3.jsonl), log, report
  and token ledger (<run>_ledger.jsonl, one line per call, summing to the report's calls and tokens). Each verdict
  record names the same item, seed and answer sha256 as judge-nebius/'s record of that answer. The judge ran at the
  script's defaults, a 4,000-token output budget per call and a second call after an unusable reply, and its USD is
  an estimate at --price-in 1.25 and --price-out 4.25 per million prompt and completion tokens. The entry's pass
  ran in two parts: the first sent 97 answers, and the second, which sends only the answers without a record, the
  other 332. entry-grpo.log is the second part's log; the ledger and the verdicts hold both parts' calls.
  <run>_both_report.json is judge_attribution.py report over both judges' verdict files for the run: each judge's
  shares and their agreement on the answers both rated, Cohen's kappa included.
- gptoss-base-efforts/: the base without an adapter at medium and at high reasoning effort, the eval's other flags
  unchanged, in one Modal job on one H200 on Dec 9 (job ft-gpt-oss-efforts, which is not in our runs dataset; its
  files are the ones staged here): run_eval.sh --model openai/gpt-oss-20b --latency-probe 20 --template-kwargs
  reasoning_effort=<medium or high> --items eval_items_v2.jsonl. The template writes that level into the system
  message's "Reasoning:" line, where the eval pins low; medium is the level it writes when none is set. Staged: each
  step's eval log (<step>.log), eval_report.py report and summary and its metrics.json (<step>/), the high step's
  replies at seeds 0-2 (high/replies_seed<N>.jsonl; the medium step's, 3.9 MB, are not staged, and its metrics.json
  holds every reply's scores), the job's meta.json (step seconds, GPU, image, the items files' sha256) and plan.json,
  its steps. eval_report.py rerun on CPU over both steps' replies reproduced both summaries and reports byte for byte.
  gpu_dec9_eval.py is the small Modal runner the job ran: it mounts this branch's competition/grounded and
  jinja-templates, as at commit ed2bbbbf and unchanged since (the job's meta.json names no code tree, and the copy it
  mounted, which equals git archive ed2bbbbf of those two folders, is not staged), and the items files, and runs
  plan.json's run_eval.sh and eval_report.py steps in order in public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 on
  one H200. From 4b1168c, the code of the entry's eval job, to ed2bbbbf, competition/grounded changes only recipes,
  tests, the README, hf_runs.py and published.py's dataset name, so the base and the entry ran the same eval code.
  gpu-dec9-summary.json is summarize.py's digest of the job, with the Modal app's id, its start and stop times and its
  cost in Modal's billing report for 18:00 to 19:00 UTC, fetched at 19:07 UTC, added.
- fresh/: the fresh-items check, 199 items written after the SFT adapter's training and before the GRPO passes, from
  39 pages of Dec 3-4, 2026 (sha256 5289f9d443b02218...; the dataset publishes the file as
  fresh/fresh_items_dec3-4.jsonl, config fresh_eval). Two Modal jobs on one H200 answered them with the headline
  flags. job/ is the first, the base and the
  SFT adapter on 200 items, with its meta.json, eval logs, eval_report.py output and 200-item bootstraps as the job
  and the first check wrote them (tuned.* is the SFT adapter). The files at the top rescore its saved replies on CPU
  without the dropped item (hard_eval-0033-q4, a conflict item whose fact, the 2026 Formula 1 champion, a training
  item teaches): base.summary.json and base.report.log, tuned.summary.json and tuned.report.log with eval_report.py,
  and bootstrap_base_vs_entry.json, the SFT adapter against the base, with paired_bootstrap.py (199 items in 86
  bundles, 10,000 draws, seed 0, seeds 0-2 per side). job-grpo/ is the second job, the entry as cand and the SFT
  adapter as shipped on the 199 items, on the same requests and seeds: meta.json, both steps' logs, reports,
  summaries and metrics.json. bootstrap_r2s-samejob_vs_grpo.json, bootstrap_base_vs_grpo.json and
  bootstrap_base_vs_r2s-samejob.json set the entry against the SFT adapter in its job and against the base, and the
  SFT adapter in that job against the base; the base's side is its first-job replies of the 199 items.
  overlap_check.json is check_overlap.py's report on the 199 items against every training and eval file
  (set/overlap_inputs.txt lists them); set/ holds the crawl log, the split and verification reports, the set's
  report and the generation's usage ledger.
- grpo-attempt/: GRPO passes 3 and 3b, which did not ship. sample/gptoss-grpo-p3-sample/: the sampling run's meta.json
  and the sampler's report. train/: each training run's meta.json and recipe.yaml (the recipe the job ran) and, for
  gptoss-grpo-p3 and gptoss-grpo-p3b2, the final trainer_state.json and the folded adapter's adapter_config.json
  (fold_adapter_config.json); gptoss-grpo-p3b, pass 3b's first attempt, failed at its training step.
  gptoss-grpo-p3-eval/ (pass 3 as step p3 beside pass 2, the entry, as step p2, on eval_items_v2.jsonl),
  gptoss-grpo-p3-fresh/ (the same pair on the 199 fresh items), eval-gptoss-p3b2-main/ and eval-gptoss-p3b2-fresh/ (pass
  3b as step p3b2 beside pass 2): each job's meta.json and, per step, its report, summary and metrics.json as the job
  wrote them; the steps' replies are not staged. gptoss-grpo-p3-general/: pass 3's general check, the base and pass 3 in
  one job: meta.json, both sides' metrics.json, and compare.txt, general_check.py compare over them run on CPU (the same
  command reproduces general/gptoss-grpo-p2-general/compare.txt byte for byte). bootstrap/: paired_bootstrap.bootstrap
  over each pair's item scores, rebuilt from the two steps' metrics.json, 10,000 draws, seed 0, seeds 0-2 per side;
  bootstrap_from_metrics.py recomputes each report from the staged files and checks it, given the eval and fresh item
  files. scoring.py has not changed since 5713b61 in this branch's history; the jobs' code trees are not staged. No
  meta.json names a platform.

- real-applications/: the trial's protocol and inputs, which all seven entries share (Dec 11): the twenty questions
  written down before any search, the searches, pages and bundles, and ft-meta's and ft-hf's replies; results.md first.
- real-applications-more/: the same items answered by the five other entries, base and tuned, seed 0: the replies,
  the assessment, the judge's verdicts, each job's launch record (runs/) and the tools; README.md gives the commands,
  results.md the results. Section "Real-application trial" below.
result.baseline and result.value
- result.baseline 59.0: point [1] below.
- result.value 89.7: point [1] below.
- run.minutes 136: run.command, which is finetune.command, as committed on Dec 7 and run from a clean checkout on one
  H200: 8,154 s with the model download = retrain/train_meta.json, step 'run' seconds, rounded up to whole minutes
  (Retrain check, below).

result.points (manifest value = unrounded source value, rounded as stated)
[1] grounded score, baseline the base without an adapter (paired bundle bootstrap +30.7, 95% interval +27.5 to +33.8)
    baseline 59.0 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.grounded_score.mean = 58.9533,
      rounded up
    value 89.7 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.grounded_score.mean = 89.7136, rounded down
[2] content score (grounded score minus the well-formed check, so uncited sentences, bracket form, an abstention's added sentences and leftover chat markup pass; answers still need the gold answer, a gold citation and no missing id, abstentions the exact opening sentence)
    baseline 80.4 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.content_score.mean = 80.3233,
      rounded up
    value 91.6 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.content_score.mean = 91.6063, rounded down
[3] exact abstention on the 147 unanswerable and near-miss items, %
    baseline 78.1 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.abstain_exact.mean x 100 =
      78.0045, rounded up
    value 93.1 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.abstain_exact.mean x 100 = 93.1973, rounded
      down
[4] the abstention sentence anywhere in the reply, ignoring case and punctuation, on the same 147 items, %
    baseline 78.1 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.abstain_anywhere.mean x 100 =
      78.0045, rounded up
    value 93.1 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.abstain_anywhere.mean x 100 = 93.1973,
      rounded down
[5] replies to the 147 items, seeds 0 to 2, that open with the abstention sentence and add text that cites nothing, of 441 (lower is better)
    baseline 177 = partner-base-gpt-oss-20b/metrics.json items.<seed>, answerable false, abstained true, format_ok
      false, cited empty: counted over seeds 0-2 (a count, exact)
    value 13 = gptoss-grpo-p2-eval/cand/metrics.json items.<seed>, answerable false, abstained true, format_ok false,
      cited empty: counted over seeds 0-2 (a count, exact)
[6] answerable items correct, %
    baseline 82.7 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.answerable_correct.mean x 100 =
      82.6421, rounded up
    value 90.0 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.answerable_correct.mean x 100 = 90.0154,
      rounded down
[7] citation precision, %
    baseline 92.5 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.citation_precision.mean x 100 =
      92.4768, rounded up
    value 93.1 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.citation_precision.mean x 100 = 93.1452,
      rounded down
[8] citation recall, %
    baseline 74.4 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.citation_recall.mean x 100 =
      74.3472, rounded up
    value 82.4 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.citation_recall.mean x 100 = 82.4117, rounded
      down
[9] format compliance, %
    baseline 77.7 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.format_ok.mean x 100 = 77.6248,
      rounded up
    value 97.9 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.format_ok.mean x 100 = 97.9920, rounded down
[10] false abstention: answerable replies that open with the abstention sentence, % (lower is better)
    baseline 0.5 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.false_abstain.mean x 100 = 0.5376,
      rounded down
    value 1.0 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.false_abstain.mean x 100 = 0.9985, rounded up
[11] single items (278) correct and well formed, %
    baseline 84.2 = partner-base-gpt-oss-20b/default.summary.json subsets.all.kinds.single.strict.mean x 100 = 84.1727,
      rounded up
    value 92.3 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.kinds.single.strict.mean x 100 = 92.3261, rounded
      down
[12] multi items (81) correct and well formed, %
    baseline 76.2 = partner-base-gpt-oss-20b/default.summary.json subsets.all.kinds.multi.strict.mean x 100 = 76.1317,
      rounded up
    value 87.2 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.kinds.multi.strict.mean x 100 = 87.2428, rounded down
[13] bridge items (35) correct and well formed, %
    baseline 65.8 = partner-base-gpt-oss-20b/default.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 65.7143,
      rounded up
    value 73.3 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 73.3333, rounded
      down
[14] conflict items (40) correct and well formed, %
    baseline 76.7 = partner-base-gpt-oss-20b/default.summary.json subsets.all.kinds.conflict.strict.mean x 100 =
      76.6667, rounded up
    value 90.0 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.kinds.conflict.strict.mean x 100 = 90.0000, rounded
      down
[15] unanswerable items (72) correct and well formed, %
    baseline 43.1 = partner-base-gpt-oss-20b/default.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 =
      43.0556, rounded up
    value 93.5 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 93.5185,
      rounded down
[16] near-miss items (75) correct and well formed, %
    baseline 32.0 = partner-base-gpt-oss-20b/default.summary.json subsets.all.kinds.near_miss.strict.mean x 100 =
      32.0000, rounded up
    value 86.2 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 86.2222, rounded
      down
[17] output tokens per reply, reasoning included (lower is better)
    baseline 76.3 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.mean_output_tokens.mean = 76.3764,
      rounded down
    value 81.1 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.mean_output_tokens.mean = 81.0671, rounded up
[18] latency per reply in seconds, one request at a time (lower is better; slower with the adapter)
    baseline 0.23 = partner-base-gpt-oss-20b/default.summary.json run.latency.mean_seconds = 0.2375, rounded down
    value 0.28 = gptoss-grpo-p2-eval/cand.summary.json run.latency.mean_seconds = 0.2720, rounded up
[19] grounded score, control: the base through an all-zero LoRA adapter, on the tuned model's engine path
    baseline 58.7 = gptoss-base-zero/basezero.summary.json subsets.all.summary.grounded_score.mean = 58.6918, rounded up
    value 89.7 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.grounded_score.mean = 89.7136, rounded down
[20] content score, control: the base through the zero adapter
    baseline 79.1 = gptoss-base-zero/basezero.summary.json subsets.all.summary.content_score.mean = 79.0725, rounded up
    value 91.6 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.content_score.mean = 91.6063, rounded down
[21] latency per reply in seconds, control: the base through the zero adapter (lower is better)
    baseline 0.25 = gptoss-base-zero/basezero.summary.json run.latency.mean_seconds = 0.2530, rounded down
    value 0.28 = gptoss-grpo-p2-eval/cand.summary.json run.latency.mean_seconds = 0.2720, rounded up
[22] grounded score, baseline the SFT adapter both GRPO passes start from (the previous entry), in the entry's eval job on the same seeds (bootstrap +2.1, 95% interval +0.1 to +4.2)
    baseline 87.6 = gptoss-grpo-p2-eval/shipped.summary.json subsets.all.summary.grounded_score.mean = 87.5960, rounded
      up
    value 89.7 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.grounded_score.mean = 89.7136, rounded down
[23] content score, baseline the SFT adapter in the same job (bootstrap +2.7, 95% interval +1.0 to +4.6)
    baseline 88.9 = gptoss-grpo-p2-eval/shipped.summary.json subsets.all.summary.content_score.mean = 88.8505, rounded
      up
    value 91.6 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.content_score.mean = 91.6063, rounded down
[24] exact abstention, baseline the SFT adapter in the same job, %
    baseline 87.4 = gptoss-grpo-p2-eval/shipped.summary.json subsets.all.summary.abstain_exact.mean x 100 = 87.3016,
      rounded up
    value 93.1 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.abstain_exact.mean x 100 = 93.1973, rounded
      down
[25] replies to the 147 abstention items, seeds 0 to 2, that do not open with the abstention sentence, of 441, baseline the SFT adapter in the same job (lower is better)
    baseline 56 = gptoss-grpo-p2-eval/shipped/metrics.json items.<seed>, answerable false, abstained false: counted over
      seeds 0-2 (a count, exact)
    value 30 = gptoss-grpo-p2-eval/cand/metrics.json items.<seed>, answerable false, abstained false: counted over seeds
      0-2 (a count, exact)
[26] replies to the 147 abstention items that open with the abstention sentence and add text that cites nothing, of 441, baseline the SFT adapter in the same job (lower is better)
    baseline 5 = gptoss-grpo-p2-eval/shipped/metrics.json items.<seed>, answerable false, abstained true, format_ok
      false, cited empty: counted over seeds 0-2 (a count, exact)
    value 13 = gptoss-grpo-p2-eval/cand/metrics.json items.<seed>, answerable false, abstained true, format_ok false,
      cited empty: counted over seeds 0-2 (a count, exact)
[27] near-miss items correct and well formed, baseline the SFT adapter in the same job, %
    baseline 76.9 = gptoss-grpo-p2-eval/shipped.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 76.8889,
      rounded up
    value 86.2 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 86.2222, rounded
      down
[28] unanswerable items correct and well formed, baseline the SFT adapter in the same job, %
    baseline 95.0 = gptoss-grpo-p2-eval/shipped.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 94.9074,
      rounded up
    value 93.5 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 93.5185,
      rounded down
[29] conflict items correct and well formed, baseline the SFT adapter in the same job, %
    baseline 90.9 = gptoss-grpo-p2-eval/shipped.summary.json subsets.all.kinds.conflict.strict.mean x 100 = 90.8333,
      rounded up
    value 90.0 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.kinds.conflict.strict.mean x 100 = 90.0000, rounded
      down
[30] bridge items correct and well formed, baseline the SFT adapter in the same job, %
    baseline 73.4 = gptoss-grpo-p2-eval/shipped.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 73.3333,
      rounded up
    value 73.3 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 73.3333, rounded
      down
[31] multi items correct and well formed, baseline the SFT adapter in the same job, %
    baseline 86.5 = gptoss-grpo-p2-eval/shipped.summary.json subsets.all.kinds.multi.strict.mean x 100 = 86.4198,
      rounded up
    value 87.2 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.kinds.multi.strict.mean x 100 = 87.2428, rounded down
[32] single items correct and well formed, baseline the SFT adapter in the same job, %
    baseline 92.3 = gptoss-grpo-p2-eval/shipped.summary.json subsets.all.kinds.single.strict.mean x 100 = 92.2062,
      rounded up
    value 92.3 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.kinds.single.strict.mean x 100 = 92.3261, rounded
      down
[33] citation precision, baseline the SFT adapter in the same job, %
    baseline 93.0 = gptoss-grpo-p2-eval/shipped.summary.json subsets.all.summary.citation_precision.mean x 100 =
      92.9285, rounded up
    value 93.1 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.citation_precision.mean x 100 = 93.1452,
      rounded down
[34] citation recall, baseline the SFT adapter in the same job, %
    baseline 81.7 = gptoss-grpo-p2-eval/shipped.summary.json subsets.all.summary.citation_recall.mean x 100 = 81.6052,
      rounded up
    value 82.4 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.citation_recall.mean x 100 = 82.4117, rounded
      down
[35] format compliance, baseline the SFT adapter in the same job, %
    baseline 97.8 = gptoss-grpo-p2-eval/shipped.summary.json subsets.all.summary.format_ok.mean x 100 = 97.7051, rounded
      up
    value 97.9 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.format_ok.mean x 100 = 97.9920, rounded down
[36] false abstention, baseline the SFT adapter in the same job, % (lower is better)
    baseline 0.8 = gptoss-grpo-p2-eval/shipped.summary.json subsets.all.summary.false_abstain.mean x 100 = 0.8449,
      rounded down
    value 1.0 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.false_abstain.mean x 100 = 0.9985, rounded up
[37] output tokens per reply, baseline the SFT adapter in the same job (lower is better; bootstrap +5.5, 95% interval +3.7 to +7.5: the entry writes more)
    baseline 75.5 = gptoss-grpo-p2-eval/shipped.summary.json subsets.all.summary.mean_output_tokens.mean = 75.5909,
      rounded down
    value 81.1 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.mean_output_tokens.mean = 81.0671, rounded up
[38] latency per reply in seconds, baseline the SFT adapter in the same job (lower is better)
    baseline 0.24 = gptoss-grpo-p2-eval/shipped.summary.json run.latency.mean_seconds = 0.2458, rounded down
    value 0.28 = gptoss-grpo-p2-eval/cand.summary.json run.latency.mean_seconds = 0.2720, rounded up
[39] grounded score, baseline the SFT adapter's own eval run, an earlier job (bootstrap +2.1, 95% interval +0.0 to +4.3)
    baseline 87.6 = gptoss-r2s-tuned/tuned.summary.json subsets.all.summary.grounded_score.mean = 87.5594, rounded up
    value 89.7 = gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary.grounded_score.mean = 89.7136, rounded down
[40] fresh items (199, documents of Dec 3-4): grounded score, baseline the base without an adapter, whose replies come from an earlier job (bootstrap +29.1, 95% interval +24.0 to +34.1)
    baseline 62.9 = fresh/base.summary.json subsets.all.summary.grounded_score.mean = 62.8072, rounded up
    value 91.9 = fresh/job-grpo/cand.summary.json subsets.all.summary.grounded_score.mean = 91.9108, rounded down
[41] fresh items: grounded score, baseline the SFT adapter in the same job on the same seeds (bootstrap +4.7, 95% interval +1.3 to +8.6)
    baseline 87.2 = fresh/job-grpo/shipped.summary.json subsets.all.summary.grounded_score.mean = 87.1170, rounded up
    value 91.9 = fresh/job-grpo/cand.summary.json subsets.all.summary.grounded_score.mean = 91.9108, rounded down
[42] fresh items: replies to the 55 abstention items, seeds 0 to 2, that do not open with the abstention sentence, of 165, baseline the SFT adapter in the same job (lower is better)
    baseline 28 = fresh/job-grpo/shipped/metrics.json items.<seed>, answerable false, abstained false: counted over
      seeds 0-2 (a count, exact)
    value 15 = fresh/job-grpo/cand/metrics.json items.<seed>, answerable false, abstained false: counted over seeds 0-2
      (a count, exact)
[43] fresh items: output tokens per reply, baseline the SFT adapter in the same job (lower is better; bootstrap +4.7, 95% interval +2.6 to +7.1)
    baseline 75.6 = fresh/job-grpo/shipped.summary.json subsets.all.summary.mean_output_tokens.mean = 75.6332, rounded
      down
    value 80.3 = fresh/job-grpo/cand.summary.json subsets.all.summary.mean_output_tokens.mean = 80.2898, rounded up
[44] fresh items, ablation: the SFT adapter in the entry's job, baseline the base (bootstrap +24.3, 95% interval +19.5 to +28.9)
    baseline 62.9 = fresh/base.summary.json subsets.all.summary.grounded_score.mean = 62.8072, rounded up
    value 87.1 = fresh/job-grpo/shipped.summary.json subsets.all.summary.grounded_score.mean = 87.1170, rounded down
[45] fresh items, ablation: the SFT adapter in its own earlier job with the base (bootstrap +25.3, 95% interval +20.5 to +30.3)
    baseline 62.9 = fresh/base.summary.json subsets.all.summary.grounded_score.mean = 62.8072, rounded up
    value 88.1 = fresh/tuned.summary.json subsets.all.summary.grounded_score.mean = 88.1418, rounded down
[46] general check, math (GSM8K, 150 items), %
    baseline 93.2 = general/gptoss-grpo-p2-general/base/metrics.json summary.math.mean x 100 = 93.1111, rounded up
    value 94.0 = general/gptoss-grpo-p2-general/tuned/metrics.json summary.math.mean x 100 = 94.0000, rounded down
[47] general check, knowledge (MMLU, 200 items), %
    baseline 80.9 = general/gptoss-grpo-p2-general/base/metrics.json summary.knowledge.mean x 100 = 80.8333, rounded up
    value 81.1 = general/gptoss-grpo-p2-general/tuned/metrics.json summary.knowledge.mean x 100 = 81.1667, rounded down
[48] general check, instruction following (IFEval, 120 items), %
    baseline 68.9 = general/gptoss-grpo-p2-general/base/metrics.json summary.instruction_following.mean x 100 = 68.8889,
      rounded up
    value 75.8 = general/gptoss-grpo-p2-general/tuned/metrics.json summary.instruction_following.mean x 100 = 75.8333,
      rounded down
[49] general check, tool use (BFCL simple, 60 items), %
    baseline 97.3 = general/gptoss-grpo-p2-general/base/metrics.json summary.tool_use.mean x 100 = 97.2222, rounded up
    value 97.7 = general/gptoss-grpo-p2-general/tuned/metrics.json summary.tool_use.mean x 100 = 97.7778, rounded down
[50] general check, output tokens per reply
    baseline 210.5 = general/gptoss-grpo-p2-general/base/metrics.json summary.mean_output_tokens.mean = 210.4119,
      rounded up
    value 228.7 = general/gptoss-grpo-p2-general/tuned/metrics.json summary.mean_output_tokens.mean = 228.7321, rounded
      down
[51] attribution judge, DeepSeek-V4-Pro on Nebius: % of judged sentences unsupported by their cited passages, seed 0, baseline the base (lower is better); 40 of the base's 79 unsupported sentences are in its 40 answers that cite in full-width brackets, which the scorer does not read, and in answers that cite a passage the base has 10.0% unsupported and the tuned model 10.1%
    baseline 18.2 = judge-nebius/base_report.json
      runs.default/gpt-oss-20b.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 18.2448, rounded down
    value 10.5 = judge-nebius/entry-grpo_report.json runs.cand/cand.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported
      x 100 = 10.4651, rounded up
    label: 40 of the base's 79 unsupported sentences in its 40 answers that cite in full-width brackets; in answers
      that cite a passage 10.0 (down from 10.0257) for the base against 10.1 (up from 10.0467) for the tuned model =
      writeup_counts.py, which joins the judge's verdicts in judge-nebius/ to each run's seed-0 replies by item id
[52] attribution judge, ablation: the SFT adapter's own eval run, baseline the base (lower is better); in answers that cite a passage the base has 10.0% unsupported and the SFT adapter 9.6%
    baseline 18.2 = judge-nebius/base_report.json
      runs.default/gpt-oss-20b.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 18.2448, rounded down
    value 10.2 = judge-nebius/entry-r2s_report.json
      runs.tuned/adapter.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 10.1382, rounded up
    label: in answers that cite a passage 10.0 (down from 10.0257) for the base against 9.6 (up from 9.5128) for the
      SFT adapter = writeup_counts.py's unrounded shares, as for [51]; its own line shows the SFT adapter's as 9.5,
      since it rounds every run's share down but the entry's
[53] ablation, GRPO pass 1 (one rank-32 pass on the SFT model, folded with the SFT adapter to rank 96): grounded score, baseline the SFT adapter in pass 1's eval job (bootstrap +1.1, 95% interval -0.6 to +2.9: no measured gain, so pass 2 ran)
    baseline 88.0 = gptoss-grpo-p1-eval/shipped.summary.json subsets.all.summary.grounded_score.mean = 87.9361, rounded
      up
    value 89.1 = gptoss-grpo-p1-eval/cand.summary.json subsets.all.summary.grounded_score.mean = 89.1047, rounded down
[54] ablation, pass 1: grounded score, baseline the SFT adapter's own eval run (bootstrap +1.5, 95% interval -0.2 to +3.2)
    baseline 87.6 = gptoss-r2s-tuned/tuned.summary.json subsets.all.summary.grounded_score.mean = 87.5594, rounded up
    value 89.1 = gptoss-grpo-p1-eval/cand.summary.json subsets.all.summary.grounded_score.mean = 89.1047, rounded down
[55] ablation, pass 1: grounded score, baseline the base (bootstrap +30.1, 95% interval +26.9 to +33.2)
    baseline 59.0 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.grounded_score.mean = 58.9533,
      rounded up
    value 89.1 = gptoss-grpo-p1-eval/cand.summary.json subsets.all.summary.grounded_score.mean = 89.1047, rounded down
[56] ablation, pass 1: content score, baseline the SFT adapter in pass 1's job
    baseline 89.1 = gptoss-grpo-p1-eval/shipped.summary.json subsets.all.summary.content_score.mean = 89.0772, rounded
      up
    value 90.2 = gptoss-grpo-p1-eval/cand.summary.json subsets.all.summary.content_score.mean = 90.2421, rounded down
[57] ablation, pass 1: replies to the 147 abstention items that do not open with the abstention sentence, of 441, baseline the SFT adapter in pass 1's job (lower is better)
    baseline 54 = gptoss-grpo-p1-eval/shipped/metrics.json items.<seed>, answerable false, abstained false: counted over
      seeds 0-2 (a count, exact)
    value 40 = gptoss-grpo-p1-eval/cand/metrics.json items.<seed>, answerable false, abstained false: counted over seeds
      0-2 (a count, exact)
[58] ablation, pass 1: near-miss items correct and well formed, baseline the SFT adapter in pass 1's job, %
    baseline 78.3 = gptoss-grpo-p1-eval/shipped.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 78.2222,
      rounded up
    value 83.1 = gptoss-grpo-p1-eval/cand.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 83.1111, rounded
      down
[59] ablation, pass 1: unanswerable items correct and well formed, baseline the SFT adapter in pass 1's job, %
    baseline 95.0 = gptoss-grpo-p1-eval/shipped.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 94.9074,
      rounded up
    value 95.3 = gptoss-grpo-p1-eval/cand.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 95.3704,
      rounded down
[60] ablation, pass 1: bridge items correct and well formed, baseline the SFT adapter in pass 1's job, %
    baseline 75.3 = gptoss-grpo-p1-eval/shipped.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 75.2381,
      rounded up
    value 71.4 = gptoss-grpo-p1-eval/cand.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 71.4286, rounded
      down
[61] ablation, pass 1: multi items correct and well formed, baseline the SFT adapter in pass 1's job, %
    baseline 86.5 = gptoss-grpo-p1-eval/shipped.summary.json subsets.all.kinds.multi.strict.mean x 100 = 86.4198,
      rounded up
    value 86.0 = gptoss-grpo-p1-eval/cand.summary.json subsets.all.kinds.multi.strict.mean x 100 = 86.0082, rounded down
[62] ablation, pass 1: false abstention, baseline the SFT adapter in pass 1's job, % (lower is better)
    baseline 0.7 = gptoss-grpo-p1-eval/shipped.summary.json subsets.all.summary.false_abstain.mean x 100 = 0.7680,
      rounded down
    value 0.7 = gptoss-grpo-p1-eval/cand.summary.json subsets.all.summary.false_abstain.mean x 100 = 0.6912, rounded up
[63] ablation, pass 1: output tokens per reply, baseline the SFT adapter in pass 1's job (lower is better)
    baseline 75.7 = gptoss-grpo-p1-eval/shipped.summary.json subsets.all.summary.mean_output_tokens.mean = 75.7900,
      rounded down
    value 76.5 = gptoss-grpo-p1-eval/cand.summary.json subsets.all.summary.mean_output_tokens.mean = 76.4762, rounded up
[64] ablation, pass 1: latency per reply in seconds, baseline the SFT adapter in pass 1's job (lower is better)
    baseline 0.24 = gptoss-grpo-p1-eval/shipped.summary.json run.latency.mean_seconds = 0.2438, rounded down
    value 0.28 = gptoss-grpo-p1-eval/cand.summary.json run.latency.mean_seconds = 0.2765, rounded up
[65] ablation, the SFT adapter (round 2's pooled replies picked again under the scorer at 5713b61; the previous entry): grounded score, baseline the base (bootstrap +28.6, 95% interval +25.4 to +31.6)
    baseline 59.0 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.grounded_score.mean = 58.9533,
      rounded up
    value 87.5 = gptoss-r2s-tuned/tuned.summary.json subsets.all.summary.grounded_score.mean = 87.5594, rounded down
[66] ablation, the SFT adapter: content score
    baseline 80.4 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.content_score.mean = 80.3233,
      rounded up
    value 88.6 = gptoss-r2s-tuned/tuned.summary.json subsets.all.summary.content_score.mean = 88.6987, rounded down
[67] ablation, the SFT adapter: exact abstention, %
    baseline 78.1 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.abstain_exact.mean x 100 =
      78.0045, rounded up
    value 87.0 = gptoss-r2s-tuned/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 87.0748, rounded
      down
[68] ablation, the SFT adapter: replies to the 147 items that open with the abstention sentence and add text that cites nothing, of 441 (lower is better)
    baseline 177 = partner-base-gpt-oss-20b/metrics.json items.<seed>, answerable false, abstained true, format_ok
      false, cited empty: counted over seeds 0-2 (a count, exact)
    value 7 = gptoss-r2s-tuned/metrics.json items.<seed>, answerable false, abstained true, format_ok false, cited
      empty: counted over seeds 0-2 (a count, exact)
[69] ablation, the SFT adapter: near-miss items correct and well formed, %
    baseline 32.0 = partner-base-gpt-oss-20b/default.summary.json subsets.all.kinds.near_miss.strict.mean x 100 =
      32.0000, rounded up
    value 76.8 = gptoss-r2s-tuned/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 76.8889, rounded
      down
[70] ablation, the SFT adapter: unanswerable items correct and well formed, %
    baseline 43.1 = partner-base-gpt-oss-20b/default.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 =
      43.0556, rounded up
    value 94.4 = gptoss-r2s-tuned/tuned.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 94.4444, rounded
      down
[71] ablation, the SFT adapter: bridge items correct and well formed, %
    baseline 65.8 = partner-base-gpt-oss-20b/default.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 65.7143,
      rounded up
    value 70.4 = gptoss-r2s-tuned/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 70.4762, rounded down
[72] ablation, the SFT adapter: multi items correct and well formed, %
    baseline 76.2 = partner-base-gpt-oss-20b/default.summary.json subsets.all.kinds.multi.strict.mean x 100 = 76.1317,
      rounded up
    value 88.0 = gptoss-r2s-tuned/tuned.summary.json subsets.all.kinds.multi.strict.mean x 100 = 88.0658, rounded down
[73] ablation, the SFT adapter: output tokens per reply (lower is better)
    baseline 76.3 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.mean_output_tokens.mean = 76.3764,
      rounded down
    value 75.0 = gptoss-r2s-tuned/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 74.9449, rounded up
[74] ablation, the SFT adapter: latency per reply in seconds (lower is better)
    baseline 0.23 = partner-base-gpt-oss-20b/default.summary.json run.latency.mean_seconds = 0.2375, rounded down
    value 0.25 = gptoss-r2s-tuned/tuned.summary.json run.latency.mean_seconds = 0.2406, rounded up
[75] ablation, the SFT adapter: grounded score, control: the base through the zero adapter
    baseline 58.7 = gptoss-base-zero/basezero.summary.json subsets.all.summary.grounded_score.mean = 58.6918, rounded up
    value 87.5 = gptoss-r2s-tuned/tuned.summary.json subsets.all.summary.grounded_score.mean = 87.5594, rounded down
[76] ablation, the SFT adapter: grounded score, baseline round 2 (the same pooled replies, rows picked under the scorer before 5713b61)
    baseline 67.3 = gptoss-r2-tuned/tuned.summary.json subsets.all.summary.grounded_score.mean = 67.2646, rounded up
    value 87.5 = gptoss-r2s-tuned/tuned.summary.json subsets.all.summary.grounded_score.mean = 87.5594, rounded down
[77] ablation, the SFT adapter: content score, baseline round 2
    baseline 89.4 = gptoss-r2-tuned/tuned.summary.json subsets.all.summary.content_score.mean = 89.3808, rounded up
    value 88.6 = gptoss-r2s-tuned/tuned.summary.json subsets.all.summary.content_score.mean = 88.6987, rounded down
[78] ablation, the SFT adapter: general check math, % (base and the SFT adapter in one job)
    baseline 92.7 = general/gptoss-r2s-general/base/metrics.json summary.math.mean x 100 = 92.6667, rounded up
    value 94.4 = general/gptoss-r2s-general/tuned/metrics.json summary.math.mean x 100 = 94.4444, rounded down
[79] ablation, the SFT adapter: general check knowledge, % (base and the SFT adapter in one job)
    baseline 79.9 = general/gptoss-r2s-general/base/metrics.json summary.knowledge.mean x 100 = 79.8333, rounded up
    value 81.0 = general/gptoss-r2s-general/tuned/metrics.json summary.knowledge.mean x 100 = 81.0000, rounded down
[80] ablation, the SFT adapter: general check instruction following, % (base and the SFT adapter in one job)
    baseline 73.1 = general/gptoss-r2s-general/base/metrics.json summary.instruction_following.mean x 100 = 73.0556,
      rounded up
    value 75.2 = general/gptoss-r2s-general/tuned/metrics.json summary.instruction_following.mean x 100 = 75.2778,
      rounded down
[81] ablation, the SFT adapter: general check tool use, % (base and the SFT adapter in one job)
    baseline 98.4 = general/gptoss-r2s-general/base/metrics.json summary.tool_use.mean x 100 = 98.3333, rounded up
    value 96.1 = general/gptoss-r2s-general/tuned/metrics.json summary.tool_use.mean x 100 = 96.1111, rounded down
[82] ablation, the SFT adapter: general check output tokens per reply
    baseline 212.9 = general/gptoss-r2s-general/base/metrics.json summary.mean_output_tokens.mean = 212.8314, rounded up
    value 215.1 = general/gptoss-r2s-general/tuned/metrics.json summary.mean_output_tokens.mean = 215.1302, rounded down
[83] ablation, round 1 (one round of self-distillation from the base): grounded score
    baseline 59.0 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.grounded_score.mean = 58.9533,
      rounded up
    value 63.1 = gptoss-tuned/tuned.summary.json subsets.all.summary.grounded_score.mean = 63.1684, rounded down
[84] ablation, round 1: content score
    baseline 80.4 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.content_score.mean = 80.3233,
      rounded up
    value 86.8 = gptoss-tuned/tuned.summary.json subsets.all.summary.content_score.mean = 86.8700, rounded down
[85] ablation, round 1: general check math, %
    baseline 93.6 = general/gptoss-general-tools/base/metrics.json summary.math.mean x 100 = 93.5556, rounded up
    value 94.0 = general/gptoss-general-tools/tuned/metrics.json summary.math.mean x 100 = 94.0000, rounded down
[86] ablation, round 1: general check knowledge, %
    baseline 81.2 = general/gptoss-general-tools/base/metrics.json summary.knowledge.mean x 100 = 81.1667, rounded up
    value 79.5 = general/gptoss-general-tools/tuned/metrics.json summary.knowledge.mean x 100 = 79.5000, rounded down
[87] ablation, round 1: general check instruction following, %
    baseline 72.3 = general/gptoss-general-tools/base/metrics.json summary.instruction_following.mean x 100 = 72.2222,
      rounded up
    value 71.3 = general/gptoss-general-tools/tuned/metrics.json summary.instruction_following.mean x 100 = 71.3889,
      rounded down
[88] ablation, round 1: general check tool use, %
    baseline 97.8 = general/gptoss-general-tools/base/metrics.json summary.tool_use.mean x 100 = 97.7778, rounded up
    value 98.3 = general/gptoss-general-tools/tuned/metrics.json summary.tool_use.mean x 100 = 98.3333, rounded down
[89] ablation, round 1: general check output tokens per reply
    baseline 213.7 = general/gptoss-general-tools/base/metrics.json summary.mean_output_tokens.mean = 213.6013, rounded
      up
    value 218.2 = general/gptoss-general-tools/tuned/metrics.json summary.mean_output_tokens.mean = 218.2415, rounded
      down
[90] ablation, round 2 (the round-1 model's replies pooled with the base's, rows picked under the scorer before 5713b61): grounded score
    baseline 59.0 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.grounded_score.mean = 58.9533,
      rounded up
    value 67.2 = gptoss-r2-tuned/tuned.summary.json subsets.all.summary.grounded_score.mean = 67.2646, rounded down
[91] ablation, round 2: content score
    baseline 80.4 = partner-base-gpt-oss-20b/default.summary.json subsets.all.summary.content_score.mean = 80.3233,
      rounded up
    value 89.3 = gptoss-r2-tuned/tuned.summary.json subsets.all.summary.content_score.mean = 89.3808, rounded down
[92] ablation, round 2: general check math, against round 1's job's base, %
    baseline 93.6 = general/gptoss-general-tools/base/metrics.json summary.math.mean x 100 = 93.5556, rounded up
    value 93.7 = general/gptoss-r2-general/tuned/metrics.json summary.math.mean x 100 = 93.7778, rounded down
[93] ablation, round 2: general check knowledge, against round 1's job's base, %
    baseline 81.2 = general/gptoss-general-tools/base/metrics.json summary.knowledge.mean x 100 = 81.1667, rounded up
    value 79.6 = general/gptoss-r2-general/tuned/metrics.json summary.knowledge.mean x 100 = 79.6667, rounded down
[94] ablation, round 2: general check instruction following, against round 1's job's base, %
    baseline 72.3 = general/gptoss-general-tools/base/metrics.json summary.instruction_following.mean x 100 = 72.2222,
      rounded up
    value 74.7 = general/gptoss-r2-general/tuned/metrics.json summary.instruction_following.mean x 100 = 74.7222,
      rounded down
[95] ablation, round 2: general check tool use, against round 1's job's base, %
    baseline 97.8 = general/gptoss-general-tools/base/metrics.json summary.tool_use.mean x 100 = 97.7778, rounded up
    value 97.7 = general/gptoss-r2-general/tuned/metrics.json summary.tool_use.mean x 100 = 97.7778, rounded down
[96] ablation, round 2: general check output tokens per reply, against round 1's job's base
    baseline 213.7 = general/gptoss-general-tools/base/metrics.json summary.mean_output_tokens.mean = 213.6013, rounded
      up
    value 212.6 = general/gptoss-r2-general/tuned/metrics.json summary.mean_output_tokens.mean = 212.6730, rounded down

Numbers in notes and elsewhere with a staged source
- bootstrap, the entry against the base, grounded score: +30.7, 27.5, 33.8 =
  bootstrap/bootstrap_gptoss-plainbase_vs_grpo.json metrics.grounded_score.difference and difference_ci = 30.7604,
  27.5328, 33.8499, each rounded down; content score: +11.2, 8.5, 14.0 = metrics.content_score = 11.2830, 8.5327,
  14.0811, each rounded down; output tokens: +4.7, 3.2, 6.5 = metrics.mean_output_tokens = 4.6908, 3.1534, 6.4799,
  each rounded up
- bootstrap, the entry against the control, grounded score: +31.0, 28.0, 33.9 =
  bootstrap/bootstrap_gptoss-basezero_vs_grpo.json metrics.grounded_score.difference and difference_ci = 31.0219,
  28.0125, 33.9496, each rounded down; content score: +12.5, 9.9, 15.2 = 12.5338, 9.9629, 15.2910, each rounded down
- bootstrap, the entry against the SFT adapter in its job, grounded score: +2.1, +0.1, +4.2 =
  bootstrap/bootstrap_gptoss-r2s-samejob_vs_grpo.json metrics.grounded_score.difference and difference_ci = 2.1176,
  0.1049, 4.2259, each rounded down; the lower bound at resampling seeds 1, 2 and 3: +0.11, +0.04, +0.10 =
  bootstrap_gptoss-r2s-samejob_vs_grpo_seed{1,2,3}.json metrics.grounded_score.difference_ci[0] = 0.1125, 0.0427,
  0.1049, each rounded down to two decimals (the difference is 2.1176 at every seed); content score: +2.7, +1.0, +4.6
  = metrics.content_score = 2.7558, 1.0715, 4.6157, each rounded down; output tokens: +5.5, 3.7, 7.5 =
  metrics.mean_output_tokens = 5.4762, 3.6744, 7.4657, each rounded up
- bootstrap, the entry against the SFT adapter's own run, grounded score: +2.1, +0.0, +4.3 =
  bootstrap/bootstrap_gptoss-r2s_vs_grpo.json = 2.1542, 0.0326, 4.3394, each rounded down
- bootstrap, pass 1 against the SFT adapter in its job: +1.1, -0.6, +2.9 =
  bootstrap/bootstrap_gptoss-r2s-p1job_vs_grpo-p1.json metrics.grounded_score = 1.1685, -0.5216, 2.9294, each
  rounded down; against the SFT adapter's own run: +1.5, -0.2, +3.2 = bootstrap/bootstrap_gptoss-r2s_vs_grpo-p1.json
  = 1.5452, -0.1163, 3.2598, each rounded down; against the base: +30.1, +26.9, +33.2 =
  bootstrap/bootstrap_gptoss-plainbase_vs_grpo-p1.json = 30.1514, 26.9411, 33.2656, each rounded down
- bootstrap, the SFT adapter against the base, grounded score: +28.6, 25.4, 31.6 =
  bootstrap/bootstrap_gptoss-plainbase_vs_r2s.json metrics.grounded_score.difference and difference_ci = 28.6062,
  25.4841, 31.6920, each rounded down; content score: +8.3, 6.0, 10.7 = 8.3754, 6.0904, 10.7105, each rounded down;
  against the control: +28.8, 25.7, 31.9 = bootstrap/bootstrap_gptoss-basezero_vs_r2s.json = 28.8677, 25.7979,
  31.9523, each rounded down; against round 2: +20.2, 16.9, 23.7 = bootstrap/bootstrap_gptoss-r2_vs_r2s.json =
  20.2948, 16.9025, 23.7251, each rounded down, and in content score -0.7, -2.0, +0.5 = -0.6821, -1.9746, 0.5701,
  each rounded down
- eval steps: the base 206 s = partner-base-gpt-oss-20b/meta.json, step 'default' seconds; the entry 207 s and the
  SFT adapter 163 s in the entry's job = gptoss-grpo-p2-eval/meta.json, steps cand and shipped; pass 1 215 s and the
  SFT adapter 181 s = gptoss-grpo-p1-eval/meta.json; the SFT adapter's own run 254 s = gptoss-r2s-tuned/meta.json,
  step 'tuned'
- Modal jobs on the write-up beyond the GRPO round: the first fresh-items job, 333 s = fresh/job/meta.json seconds; the
  retrain check's eval, 432 s = retrain/eval_meta.json seconds (its training, 8,154 s, is under Retrain check)
- seed std 1.9 (base, down; 1.9568) and 0.9 (entry, up; 0.8201); unrounded means 58.9533 and 89.7136 =
  partner-base-gpt-oss-20b/default.summary.json and gptoss-grpo-p2-eval/cand.summary.json,
  subsets.all.summary.grounded_score
- the entry's adapter: rank 128 at alpha 128 = train/gptoss-grpo-p2/fold_adapter_config.json (r, lora_alpha), served
  with max_lora_rank 128 = gptoss-grpo-p2-eval/cand.log, vLLM's non-default args; the SFT adapter's rank 64 =
  gptoss-grpo-p2-eval/shipped.log, max_lora_rank 64, and the SFT recipe's lora_r
- latency probe, 20 requests one at a time: the base 0.2375 s at 73.0 output tokens per request, 308 tokens per second
  (up; 307.3277); the entry 0.2720 s at 69.15, 254 (down; 254.2040); the SFT adapter in the entry's job 0.2458 s at
  68.05, 277 (up; 276.8836) = partner-base-gpt-oss-20b/default.summary.json and gptoss-grpo-p2-eval/{cand,shipped}
  .summary.json, run.latency (mean_seconds, mean_output_tokens, output_tokens_per_second); in the fresh job the entry
  0.3183 s and the SFT adapter 0.2543 s = fresh/job-grpo/{cand,shipped}.summary.json run.latency.mean_seconds
- the eval's engine and sampling: vLLM 0.32.0, temperature 1.0, top_p 1.0, top_k 0, max_tokens 4096 =
  <run>/metrics.json run.vllm and run.sampling; max_model_len 16,384 = gptoss-grpo-p2-eval/{cand,shipped}.log,
  vLLM's non-default args, eval.py's --max-model-len default
- replies at the 4,096-token cap: 0 of 1,743 in every run here at low effort = run.truncated_replies of each
  metrics.json; at medium and high effort the base's reach it in 1 and 16 of 1,743 (gptoss-base-efforts/)
- 434 answerable and 147 abstention items = gptoss-grpo-p2-eval/cand/metrics.json, items at seed 0, answerable
- the 441 replies to the 147 abstention items over seeds 0-2, from <run>/metrics.json items.<seed> with answerable
  false: replies that open with the abstention sentence (abstained true): the base 344, the SFT adapter's own run
  384, the SFT adapter in the entry's job 385, the entry 411, pass 1 401 and the SFT adapter in pass 1's job 387; of
  those, abstentions that add text citing nothing (format_ok false, cited empty): 177, 7, 5, 13, 6 and 6, of which on
  unanswerable items 100, 1, 1, 7, 1 and 1; replies that do not open with the sentence (abstained false): 97, 57, 56,
  30, 40 and 54, of which on near-miss items 74, 46, 46, 23, 31 and 44
- the keyword check on the first sentence of the answer (the final channel, split from generated with
  scoring.split_reply; the first sentence ends at '.', '!' or '?' before whitespace) of those that do not open with
  the abstention sentence: one that holds a negation, 'do not', 'does not', 'not state', 'not provide', 'not
  specify', 'no information', 'cannot' or 'not available', declines in its own words, and any other answers: the base
  52 in its own words and 45 answering (near-miss 39 and 35 of 225), the SFT adapter's own run 14 and 43 (near-miss
  13 and 33), the SFT adapter in the entry's job 14 and 42 (near-miss 11 and 35), the entry 0 and 30 (near-miss 0 and
  23), pass 1 2 and 38 (near-miss 1 and 30), the SFT adapter in pass 1's job 12 and 42 (near-miss 10 and 34); in any
  wording, abstentions plus own words: the base 396, the SFT adapter's own run 398, in the entry's job 399, the entry
  411 = <run>/replies_seed<N>.jsonl, the 147 abstention items
- the 1,302 answerable replies, from <run>/metrics.json items.<seed> with answerable true: correct and well formed,
  the base 1,048, the SFT adapter in the entry's job 1,165, the entry 1,167, pass 1 1,160; correct 1,076, 1,177,
  1,172 and 1,166; opening with the abstention sentence (abstained true) 7, 11, 13 and 9; the abstention items'
  replies correct and well formed: the base 165, the SFT adapter in the entry's job 378, the entry 396 of 441
- bridge items in the entry's job: 77 of the 105 replies correct and well formed on each side, 73.3333 each, which
  the rounding rule shows as 73.4 for the SFT adapter and 73.3 for the entry = gptoss-grpo-p2-eval/{shipped,cand}/
  metrics.json items.<seed>, kind bridge, correct and format_ok
- replies citing every required passage (recall 1.0): the entry 21 of 243 multi and 18 of 105 bridge, the SFT adapter
  in the entry's job 15 and 19, the SFT adapter's own run 20 and 18, the base 14 and 16 = <run>/metrics.json
  items.<seed>, kind multi or bridge
- full-width brackets: 141 of the base's 1,743 replies hold one in the answer, 12 of the SFT adapter's own run's and
  12 of the entry's; with every 【 and 】 read as [ and ], scoring.py puts answerable items correct at 90.9% for the
  base (up; 90.8602), 91.0% for the SFT adapter's own run (down; 91.0906) and 90.7% for the entry (down; 90.7066) =
  the same replies files, rescored
- without the format requirement, unanswerable and near-miss replies correct: the base 89.4% and 67.2% (up; 89.3519,
  67.1111), the entry 96.7% and 89.7% (down; 96.7593, 89.7778) = <step>.summary.json
  subsets.all.summary.correct_unanswerable and correct_near_miss x 100; the spread of bridge items over seeds, 2.8
  for the base (down; 2.8571) and 4.4 for the entry (up; 4.3644) = subsets.all.kinds.bridge.strict.std x 100
- the abstention sentence anywhere equals exact abstention for every run here: subsets.all.summary.abstain_anywhere
  and abstain_exact of each <step>.summary.json
- zero adapter: 31 of 60 replies identical = gptoss-zero-check/compare_replies.txt, first line; content score 80.0 on
  each side (79.9509 each, a baseline rounded up), grounded 56.9 (base, 56.8740) and 49.2 (zero adapter, 49.1817),
  each a baseline rounded up = gptoss-zero-check/{base,zero}.summary.json subsets.all.summary
- general-check deltas with paired SE, the entry (a gain rounds down with its SE up): math +0.8 (SE 1.0), knowledge
  +0.3 (SE 1.6), instruction following +6.9 (SE 2.7) and tool use +0.5 (SE 1.0), no clear drop =
  general/gptoss-grpo-p2-general/compare.txt and {base,tuned}/metrics.json (unrounded: math 0.8889, 0.9432; knowledge
  0.3333, 1.5312; instruction following 6.9444, 2.6136; tool use 0.5556, 0.9677); output tokens 210.5 (base, up;
  210.4119) and 228.7 (entry, down; 228.7321), a delta of 18.3201 with SE 4.0680
- the base on instruction following, 68.9 in the entry's job (up; 68.8889) against 73.1 in the SFT adapter's (up;
  73.0556) = general/gptoss-grpo-p2-general/base/metrics.json and general/gptoss-r2s-general/base/metrics.json
  summary.instruction_following.mean x 100; the entry's 75.8 (down; 75.8333) and the SFT adapter's 75.2 (down;
  75.2778) = the tuned sides of the same two folders
- the SFT adapter's general check: math +1.7 (SE 0.8), knowledge +1.1 (SE 1.6), instruction following +2.2 (SE 2.2)
  and tool use -2.3 (SE 1.5), no clear drop = general/gptoss-r2s-general/compare.txt and {base,tuned}/metrics.json
  (unrounded: math 1.7778, 0.7585; knowledge 1.1667, 1.5382; instruction following 2.2222, 2.1146; tool use -2.2222,
  1.5580)
- round 1: math +0.4 (SE 1.1), knowledge -1.7 (SE 1.3), instruction following -0.9 (SE 2.7) and tool use +0.5 (SE
  1.3), no clear drop = general/gptoss-general-tools/; round 2: math +0.2 (SE 0.9), knowledge -1.5 (SE 1.2),
  instruction following +2.5 (SE 2.5) and tool use 0.0 (SE 0.7), no clear drop = general/gptoss-r2-general/ (tool use
  equal before rounding: 176 of 180 calls on each side)
- round 1's first check (470 items): math -1.8 (SE 0.9), knowledge +1.5 (SE 1.4) and instruction following -1.4 (SE
  2.0), no clear drop, from math 94.7 to 92.8, knowledge 78.9 to 80.3, instruction following 73.7 to 72.2 =
  general/gptoss-general/
- the base on MMLU, 78.9 to 81.2 in the first three jobs (78.8333 in gptoss-general, 81.1667 in
  gptoss-general-tools, 79.8333 in gptoss-r2s-general, each a baseline rounded up) and 80.8333 in
  gptoss-grpo-p2-general = general/<job>/base/metrics.json summary.knowledge.mean x 100
- general check: 530 items = general/<job>/{base,tuned}/metrics.json run.item_count; GSM8K 150, MMLU 200, IFEval 120,
  BFCL simple 60 = general/<job>/compare.txt, items column
- SFT rows: round 1 2,368, round 2 2,476 (371 unanswerable and 332 near-miss rows: 703 abstentions), the SFT
  adapter's 2,425 (single 1,368, multi 81, bridge 75, conflict 249, unanswerable 347, near-miss 305: 652
  abstentions), every answerable count equal to round 2's; with_reasoning on every row =
  rows/sft_train_gptoss.jsonl.report.json, rows/sft_train_gptoss_r2.jsonl.report.json,
  rows/sft_train_gptoss_r2s.jsonl.report.json, rows and by_kind; the pool's 3,021 items, 3,016 sampled = the same
  report's items and rollout_rows
- SFT samples: 18,095 of 18,096 kept in round 1 and 18,094 in round 2 = rows/rollouts_round{1,2}.jsonl.report.json
- SFT training: 75 steps, 64.6 minutes of training (up; 3873.8088 s), job 4,021 s =
  train/gptoss-r2s-sft/trainer_state.json (global_step, train_runtime) and meta.json; rank 64, alpha 128, learning
  rate 1e-4, 32 conversations per step, one epoch, seed 42 = competition/grounded/sft-gpt-oss-20b-grounded-lora.yaml
- GRPO samples: pass 1, 2,490 items x 8 = 19,920, 19,918 kept, 2 unparsed, seed 2, the SFT adapter, temperature 1.0,
  top_p 1.0, max_tokens 1500, low effort = rows/rollouts_grpo_pass1.jsonl.report.json; pass 2, 2,490 x 16 = 39,840,
  39,836 kept, 2 unparsed and 2 cut at 1,500 tokens, seed 3, pass 1's fold = rows/rollouts_grpo_pass2.jsonl.report.json
- GRPO groups: pass 1, 2,490 groups, 646 kept before the caps (60 guard, 210 trap, 54 form, 77 bridge, 245 answer),
  1,621 all alike, 223 below the spread, 436 over a role cap; 210 kept (60 guard, 100 trap, 30 bridge, 20 answer),
  840 rows, 4 per group (near-miss 74, bridge 67, unanswerable 26, single 22, multi 11, conflict 10); keep 4,
  min_spread 0.3, max_groups 100000, caps trap 100, bridge 30, answer 20, form 0, seed 0, no White Circle score =
  rows/grpo_gptoss_pass1.jsonl.report.json (fates, kept_groups_by_role, kept_groups_by_kind, training_rows,
  settings), 646 being fates kept plus over_role_cap and its split by role the build's groups file (not staged); pass 2,
  811 kept before the caps (54 guard, 182 trap, 105 form, 125 bridge, 345 answer), 1,449 all alike, 230 below the
  spread, 557 over a role cap; 254 kept (54 guard, 100 trap, 30 bridge, 70 answer), 1,016 rows (near-miss 78, bridge
  62, single 51, multi 23, unanswerable 22, conflict 18); answer cap 70 = rows/grpo_gptoss_pass2.jsonl.report.json
- the rewards: grpo_rewards.correctness's credits (0.7 plus 0.2 x precision and 0.1 x recall, 0.4 plus the same, 0.3,
  0.2, 0.1; 0.6 and 1.0 on an abstention item) = competition/grounded/grpo_rewards.py's CORRECT_CREDIT,
  FORMAT_CREDIT, PRECISION_WEIGHT, RECALL_WEIGHT, CITATION_FAILURE_CREDIT, PARAPHRASE_CREDIT,
  WRONGFUL_ABSTENTION_CREDIT and ABSTENTION_CREDIT
- GRPO training: pass 1 26 steps over one epoch, 30.8 minutes of training (up; 1845.7133 s), job 1,952 s (merge 34 s,
  train 1,913 s, fold 3 s); pass 2 31 steps, 34.9 minutes (up; 2088.2095 s), job 2,208 s (merge 36 s, train 2,165 s,
  fold 4 s) = train/gptoss-grpo-p{1,2}/trainer_state.json (global_step, num_train_epochs, train_runtime) and
  meta.json; 812 completions of 203 groups and 984 of 246, with 28 and 32 completions (7 and 8 groups) held out for
  the eval loss = the same folders' run.log ("Num examples", "Generating train split")
- the folds: rank 96 at alpha 96 after pass 1, rank 128 at alpha 128 after pass 2, 96 modules each =
  train/gptoss-grpo-p{1,2}/fold_adapter_config.json (r, lora_alpha) and fold.log
- recipe values, GRPO: rank 32, alpha 64, loss dapo, z_norm advantages, kl_beta 0, learning rate 2e-5, cosine, warmup
  0.05, 32 completions per step (batch 1 x 32 accumulation), one epoch, seed 42, test_size 0.03, gradient
  checkpointing, eager attention, reset_sinks false = competition/grounded/offline-grpo-gpt-oss-20b-grounded.yaml and
  -pass2.yaml, which hold the same values
- attribution judge: 10.5% of 430 sentences (the entry, 429 answers judged, 0 unparsed), 18.2% of 433 (the base,
  428 judged, 2 unparsed) and 10.2% of 434 (the SFT adapter's own run, 433 judged) =
  judge-nebius/{entry-grpo,base,entry-r2s}_report.json runs.<run>.judges.deepseek-ai/DeepSeek-V4-Pro-0813
  (unsupported, sentences, judged, unparsed); the entry's run is cand/cand, the directory its replies sat in; the
  entry's pass $1.25 (up; 1.2439) = entry-grpo_report.json usd and the last line of entry-grpo.log, at the run's
  --price-in 1.32 and --price-out 3.96
- attribution judge, the earlier passes' cost: $1.25 for the base (up; 1.2429) and $1.38 for the SFT adapter's own
  run (up; 1.3736) = judge-nebius/{base,entry-r2s}_report.json usd
- fresh items, the entry against the SFT adapter in its job: +4.7, 1.3, 8.6 = fresh/bootstrap_r2s-samejob_vs_grpo.json
  metrics.grounded_score.difference 4.7938, difference_ci [1.3021, 8.6668], each rounded down; output tokens +4.7,
  2.6, 7.1 = metrics.mean_output_tokens 4.6566, [2.5639, 7.0986], each rounded up
- fresh items, the entry against the base: +29.1, 24.0, 34.1 = fresh/bootstrap_base_vs_grpo.json 29.1035, [24.0304,
  34.1583], each rounded down; the SFT adapter in the entry's job against the base: +24.3, 19.5, 28.9 =
  fresh/bootstrap_base_vs_r2s-samejob.json 24.3098, [19.5876, 28.9819], each rounded down; the SFT adapter in its own
  first job against the base: +25.3, 20.5, 30.3 = fresh/bootstrap_base_vs_entry.json 25.3346, [20.5063, 30.3490],
  each rounded down
- fresh items, the SFT adapter: 88.1 in the first job (down; 88.1418) = fresh/tuned.summary.json; 87.1 in the
  entry's job (down; 87.1170) as its own result and 87.2 (up) as the entry's baseline =
  fresh/job-grpo/shipped.summary.json subsets.all.summary.grounded_score.mean
- fresh items, the 165 replies to the 55 abstention items that do not open with the sentence: the SFT adapter 28,
  the entry 15 = fresh/job-grpo/{shipped,cand}/metrics.json items.<seed>, answerable false, abstained false
- fresh items, the second job: 22 more replies correct and well formed for the entry than for the SFT adapter, 553
  against 531 of 597, 12 of them on the 165 replies to the abstention items (149 against 137) and 10 on the 432
  answerable ones (404 against 394) = fresh/job-grpo/{cand,shipped}/metrics.json items.<seed>, correct and format_ok
- fresh items, how the set was made: 39 pages = fresh/set/split_report_eval.json documents (40 kept by the crawl,
  fresh/set/crawl_log_eval.json documents, less one that retells an original eval page,
  fresh/set/crawl_filter_report.json); 87% and 82% kept = fresh/set/items_eval.report.json kept_after_checks /
  generated = 180 / 207 = 0.8696 and fresh/set/items_hard_eval.report.json 180 / 219 = 0.8219; the 6,000-token cap =
  make_items.py --max-tokens default, which 3 default-effort calls reached with no reply (fresh/set/usage.jsonl,
  purpose generate:eval, completion_tokens 6000); 200 items run in the first job and 199 scored, 86 bundles =
  fresh/set/fresh_items.report.json selected, final; 199 run in the second = fresh/job-grpo/cand/metrics.json
  run.item_count; no overlap = fresh/overlap_check.json, every count 0 (shared_doc_ids, shared_urls,
  near_duplicates, same_story_pairs, repeated_questions, similar_questions)
- the base at medium and high reasoning effort, Dec 9 job (baselines, rounded up for scores and down for tokens and
  seconds): grounded 77.0 (76.9476) and 84.6 (84.5512), output tokens per reply 238.9 (238.9954) and 701.4 (701.4624),
  seconds per reply 0.54 (0.5409) and 1.49 (1.4921), replies cut at 4,096 tokens 1 and 16 of 1,743 =
  gptoss-base-efforts/{medium,high}.summary.json subsets.all.summary.grounded_score.mean,
  mean_output_tokens.mean, run.latency.mean_seconds and run.truncated_replies
- bootstrap, the entry at low effort against the base at high effort, across the two jobs: grounded score +5.1, 95%
  interval 2.8 to 7.5 = bootstrap/bootstrap_gptoss-high_vs_grpo.json metrics.grounded_score.difference and
  difference_ci = 5.1624, [2.8171, 7.5061], each rounded down; content score +5.3, 3.2 to 7.4 = metrics.content_score
  = 5.3489, [3.2718, 7.4097], each rounded down
- the Dec 9 job: 454 s (up; 453.1) = gptoss-base-efforts/meta.json seconds; $0.75 (up; 0.7490) =
  gptoss-base-efforts/gpu-dec9-summary.json billed_usd_through_19:00
- attribution judge, Muse Spark 1.3 on Meta's API: 9.7% of the entry's 413 judged sentences unsupported (up;
  9.6852) and 18.5% of the base's 414 (down; 18.5990) = judge-meta/{entry-grpo,base}_report.json
  runs.<run>.judges.muse-spark-1.3 (unsupported, sentences); 412 of the entry's 429 answers judged and 410 of the
  base's 430, the other 17 and 20 unparsed (the entry's 17 and 19 of the base's no_content, one of the base's no_json)
  = the same reports (replies, judged, unparsed, unparsed_reasons); 923 calls, $7.56 estimated (up; 7.5518) = calls
  and usd summed over the two reports, at --price-in 1.25 and --price-out 4.25, which with each ledger's prompt and
  completion tokens give its report's usd
- agreement of the two judges on the answers both rated: sentence agreement 0.9734 (base) and 0.9661 (entry), Cohen's
  kappa 0.9258 and 0.8742 = judge-meta/{base,entry-grpo}_both_report.json runs.<run>.agreement
- DeepSeek-V4-Pro's three runs, $3.87 in all (up; 3.8604) = usd summed over judge-nebius/{base,entry-r2s,
  entry-grpo}_report.json

GRPO passes 3 and 3b, which did not ship (grpo-attempt/; ablations set against pass 2, rounded as above):
- pass 3 on top of pass 2, with pass 2's recipe: grpo-attempt/train/gptoss-grpo-p3/recipe.yaml holds every key and value
  of competition/grounded/offline-grpo-gpt-oss-20b-grounded-pass2.yaml but dataset, the rows of its own job; its fold's
  rank, 160 (fold_adapter_config.json r and lora_alpha), is the pass's rank 32 (recipe lora_r) stacked by concat_lora.py
  on a rank-128 adapter, and pass 2's fold is this entry's only rank-128 adapter
  (train/gptoss-grpo-p2/fold_adapter_config.json r; the SFT adapter has rank 64 and pass 1's fold 96); 34 steps in one
  epoch, the learning rate peaking at 2e-5 = trainer_state.json global_step, epoch and log_history learning_rate; its
  sampling run drew 16 samples on each of 2,490 items, 39,836 kept, at temperature 1.0 and seed 4 =
  grpo-attempt/sample/gptoss-grpo-p3-sample/rollouts.jsonl.report.json
- pass 3b, gentler: grpo-attempt/train/gptoss-grpo-p3b2/recipe.yaml is pass 2's recipe with learning_rate 2.0e-06 (and
  save_total_limit 1); 20 steps in one epoch = trainer_state.json global_step and epoch; its fold's rank, 160 =
  fold_adapter_config.json r, stacked on pass 2's like pass 3's. Its first attempt, gptoss-grpo-p3b, failed at the train
  step after 24 s (train/gptoss-grpo-p3b/meta.json); its recipe adds beta: 0.08 (train/gptoss-grpo-p3b/recipe.yaml)
- pass 3 against pass 2 on our eval, one job: +1.8, 95% interval +0.5 to +3.2 =
  grpo-attempt/bootstrap/bootstrap_p2_vs_p3.json metrics.grounded_score.difference and difference_ci = 1.8598, [0.5259,
  3.2604], each rounded down; the steps score 91.2717 (pass 3) and 89.4119 (pass 2) =
  grpo-attempt/gptoss-grpo-p3-eval/{p3,p2}.summary.json subsets.all.summary.grounded_score.mean
- pass 3 against pass 2 on the 199 fresh items, one job: -1.2, 95% interval -3.4 to +0.9 =
  grpo-attempt/bootstrap/bootstrap_p2_vs_p3_fresh.json = -1.1406, [-3.3895, 0.9675], each rounded down; the steps score
  91.0290 and 92.1696 = grpo-attempt/gptoss-grpo-p3-fresh/{p3,p2}.summary.json
- pass 3b against pass 2 on our eval, one job: -0.2, 95% interval -1.5 to +1.1 =
  grpo-attempt/bootstrap/bootstrap_p2_vs_p3b2.json = -0.1554, [-1.4408, 1.1774], each rounded down; on the fresh items:
  0.0, 95% interval -2.1 to +2.0 = grpo-attempt/bootstrap/bootstrap_p2_vs_p3b2_fresh.json = 0.0442, [-2.0590, 2.0860],
  each rounded down; the steps score 88.1208 and 88.2763, and 91.9823 and 91.9381 =
  grpo-attempt/eval-gptoss-p3b2-{main,fresh}/{p3b2,p2}.summary.json
- pass 3's general check: no clear drop = grpo-attempt/gptoss-grpo-p3-general/compare.txt, every task's delta above -2
  paired SE
- the jobs' seconds = each meta.json seconds: sampling 699; training pass 3 2,423 (merge 38, train 2,372, fold 3), pass
  3b's first attempt 57, pass 3b 1,486 (merge 34, train 1,448, fold 3); evals 388 (gptoss-grpo-p3-eval), 338 (-fresh),
  381 and 326 (eval-gptoss-p3b2-main, -fresh); general check 370; 6,468 in all, under Counts the write-up derives

Not staged: run minutes and dollars (the HuggingFace Jobs listing: 14 jobs, 187.1 job-minutes, $15.58; Modal app start
  and stop times for the SFT adapter's training, eval and general check, 69.1, 5.8 and 9.1 minutes, 84.0 in all; Modal's
  billing report for Dec 4 for the GRPO round's 9 apps, $12.89 (up; 12.8891): pass 1's sampling 0.88, the smoke test
  0.59, pass 1 3.39, pass 1's eval 0.83, pass 2's sampling 1.17, pass 2 3.79, the general check 0.83, the eval 0.83 and
  the fresh job 0.58), the GRPO sampling pool (2,490 items: the RL pool's 899, and of the SFT pool 354 near-miss, 373
  unanswerable, 208 bridge and 656 of the others; 1,547 answerable, 62.1%, over all 431 training documents: the items
  file both samplers read, runs/gptoss-grpo-p1-sample/inputs/items.jsonl in the runs dataset), the GRPO rows themselves
  (the dataset's configs gpt-oss_grpo and gpt-oss_grpo_pass2: grpo_gptoss_pass1.jsonl, sha256
  2975deb51d3f1433bb6f3494ee66af96e3b43621b1c074561e6c25ff298e8a76, and grpo_gptoss_pass2.jsonl, sha256
  48b91506b9f7011880aa87af314b0955e8ca1169ab0964e59d334c7c5b0773fc, the hashes the round's notes record for the rows
  each job uploaded; the passes' rows were picked by a script before build_grpo.py had --cap, and the --cap builds whose
  reports rows/ stages reproduce both files byte for byte), every group's rewards and the samplers' rollouts (the
  builds' groups files, 4.8 and 9.0 MB, and the samplers' rollouts.jsonl, 51 and 57 MB, in the runs dataset), the launch
  lines of the GRPO jobs, the adapters' weights (the adapter repository and the runs dataset), the SFT rows' sha256,
  18666ddb25f96bb8... (the full rows file), round 2's 329 abstention rows whose extra sentence cites nothing and the SFT
  adapter's 450 changed and 51 dropped abstention picks, its 1,773 unchanged answerable picks and the rows' origin,
  1,038 base and 1,387 round-1-model replies (build_rft.py's choose and the scorer at 5713b61 over the builders'
  .chosen.jsonl files and the 58 MB rollouts; round 2's rows are no longer published), the sample-pass shares
  (build_rft.py's qualifies over the rollouts: before 5713b61 92.7% of the base's unanswerable samples, 4.8% of multi
  and 8.6% of bridge; at 5713b61 48.9% of unanswerable), the fresh base's replies (the first fresh job's), the control's
  replies (the runs dataset, read for bootstrap_gptoss-basezero_vs_grpo.json), the Gemma 4 GRPO run that set the caps
  (the ft-gemma entry's runs) and the other families' zero-adapter checks.

Not staged either, for passes 3 and 3b: the rows each trained on and their build reports (inputs/grpo.jsonl of runs
  gptoss-grpo-p3 and gptoss-grpo-p3b2 in the runs dataset), so the write-up states no group count or cap for them; the
  steps' replies; the adapters' weights; and the platform: no meta.json names one, and Modal is inferred, since every
  job from Dec 4 on ran through --backend modal, so Modal's billing report for Dec 4 leaves these runs out.

Retrain check (Dec 7: the fine-tuning command, run again from a clean checkout)
- retrain/train_meta.json: finetune.command as committed on Dec 7, from a clean checkout of this branch on one H200 on
  Modal in public.ecr.aws/whitecircle/halo:hopper-1.3.0, as run gptoss-retrain-check-r3. It took 8,154 s, the model
  download included. It wrote its checkpoints under checkpoints/; the command now writes everything under
  /tmp/grounded-train, a form the ft-hf and ft-mistral retrains of Dec 8 ran end to end.
- retrain/sft_trainer_state.json against retrain/shipped_sft_trainer_state.json, from the shipped run gptoss-r2s-sft:
  the same rows in the same order, 75 steps, every step's token count equal and step 1's loss 0.2352 in both; the loss
  matches at every logged step.
- retrain/eval_meta.json and retrain/{shipped,retrained}.summary.json: the shipped adapter, run gptoss-grpo-p2, and
  the retrained one in one Modal job on one H200, on eval_items_v2.jsonl at seeds 0, 1 and 2 with the eval's default
  flags and --latency-probe 20: grounded score 89.4 for the shipped adapter and 89.1 for the retrained one, each
  rounded down from 89.4924 and 89.1815.
- retrain/bootstrap_shipped_vs_retrained.json: paired_bootstrap.py over both runs' replies, 581 items in 165 bundles,
  10,000 draws, seed 0: retrained minus shipped -0.4, 95% interval -1.4 to 0.7 (-0.3109, [-1.3987, 0.7471], each
  rounded down); the interval includes zero.
- Since Dec 8 the command deletes the first merged copy (/tmp/grounded-train/merged) once the first GRPO pass is
  done with it: the second merge starts from the folded adapter, not from that copy. A retrain then holds one
  merged model on disk at a time, not two, and nothing it writes changes.

Counts the write-up derives (python3 competition/results/ft-gpt-oss/writeup_counts.py prints each, rounded as above)
- always answering or always abstaining scores at most 50 = result.metric's formula, 100 x 1/2 x (1 + 0)
- the SFT adapter in the entry's job, as the entry's baseline: grounded score seed std 1.5 (down; 1.5456) and
  answerable items correct 90.4% (up; 90.3994) = gptoss-grpo-p2-eval/shipped.summary.json
  subsets.all.summary.grounded_score.std and answerable_correct.mean x 100; the entry's 90.0% is point [6]
- the Carthage near-miss item, hard_eval-0025-q6: the SFT adapter in the entry's job opens none of its three replies
  with the abstention sentence and the entry all three = gptoss-grpo-p2-eval/{shipped,cand}/metrics.json
  items.<seed>, abstained; the reply the write-up quotes is gptoss-grpo-p2-eval/cand/replies_seed0.jsonl, answer
- attribution judge, answers that cite no passage the scorer reads: the base 40 of its 428 judged answers, all 40 in
  full-width brackets, holding 40 of its 79 unsupported sentences; the entry 2 of 429. In answers that cite a
  passage, 10.0% of the base's sentences are unsupported (down; 10.0257) and 10.1% of the entry's (up; 10.0467) =
  judge-nebius/<run>_seed0_deepseek-ai_DeepSeek-V4-Pro-0813.jsonl verdicts joined by item id to seed 0 of the run's
  metrics.json (cited) and replies_seed0.jsonl (answer), for the base partner-base-gpt-oss-20b/ and for the entry
  gptoss-grpo-p2-eval/cand/
- the three judge runs took 1,307 calls = calls summed over judge-nebius/{base,entry-r2s,entry-grpo}_report.json;
  each run's cost is listed above, in the attribution judge lines of "Numbers in notes and elsewhere"
- fresh pass: Firecrawl ran 47 searches and 100 scrapes, kept 40 pages and used 349 credits =
  fresh/set/crawl_log_eval.json queries, scraped, documents and credits_total; GLM-5.3 on Nebius wrote the items in 98
  calls and 498,763 tokens = fresh/set/usage.jsonl, the rows with service nebius, prompt and completion tokens summed
- the general check's pinned dataset revisions, openai/gsm8k 740312ad, cais/mmlu c30699e8, google/IFEval 966cd895
  and gorilla-llm/Berkeley-Function-Calling-Leaderboard 61fc0608 = competition/grounded/build_general_items.py
- the GRPO passes that did not ship: their 9 staged jobs took 6,468 s = the seconds of every meta.json under
  grpo-attempt/, summed
- the base at low (the headline run), medium and high effort beside the entry at low effort, each base rounded as a
  baseline and the entry as the entry = partner-base-gpt-oss-20b/default.summary.json,
  gptoss-base-efforts/{medium,high}.summary.json and gptoss-grpo-p2-eval/cand.summary.json subsets.all.summary:
  grounded score seed std 1.9, 1.8, 0.8 and 0.9 (grounded_score.std; 1.9568, 1.8726, 0.8563, 0.8201); content score
  80.4, 83.3, 86.3 and 91.6 (80.3233, 83.2346, 86.2574, 91.6063); format compliance 77.7, 86.7, 94.0 and 97.9
  (format_ok x 100; 77.6248, 86.6322, 93.9185, 97.9920); abstention items opened with the sentence 78.1, 83.7, 85.1
  and 93.1 (abstain_exact x 100; 78.0045, 83.6735, 85.0340, 93.1973); answerable items correct 82.7, 82.8, 87.5 and
  90.0 (answerable_correct x 100; 82.6421, 82.7957, 87.4808, 90.0154)
- where the entry's lead over the base at high effort sits: of the 441 replies to the 147 abstention items, 396
  correct and well formed for the entry against 363, and of the 1,302 answerable replies 1,167 against 1,130 =
  gptoss-grpo-p2-eval/cand/metrics.json and gptoss-base-efforts/high/metrics.json items.<seed>, correct and
  format_ok, counted over seeds 0-2
- the base at high effort writes 8.6 times the entry's output tokens (down; 701.4624 / 81.0671 = 8.6529); its 16
  replies cut at 4,096 tokens (output_tokens 4,096 in gptoss-base-efforts/high/metrics.json: 9 bridge, 3 near-miss, 2
  single, 1 multi and 1 unanswerable, none answered) put its grounded score at most at 85.5 (up; 85.4656) when each
  is counted correct and well formed, every seed rescored that way
- the second judge, Muse Spark 1.3, the same way as the first: the base's 40 judged answers that cite no passage the
  scorer reads, all in full-width brackets, hold 40 of its 77 unsupported sentences; in answers that cite a passage,
  10.0% of the base's sentences are unsupported (down; 10.0000) and 9.3% of the entry's (up; 9.2457) =
  judge-meta/<run>_seed0_muse-spark-1.3.jsonl joined as the first judge's are; every answer it left without a verdict,
  20 of the base's and 17 of the entry's (37 of the 859 sent), took two calls that each ran to the 4,000-token output
  budget, reasoning taking at least 99.7% of each one's completion tokens = the unparsed records' calls 2,
  completion_tokens 8,000 and reasoning_tokens
- the two judges on the answers both rated (the same item, seed and answer sha256, a verdict from each): 410 of the
  base's answers with 414 sentences, the same verdict on 403, and 412 of the entry's with 413 sentences, the same
  verdict on 399: 822 answers, 827 sentences and 802 alike; Muse Spark alone calls 5 sentences unsupported, 3 of the
  base's and 2 of the entry's, and DeepSeek-V4-Pro alone 2, one on each side = the verdicts of
  judge-nebius/<run>_seed0_deepseek-ai_DeepSeek-V4-Pro-0813.jsonl and judge-meta/<run>_seed0_muse-spark-1.3.jsonl,
  paired sentence by sentence; judge-meta/<run>_both_report.json agreement.sentences counts the same sentences

Real-application trial (real-applications/ and real-applications-more/, Dec 11; the write-up's "Tried on this week's news")
- The questions and bundles are the first trial's, committed in our working repository at 2026-12-11 03:03:42 UTC
  (real-applications/README.md) before any search or model run. These runs started at 03:56 UTC, and their reading
  rules were committed at 04:04:47 UTC, before any reply was fetched (real-applications-more/README.md, which also
  lists the conventions set after reading). The replies were read by Claude Code, an AI agent, beside the judge.
  This copy of real-applications/ is that repository's commit 215580a, with results.md's Spend section no longer
  naming our Modal workspace; real-applications-more/ is its commit 59730ff. In both folders, README.md and
  results.md open with a note that Claude Code, an AI agent, read the replies; no person did.
- 16 registered bundles, 8 holding an answer and 8 none = real-applications/bundle_assessment.jsonl
- the entry: 9 answered, 7 with the fixed sentence, 0 declined in its own words; 8 of 9 answers with every sentence cited,
  6 supported; 14 right calls. The base: 9 answered, 7 with the fixed sentence, 0 in its own words; 7 of 9
  cited, 6 supported; 15 right calls = real-applications-more/assessment.jsonl, entry ft-gpt-oss, bundle
  registered: reply_type, every_sentence_cited and cited_ids_real, all_supported (the judge's verdict, or the reading's
  where judge_and_hand_differ), right_call
- the quoted replies = real-applications-more/replies.jsonl: q13 (the Bank of Japan answer), q12 (the Nasdaq-100 answer)
