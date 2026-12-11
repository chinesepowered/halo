competition/results/ft-inkling/README.txt

Where each number of competition/submission.yaml comes from. Paths are relative to this folder. Every eval score is
  on eval_items_v2.jsonl (581 items, sha256 83c309803d66dd6a...), the mean over sampling seeds 0, 1 and 2, at low
  thinking effort unless a run says otherwise, in vLLM 0.35.0rc1.dev111+g3d7020db2 (the image
  vllm/vllm-openai@sha256:4d062f862c8e905f99e5a0927d2833d042982e39e0ae2287b50e2500d0532cca) on one H200.

Runs: each folder carries its job's label in our runs dataset, as its meta.json does. Round 3, the entry, is
  inkling2-tuned-r3p2: the adapter GRPO pass 2 folded, from the training run grpo-inkling2-r3p2. Pass 1 is
  inkling2-tuned-r3 (training run grpo-inkling2-r3), round 2 is inkling2-tuned-r2 and round 1 is inkling2-tuned. In
  file names r3p2 is round 3 and r3 is pass 1, except in fresh/job-r2r3/ and judge-nebius/, where r3 is round 3, the
  entry: job-r2r3's step r3 ran on 7e63917, round 3's tree, after pass 2's training ended, and every answer_sha256 in
  judge-nebius/entry-r3_seed0_*.jsonl is that of an answer in inkling2-tuned-r3p2/replies_seed0.jsonl.

Scorer: every grounded number is the runs' saved replies rescored on CPU with competition/grounded at 5713b61, whose
  scorer counts an abstention as well formed only when its optional second sentence cites a passage the documents
  hold, as the prompt asks; 7e63917 and f1bd8de hold scoring.py, eval_report.py and paired_bootstrap.py unchanged.
  Each <step>.report.log and <step>.summary.json is eval_report.py over the run directory, as hfjobs_eval.py's report
  step runs it on the standard and hard items; each metrics.json holds scoring.py --replies' per_seed, summary and
  items over the run's replies, with the run block the job wrote (the zero-adapter checks' on the 60 items they
  answered); each bootstrap report is paired_bootstrap.py over the two runs' replies. The base's job and both
  zero-adapter checks ran the scorer before 5713b61, and under it eval_report.py reproduces each of their own reports
  byte for byte; the tuned runs' jobs ran the scorer at 5713b61, and the rescoring reproduces their reports byte for
  byte, round 3's, pass 1's and the second fresh job's included. The general checks do not use that rule and are as
  the jobs wrote them. Round 1's row builder report describes its rows under the scorer before 5713b61; round 2's
  rows were built under the scorer at 5713b61.

Code: the base's job, the zero-adapter check at temperature 0, round 1's sampling, the replay sampling and round 1's
  training ran competition/grounded at c3480c3; round 1's eval and general check and round 2's samplings, training,
  eval and general check ran it at 4a8189b, which differs from c3480c3 only in scoring.py, run_eval.sh's vLLM
  check, images.py's version table, the README and tests. Round 3's jobs ran the inkling-grpo branch: pass 1's
  sampling ran competition/grounded as at fa19f45 plus a draft of the pass-1 recipe that differs from 14185f4's only
  in lacking gradient_checkpointing; pass 1's training ran 14185f4; pass 1's eval and general check ran
  d849be6 before its test was added; pass 2's two samplings ran d849be6; pass 2's training, round 3's eval, its
  general check and the second fresh job ran 7e63917. From 4a8189b to 7e63917 the eval's code (eval.py, scoring.py,
  eval_report.py, run_eval.sh, images.py and the Inkling profile) is unchanged. The staged meta.json files name each
  job's tree, and hf_runs.tree_digest over these commits reproduces those names: 14185f4 8273728c8d883de5, d849be6
  dba045bed96b99d7, 7e63917 107e41b052cf182b. The trees of pass 1's sampling (aa6ac80e7ffd5a7c) and of its eval and
  general check (ee2a5f60c2ac54d5) were working trees that no commit reproduces; both are in the runs dataset, and
  their competition/grounded differs from fa19f45 and d849be6 as said. The zero-adapter check at temperature 1.0 ran
  a tree from before c3480c3. f1bd8de, the commit that names the GRPO rows, changes the pass-1 recipe's dataset line
  and comments, adds the pass-2 recipe, and changes two tests and the README: both GRPO jobs trained on these recipes'
  keys with the uploaded rows in place of the published configs.

Rounding (AGENTS.md: never round a result in the participant's favour): the entry, round 3, rounds higher-is-better down
  and output tokens, latency and false abstention up; a baseline rounds against the trained run it is compared with
  (higher-is-better up, tokens and latency down), so round 2 rounds down as an ablation and up as the entry's baseline,
  and pass 1 and round 1, ablations only, round down; in the general check, where shorter replies are the failure to
  watch, output tokens round away from the other side, and so do the two sides of each zero-adapter check, whose claim
  is closeness (equal values round down together); a bootstrap difference and its bounds round against the trained run
  on its "ours" side (a score difference down, a token difference up, toward fewer tokens saved), and the bootstrap of
  the base at default effort against the base at low effort, two baselines, rounds the default's gain up and its extra
  tokens down; a general-check delta rounds down, with its paired SE down for a drop or no change and up for a gain. On
  the fresh items, round 2's score in the entry's job rounds up where it is the entry's baseline (93.0) and down where
  it is round 2's own result beside its bootstrap (92.9). A seed standard deviation rounds up for the entry and down
  for a baseline. An attribution judge's share of unsupported sentences, where lower is better, rounds up for a
  tuned run and down for the base. Float noise below 1e-9 is cleared before rounding.

Folders
- inkling-base/: the base model's job on Modal: at low effort (low.*, low/metrics.json and its replies
  low/replies_seed<N>.jsonl), the headline baseline, and at the template's default effort, level 0.9 (default.*,
  default/metrics.json, default/replies_seed<N>.jsonl); meta.json (step seconds, code tree).
- inkling2-tuned-r3p2/: the entry, round 3, in its own Modal job: report, summary, metrics.json, its replies at seeds
  0-2 (replies_seed<N>.jsonl) and meta.json.
- inkling2-tuned-r3/: pass 1 in its own Modal job: the same files.
- inkling2-tuned-r2/: round 2, the SFT adapter both GRPO passes start from and the previous entry, in its own Modal
  job: the same files.
- inkling2-tuned/: round 1 in its own Modal job: report, summary, metrics.json, meta.json.
- inkling-zero-check/: the first 60 eval items at seed 0 and temperature 1.0, the base without and with an all-zero
  rank-64 adapter in one job: reports, summaries, metrics.json, both runs' replies and compare_replies.py's output.
- inkling-zero-greedy/: the same at temperature 0.
- general/: general checks, each with metrics.json per side, general_check.py compare's output (compare.txt) and
  meta.json: inkling2-general-r3p2, the entry's tuned side alone in its own job, whose compare.txt
  (general_check.py compare at f1bd8de) sets it against the base side of inkling2-general-r3; inkling2-general-r3,
  the base and pass 1 in one job; inkling2-general-r2, the base and round 2 in one job; inkling2-general, the base and
  round 1 in one job.
- bootstrap/: paired_bootstrap.py reports: 581 items in 165 bundles, 10,000 draws, seed 0, seeds 0-2 per side. The
  _vs_r3p2 files set the entry against the base at low and default effort and against round 2, the _vs_r3 files set
  pass 1 against the same three, and the rest are round 2's and round 1's.
- rows/: up to 10 rows of each grounded kind and each replay stratum, verbatim and drawn with seed 0, from round 2's
  4,049 SFT rows the dataset publishes as inkling_sft, with an index of each row's line in the full file, its item or
  replay-prompt id and kind; the samplers' reports (rollouts_round1.jsonl for the base, rollouts_round2_traps.jsonl
  and rollouts_round2_rest.jsonl for the round-1 model, replay_sft.jsonl, rollouts_grpo_pass1.jsonl for round 2's
  model at seed 2, rollouts_grpo_pass2_seed3.jsonl and rollouts_grpo_pass2_seed4.jsonl for pass 1's model), the SFT
  builders' reports of each round's rows (sft_train_inkling2_rft.jsonl, round 1; sft_train_inkling2_r2.jsonl, round
  2) and mixes (..._mix.jsonl), and build_grpo.py's reports of the GRPO rows: grpo_inkling2_r3.jsonl (pass 1),
  grpo_inkling2_r3p2_pooled.jsonl (pass 2, both draws pooled) and grpo_inkling2_r3p2.jsonl (pass 2's first draw
  alone, which did not train).
- train/: each training's trainer_state.json and meta.json: inkling2-sft-r2 (round 2) and inkling2-sft (round 1);
  for the GRPO passes grpo-inkling2-r3 (pass 1) and grpo-inkling2-r3p2 (pass 2) also the trainer's run.log, the fold
  step's log (fold.log) and the folded adapter's adapter_config.json (fold_adapter_config.json).
- judge-nebius/: DeepSeek-V4-Pro on Nebius Token Factory judging seed 0's answers to answerable items
  (judge_attribution.py): per run its verdicts, log and report. entry-r3 is the entry, entry-r2 round 2 and base-low
  the base at low effort. The entry's pass wrote its token ledger beside its verdicts, the earlier passes to a shared
  ledger, not staged.
- judge-meta/: a second judge, Muse Spark 1.3 on Meta's API (judge_attribution.py judge --base-url
  https://api.meta.ai/v1 --model muse-spark-1.3 --price-in 1.25 --price-out 4.25, the same code and rubric, sha256
  862f3c05441ece73...), on Dec 9, over the same seed-0 answers as judge-nebius/'s base-low and entry-r3: the base at
  low effort (base_*, inkling-base/low/replies_seed0.jsonl) and the entry (entry_*,
  inkling2-tuned-r3p2/replies_seed0.jsonl), per run its verdicts, log and report. Each verdict file holds the same
  (item, seed, answer_sha256) keys as the DeepSeek-V4-Pro file of the same run.
- inkling-samejob-dec9/: one Modal job on one H200 on Dec 9 that ran the eval command on the base at low effort
  (low.*, low/), on the base at its template's default effort (default.*, default/) and on the published adapter, the
  entry (tuned.*, tuned/), with each run's replies at seeds 0-2; section "Same-job check" below.
- fresh/: the fresh-items check, 199 items written after round 2's training from 39 pages of Dec 3-4, 2026 (sha256
  5289f9d443b02218...; the dataset publishes the file as fresh/fresh_items_dec3-4.jsonl, config fresh_eval). Two
  Modal jobs on one H200 answered them with the headline flags. job-base-r2/ is the first, the base and round 2 on
  200 items, with its meta.json, eval logs, eval_report.py output and 200-item bootstrap as the job and the first
  check wrote them (tuned.* is round 2). The files at the top rescore its saved replies on CPU without the dropped
  item (hard_eval-0033-q4, a conflict item whose fact, the 2026 Formula 1 champion, a training item teaches):
  base.summary.json and base.report.log, r2.summary.json and r2.report.log with eval_report.py, and
  bootstrap_base-low_vs_r2.json with paired_bootstrap.py (199 items in 86 bundles, 10,000 draws, seed 0, seeds 0-2
  per side). job-r2r3/ is the second job, round 2 and the entry on the 199 items in one job, on the same requests and
  seeds: meta.json, both steps' logs, reports, summaries and metrics.json. bootstrap_base-low_vs_r3p2.json,
  bootstrap_r2-job2_vs_r3p2.json and bootstrap_base-low_vs_r2-job2.json set the entry against the base and against
  round 2 in its job, and round 2 in that job against the base; the base's side is its first-job replies of the 199
  items. overlap_check.json is check_overlap.py's report on the 199 items against every training and eval file
  (set/overlap_inputs.txt lists them); set/ holds the crawl log, the split and verification reports, the set's report
  and the generation's usage ledger.
- heldout/: overlap_final.json, check_overlap.py's report on the pipeline's 3,968 verified training items
  (items_train.jsonl and items_hard_train.jsonl) against its 687 held-out items, the eval's 581 (items_eval_final.jsonl
  and items_hard_eval.jsonl: eval_items_v2.jsonl's items, questions and documents before the accepted variants were
  added) and the pilot's 106 (items_pilot_final.jsonl and items_hard_pilot.jsonl). Its similar-question list is
  items_similar_to_heldout.jsonl: the 5 of those 7 training items in the SFT pool are never sampled, and the RL pool
  leaves out the 1 it held. crawl_log_eval.json is crawl.py's log of the pass that fetched the eval and pilot pages:
  its search window and accept_from, the date before which the pass drops a page (its runs and credits fields are
  empty); every one of the eval's 94 pages is among its 103 kept documents.

- real-applications/: the trial's protocol and inputs, which all seven entries share (Dec 11): the twenty questions
  written down before any search, the searches, pages and bundles, and ft-meta's and ft-hf's replies; results.md first.
- real-applications-more/: the same items answered by the five other entries, base and tuned, seed 0: the replies,
  the assessment, the judge's verdicts, each job's launch record (runs/) and the tools; README.md gives the commands,
  results.md the results. Section "Real-application trial" below.
result.baseline and result.value
- result.baseline 85.3: point [1] below.
- result.value 95.4: point [1] below.
- run.minutes 180: run.command, which is finetune.command, as committed on Dec 7 and run from a clean checkout on one
  H200: 10,759 s with the model download = retrain/train_meta.json, step 'run' seconds, rounded up to whole minutes
  (Retrain check, below).

result.points (manifest value = unrounded source value, rounded as stated)
[1] grounded score at low effort, baseline the base without an adapter (paired bundle bootstrap +10.1, 95% interval +8.0 to +12.5)
    baseline 85.3 = inkling-base/low.summary.json subsets.all.summary.grounded_score.mean = 85.2644, rounded up
    value 95.4 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.grounded_score.mean = 95.4466, rounded down
[2] content score (grounded score minus the well-formed check, so uncited sentences, bracket form, an abstention's added sentences and leftover chat markup pass; answers still need the gold answer, a gold citation and no missing id, abstentions the exact opening sentence)
    baseline 88.2 = inkling-base/low.summary.json subsets.all.summary.content_score.mean = 88.1611, rounded up
    value 96.6 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.content_score.mean = 96.6261, rounded down
[3] exact abstention on the 147 unanswerable and near-miss items, %
    baseline 77.6 = inkling-base/low.summary.json subsets.all.summary.abstain_exact.mean x 100 = 77.5510, rounded up
    value 94.5 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 94.5578, rounded
      down
[4] near-miss items (75) correct and well formed, %
    baseline 69.8 = inkling-base/low.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 69.7778, rounded up
    value 92.8 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 92.8889, rounded
      down
[5] unanswerable items (72) correct and well formed, %
    baseline 80.1 = inkling-base/low.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 80.0926, rounded up
    value 93.5 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 93.5185,
      rounded down
[6] single items (278) correct and well formed, %
    baseline 99.3 = inkling-base/low.summary.json subsets.all.kinds.single.strict.mean x 100 = 99.2806, rounded up
    value 99.6 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.kinds.single.strict.mean x 100 = 99.6403, rounded
      down
[7] multi items (81) correct and well formed, %
    baseline 93.1 = inkling-base/low.summary.json subsets.all.kinds.multi.strict.mean x 100 = 93.0041, rounded up
    value 95.0 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.kinds.multi.strict.mean x 100 = 95.0617, rounded
      down
[8] bridge items (35) correct and well formed, %
    baseline 75.3 = inkling-base/low.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 75.2381, rounded up
    value 90.4 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 90.4762, rounded
      down
[9] conflict items (40) correct and well formed, %
    baseline 94.2 = inkling-base/low.summary.json subsets.all.kinds.conflict.strict.mean x 100 = 94.1667, rounded up
    value 95.8 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.kinds.conflict.strict.mean x 100 = 95.8333, rounded
      down
[10] citation precision, %
    baseline 96.4 = inkling-base/low.summary.json subsets.all.summary.citation_precision.mean x 100 = 96.3070, rounded
      up
    value 96.7 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.citation_precision.mean x 100 = 96.7102,
      rounded down
[11] citation recall, %
    baseline 94.6 = inkling-base/low.summary.json subsets.all.summary.citation_recall.mean x 100 = 94.5853, rounded up
    value 94.3 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.citation_recall.mean x 100 = 94.3932,
      rounded down
[12] format compliance, %
    baseline 94.8 = inkling-base/low.summary.json subsets.all.summary.format_ok.mean x 100 = 94.7791, rounded up
    value 98.6 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.format_ok.mean x 100 = 98.6231, rounded down
[13] false abstention: answerable replies that open with the abstention sentence, % (lower is better)
    baseline 0.1 = inkling-base/low.summary.json subsets.all.summary.false_abstain.mean x 100 = 0.1536, rounded down
    value 0.4 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.false_abstain.mean x 100 = 0.3072, rounded up
[14] output tokens per reply, reasoning included (lower is better)
    baseline 194.2 = inkling-base/low.summary.json subsets.all.summary.mean_output_tokens.mean = 194.2737, rounded down
    value 186.0 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 185.9598, rounded
      up
[15] latency per reply in seconds, one request at a time (lower is better; slower with the adapter in vLLM's LoRA slot)
    baseline 0.96 = inkling-base/low/metrics.json run.latency.mean_seconds = 0.9623, rounded down
    value 1.52 = inkling2-tuned-r3p2/metrics.json run.latency.mean_seconds = 1.5110, rounded up
[16] replies to the 147 abstention items, seeds 0 to 2, that open with the abstention sentence and add a sentence that cites nothing, of 441 (lower is better)
    baseline 11 = inkling-base/low/replies_seed<N>.jsonl, the replies to the 147 abstention items (answerable false in
      inkling-base/low/metrics.json items.<seed>) whose answer, split by scoring.split_reply at 5713b61, opens with the
      abstention sentence and holds after it a sentence with no citation (scoring.sentences at 5713b61): counted over
      seeds 0-2 (a count, exact)
    value 6 = inkling2-tuned-r3p2/replies_seed<N>.jsonl, the same count over inkling2-tuned-r3p2/metrics.json's
      abstention items (a count, exact)
[17] grounded score, baseline the base at its template's default effort (level 0.9) (bootstrap +7.5, 95% interval +5.5 to +9.4)
    baseline 88.0 = inkling-base/default.summary.json subsets.all.summary.grounded_score.mean = 87.9453, rounded up
    value 95.4 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.grounded_score.mean = 95.4466, rounded down
[18] output tokens per reply, baseline the base at its template's default effort (level 0.9) (lower is better; bootstrap -102.2, 95% interval -116.3 to -89.2)
    baseline 288.1 = inkling-base/default.summary.json subsets.all.summary.mean_output_tokens.mean = 288.1888, rounded
      down
    value 186.0 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 185.9598, rounded
      up
[19] latency per reply in seconds, baseline the base at its template's default effort (level 0.9) (lower is better; slower with the adapter)
    baseline 1.16 = inkling-base/default/metrics.json run.latency.mean_seconds = 1.1669, rounded down
    value 1.52 = inkling2-tuned-r3p2/metrics.json run.latency.mean_seconds = 1.5110, rounded up
[20] content score, baseline the base at its template's default effort (level 0.9)
    baseline 91.3 = inkling-base/default.summary.json subsets.all.summary.content_score.mean = 91.2589, rounded up
    value 96.6 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.content_score.mean = 96.6261, rounded down
[21] exact abstention, baseline the base at its template's default effort (level 0.9), %
    baseline 84.0 = inkling-base/default.summary.json subsets.all.summary.abstain_exact.mean x 100 = 83.9002, rounded up
    value 94.5 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 94.5578, rounded
      down
[22] near-miss items correct and well formed, baseline the base at its template's default effort (level 0.9), %
    baseline 77.8 = inkling-base/default.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 77.7778, rounded
      up
    value 92.8 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 92.8889, rounded
      down
[23] unanswerable items correct and well formed, baseline the base at its template's default effort (level 0.9), %
    baseline 83.4 = inkling-base/default.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 83.3333,
      rounded up
    value 93.5 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 93.5185,
      rounded down
[24] grounded score, baseline round 2, the SFT adapter the GRPO passes start from (bootstrap +5.6, 95% interval +3.5 to +7.7)
    baseline 89.9 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.grounded_score.mean = 89.8453, rounded up
    value 95.4 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.grounded_score.mean = 95.4466, rounded down
[25] content score, baseline round 2
    baseline 92.5 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.content_score.mean = 92.4695, rounded up
    value 96.6 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.content_score.mean = 96.6261, rounded down
[26] exact abstention, baseline round 2, %
    baseline 86.2 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 86.1678, rounded
      up
    value 94.5 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 94.5578, rounded
      down
[27] near-miss items correct and well formed, baseline round 2, %
    baseline 77.4 = inkling2-tuned-r2/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 77.3333,
      rounded up
    value 92.8 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 92.8889, rounded
      down
[28] unanswerable items correct and well formed, baseline round 2, %
    baseline 88.9 = inkling2-tuned-r2/tuned.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 88.8889,
      rounded up
    value 93.5 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 93.5185,
      rounded down
[29] single items correct and well formed, baseline round 2, %
    baseline 99.2 = inkling2-tuned-r2/tuned.summary.json subsets.all.kinds.single.strict.mean x 100 = 99.1607, rounded
      up
    value 99.6 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.kinds.single.strict.mean x 100 = 99.6403, rounded
      down
[30] multi items correct and well formed, baseline round 2, %
    baseline 95.5 = inkling2-tuned-r2/tuned.summary.json subsets.all.kinds.multi.strict.mean x 100 = 95.4733, rounded up
    value 95.0 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.kinds.multi.strict.mean x 100 = 95.0617, rounded
      down
[31] bridge items correct and well formed, baseline round 2, %
    baseline 82.0 = inkling2-tuned-r2/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 81.9048, rounded
      up
    value 90.4 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 90.4762, rounded
      down
[32] conflict items correct and well formed, baseline round 2, %
    baseline 95.0 = inkling2-tuned-r2/tuned.summary.json subsets.all.kinds.conflict.strict.mean x 100 = 95.0000, rounded
      up
    value 95.8 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.kinds.conflict.strict.mean x 100 = 95.8333, rounded
      down
[33] citation precision, baseline round 2, %
    baseline 96.9 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.citation_precision.mean x 100 = 96.8361,
      rounded up
    value 96.7 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.citation_precision.mean x 100 = 96.7102,
      rounded down
[34] citation recall, baseline round 2, %
    baseline 94.5 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.citation_recall.mean x 100 = 94.4316,
      rounded up
    value 94.3 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.citation_recall.mean x 100 = 94.3932,
      rounded down
[35] format compliance, baseline round 2, %
    baseline 96.4 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.format_ok.mean x 100 = 96.3282, rounded up
    value 98.6 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.format_ok.mean x 100 = 98.6231, rounded down
[36] false abstention, baseline round 2, % (lower is better)
    baseline 0.1 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.false_abstain.mean x 100 = 0.1536, rounded
      down
    value 0.4 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.false_abstain.mean x 100 = 0.3072, rounded up
[37] output tokens per reply, baseline round 2 (lower is better; bootstrap +4.3, 95% interval +0.4 to +8.2: the entry writes more)
    baseline 181.7 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 181.7223,
      rounded down
    value 186.0 = inkling2-tuned-r3p2/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 185.9598, rounded
      up
[38] latency per reply in seconds, baseline round 2, each in its own job (lower is better)
    baseline 1.28 = inkling2-tuned-r2/metrics.json run.latency.mean_seconds = 1.2893, rounded down
    value 1.52 = inkling2-tuned-r3p2/metrics.json run.latency.mean_seconds = 1.5110, rounded up
[39] zero-adapter check, the first 60 eval items at seed 0 and temperature 1.0: grounded score, baseline the base, value the base through an all-zero rank-64 LoRA adapter in vLLM's LoRA slot (34 of 60 replies identical)
    baseline 99.0 = inkling-zero-check/base.summary.json subsets.all.summary.grounded_score.mean = 98.9362, rounded
      (away from the other side) up
    value 96.1 = inkling-zero-check/zero.summary.json subsets.all.summary.grounded_score.mean = 96.1538, rounded (away
      from the other side) down
[40] zero-adapter check at temperature 1.0: content score
    baseline 100.0 = inkling-zero-check/base.summary.json subsets.all.summary.content_score.mean = 100.0000, rounded
      (away from the other side) up
    value 96.1 = inkling-zero-check/zero.summary.json subsets.all.summary.content_score.mean = 96.1538, rounded (away
      from the other side) down
[41] zero-adapter check, the same 60 items at temperature 0: grounded score (34 of 60 replies identical)
    baseline 92.3 = inkling-zero-greedy/base.summary.json subsets.all.summary.grounded_score.mean = 92.3077, rounded
      (away from the other side) down
    value 96.2 = inkling-zero-greedy/zero.summary.json subsets.all.summary.grounded_score.mean = 96.1538, rounded (away
      from the other side) up
[42] zero-adapter check at temperature 0: content score
    baseline 96.1 = inkling-zero-greedy/base.summary.json subsets.all.summary.content_score.mean = 96.1538, rounded
      (equal to the other side) down
    value 96.1 = inkling-zero-greedy/zero.summary.json subsets.all.summary.content_score.mean = 96.1538, rounded (equal
      to the other side) down
[43] general check, math (GSM8K, 150 items), %, the tuned side in its own job against the base side of pass 1's job
    baseline 96.3 = general/inkling2-general-r3/base/metrics.json summary.math.mean x 100 = 96.2222, rounded up
    value 96.2 = general/inkling2-general-r3p2/tuned/metrics.json summary.math.mean x 100 = 96.2222, rounded down
[44] general check, knowledge (MMLU, 200 items), %, the tuned side in its own job against the base side of pass 1's job
    baseline 87.4 = general/inkling2-general-r3/base/metrics.json summary.knowledge.mean x 100 = 87.3333, rounded up
    value 88.6 = general/inkling2-general-r3p2/tuned/metrics.json summary.knowledge.mean x 100 = 88.6667, rounded down
[45] general check, instruction following (IFEval, 120 items), %, the tuned side in its own job against the base side of pass 1's job
    baseline 90.6 = general/inkling2-general-r3/base/metrics.json summary.instruction_following.mean x 100 = 90.5556,
      rounded up
    value 92.5 = general/inkling2-general-r3p2/tuned/metrics.json summary.instruction_following.mean x 100 = 92.5000,
      rounded down
[46] general check, tool use (BFCL simple, 60 items), %, the tuned side in its own job against the base side of pass 1's job
    baseline 94.5 = general/inkling2-general-r3/base/metrics.json summary.tool_use.mean x 100 = 94.4444, rounded up
    value 93.8 = general/inkling2-general-r3p2/tuned/metrics.json summary.tool_use.mean x 100 = 93.8889, rounded down
[47] general check, output tokens per reply, the tuned side in its own job against the base side of pass 1's job
    baseline 410.5 = general/inkling2-general-r3/base/metrics.json summary.mean_output_tokens.mean = 410.4189, rounded
      (away from the other side) up
    value 385.3 = general/inkling2-general-r3p2/tuned/metrics.json summary.mean_output_tokens.mean = 385.3497, rounded
      (away from the other side) down
[48] ablation, GRPO pass 1 (one rank-32 pass on round 2's model, folded with round 2's adapter to rank 96): grounded score, baseline round 2 (bootstrap +1.6, 95% interval -0.4 to +3.7: no measured gain, so pass 2 ran)
    baseline 89.9 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.grounded_score.mean = 89.8453, rounded up
    value 91.4 = inkling2-tuned-r3/tuned.summary.json subsets.all.summary.grounded_score.mean = 91.4710, rounded down
[49] ablation, pass 1: grounded score, baseline the base at low effort (bootstrap +6.2, 95% interval +4.1 to +8.3)
    baseline 85.3 = inkling-base/low.summary.json subsets.all.summary.grounded_score.mean = 85.2644, rounded up
    value 91.4 = inkling2-tuned-r3/tuned.summary.json subsets.all.summary.grounded_score.mean = 91.4710, rounded down
[50] ablation, pass 1: grounded score, baseline the base at its template's default effort (level 0.9) (bootstrap +3.5, 95% interval +1.7 to +5.4)
    baseline 88.0 = inkling-base/default.summary.json subsets.all.summary.grounded_score.mean = 87.9453, rounded up
    value 91.4 = inkling2-tuned-r3/tuned.summary.json subsets.all.summary.grounded_score.mean = 91.4710, rounded down
[51] ablation, pass 1: exact abstention, baseline round 2, %
    baseline 86.2 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 86.1678, rounded
      up
    value 89.1 = inkling2-tuned-r3/tuned.summary.json subsets.all.summary.abstain_exact.mean x 100 = 89.1156, rounded
      down
[52] ablation, pass 1: near-miss items correct and well formed, baseline round 2, %
    baseline 77.4 = inkling2-tuned-r2/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 77.3333,
      rounded up
    value 83.1 = inkling2-tuned-r3/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 83.1111, rounded
      down
[53] ablation, pass 1: unanswerable items correct and well formed, baseline round 2, %
    baseline 88.9 = inkling2-tuned-r2/tuned.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 88.8889,
      rounded up
    value 89.3 = inkling2-tuned-r3/tuned.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 89.3519,
      rounded down
[54] ablation, pass 1: bridge items correct and well formed, baseline round 2, %
    baseline 82.0 = inkling2-tuned-r2/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 81.9048, rounded
      up
    value 84.7 = inkling2-tuned-r3/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 84.7619, rounded down
[55] ablation, pass 1: multi items correct and well formed, baseline round 2, %
    baseline 95.5 = inkling2-tuned-r2/tuned.summary.json subsets.all.kinds.multi.strict.mean x 100 = 95.4733, rounded up
    value 95.0 = inkling2-tuned-r3/tuned.summary.json subsets.all.kinds.multi.strict.mean x 100 = 95.0617, rounded down
[56] ablation, pass 1: conflict items correct and well formed, baseline round 2, %
    baseline 95.0 = inkling2-tuned-r2/tuned.summary.json subsets.all.kinds.conflict.strict.mean x 100 = 95.0000, rounded
      up
    value 92.5 = inkling2-tuned-r3/tuned.summary.json subsets.all.kinds.conflict.strict.mean x 100 = 92.5000, rounded
      down
[57] ablation, pass 1: false abstention, baseline round 2, % (lower is better)
    baseline 0.1 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.false_abstain.mean x 100 = 0.1536, rounded
      down
    value 0.4 = inkling2-tuned-r3/tuned.summary.json subsets.all.summary.false_abstain.mean x 100 = 0.3072, rounded up
[58] ablation, pass 1: output tokens per reply, baseline round 2 (lower is better; bootstrap +3.8, 95% interval +0.6 to +6.7)
    baseline 181.7 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 181.7223,
      rounded down
    value 185.5 = inkling2-tuned-r3/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 185.4280, rounded
      up
[59] ablation, pass 1: latency per reply in seconds, baseline round 2, each in its own job (lower is better)
    baseline 1.28 = inkling2-tuned-r2/metrics.json run.latency.mean_seconds = 1.2893, rounded down
    value 1.40 = inkling2-tuned-r3/metrics.json run.latency.mean_seconds = 1.3936, rounded up
[60] ablation, pass 1: general check math, % (base and pass 1 in one job)
    baseline 96.3 = general/inkling2-general-r3/base/metrics.json summary.math.mean x 100 = 96.2222, rounded up
    value 96.4 = general/inkling2-general-r3/tuned/metrics.json summary.math.mean x 100 = 96.4444, rounded down
[61] ablation, pass 1: general check knowledge, % (base and pass 1 in one job)
    baseline 87.4 = general/inkling2-general-r3/base/metrics.json summary.knowledge.mean x 100 = 87.3333, rounded up
    value 87.6 = general/inkling2-general-r3/tuned/metrics.json summary.knowledge.mean x 100 = 87.6667, rounded down
[62] ablation, pass 1: general check instruction following, % (base and pass 1 in one job)
    baseline 90.6 = general/inkling2-general-r3/base/metrics.json summary.instruction_following.mean x 100 = 90.5556,
      rounded up
    value 91.1 = general/inkling2-general-r3/tuned/metrics.json summary.instruction_following.mean x 100 = 91.1111,
      rounded down
[63] ablation, pass 1: general check tool use, % (base and pass 1 in one job)
    baseline 94.5 = general/inkling2-general-r3/base/metrics.json summary.tool_use.mean x 100 = 94.4444, rounded up
    value 95.5 = general/inkling2-general-r3/tuned/metrics.json summary.tool_use.mean x 100 = 95.5556, rounded down
[64] ablation, pass 1: general check output tokens per reply
    baseline 410.5 = general/inkling2-general-r3/base/metrics.json summary.mean_output_tokens.mean = 410.4189, rounded
      (away from the other side) up
    value 390.7 = general/inkling2-general-r3/tuned/metrics.json summary.mean_output_tokens.mean = 390.7497, rounded
      (away from the other side) down
[65] ablation, round 2 (SFT on two pooled self-distillation rounds, rank 64, the previous entry): grounded score, baseline the base at low effort (bootstrap +4.5, 95% interval +2.4 to +6.7)
    baseline 85.3 = inkling-base/low.summary.json subsets.all.summary.grounded_score.mean = 85.2644, rounded up
    value 89.8 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.grounded_score.mean = 89.8453, rounded down
[66] ablation, round 2: grounded score, baseline the base at its template's default effort (level 0.9) (bootstrap +1.9, 95% interval -0.2 to +3.9: no measured difference)
    baseline 88.0 = inkling-base/default.summary.json subsets.all.summary.grounded_score.mean = 87.9453, rounded up
    value 89.8 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.grounded_score.mean = 89.8453, rounded down
[67] ablation, round 2: content score
    baseline 88.2 = inkling-base/low.summary.json subsets.all.summary.content_score.mean = 88.1611, rounded up
    value 92.4 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.content_score.mean = 92.4695, rounded down
[68] ablation, round 2: near-miss items correct and well formed, %
    baseline 69.8 = inkling-base/low.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 69.7778, rounded up
    value 77.3 = inkling2-tuned-r2/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 77.3333, rounded
      down
[69] ablation, round 2: unanswerable items correct and well formed, %
    baseline 80.1 = inkling-base/low.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 80.0926, rounded up
    value 88.8 = inkling2-tuned-r2/tuned.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 88.8889,
      rounded down
[70] ablation, round 2: output tokens per reply (lower is better)
    baseline 194.2 = inkling-base/low.summary.json subsets.all.summary.mean_output_tokens.mean = 194.2737, rounded down
    value 181.8 = inkling2-tuned-r2/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 181.7223, rounded
      up
[71] ablation, round 2: latency per reply in seconds (lower is better; slower with the adapter)
    baseline 0.96 = inkling-base/low/metrics.json run.latency.mean_seconds = 0.9623, rounded down
    value 1.29 = inkling2-tuned-r2/metrics.json run.latency.mean_seconds = 1.2893, rounded up
[72] ablation, round 2: general check math, % (base and round 2 in one job)
    baseline 96.5 = general/inkling2-general-r2/base/metrics.json summary.math.mean x 100 = 96.4444, rounded up
    value 96.2 = general/inkling2-general-r2/tuned/metrics.json summary.math.mean x 100 = 96.2222, rounded down
[73] ablation, round 2: general check knowledge, % (base and round 2 in one job)
    baseline 87.9 = general/inkling2-general-r2/base/metrics.json summary.knowledge.mean x 100 = 87.8333, rounded up
    value 88.0 = general/inkling2-general-r2/tuned/metrics.json summary.knowledge.mean x 100 = 88.0000, rounded down
[74] ablation, round 2: general check instruction following, % (base and round 2 in one job)
    baseline 90.0 = general/inkling2-general-r2/base/metrics.json summary.instruction_following.mean x 100 = 90.0000,
      rounded up
    value 91.9 = general/inkling2-general-r2/tuned/metrics.json summary.instruction_following.mean x 100 = 91.9444,
      rounded down
[75] ablation, round 2: general check tool use, % (base and round 2 in one job)
    baseline 94.5 = general/inkling2-general-r2/base/metrics.json summary.tool_use.mean x 100 = 94.4444, rounded up
    value 96.1 = general/inkling2-general-r2/tuned/metrics.json summary.tool_use.mean x 100 = 96.1111, rounded down
[76] ablation, round 2: general check output tokens per reply
    baseline 407.6 = general/inkling2-general-r2/base/metrics.json summary.mean_output_tokens.mean = 407.5811, rounded
      (away from the other side) up
    value 388.3 = general/inkling2-general-r2/tuned/metrics.json summary.mean_output_tokens.mean = 388.3358, rounded
      (away from the other side) down
[77] ablation, round 1 (one round of self-distillation from the base, rows picked under the scorer before 5713b61): grounded score (bootstrap +1.8, 95% interval -0.3 to +3.9)
    baseline 85.3 = inkling-base/low.summary.json subsets.all.summary.grounded_score.mean = 85.2644, rounded up
    value 87.0 = inkling2-tuned/tuned.summary.json subsets.all.summary.grounded_score.mean = 87.0821, rounded down
[78] ablation, round 1: content score
    baseline 88.2 = inkling-base/low.summary.json subsets.all.summary.content_score.mean = 88.1611, rounded up
    value 90.4 = inkling2-tuned/tuned.summary.json subsets.all.summary.content_score.mean = 90.4268, rounded down
[79] ablation, round 1: near-miss items correct and well formed, %
    baseline 69.8 = inkling-base/low.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 69.7778, rounded up
    value 72.4 = inkling2-tuned/tuned.summary.json subsets.all.kinds.near_miss.strict.mean x 100 = 72.4444, rounded down
[80] ablation, round 1: unanswerable items correct and well formed, %
    baseline 80.1 = inkling-base/low.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 80.0926, rounded up
    value 83.7 = inkling2-tuned/tuned.summary.json subsets.all.kinds.unanswerable.strict.mean x 100 = 83.7963, rounded
      down
[81] ablation, round 1: bridge items correct and well formed, %
    baseline 75.3 = inkling-base/low.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 75.2381, rounded up
    value 82.8 = inkling2-tuned/tuned.summary.json subsets.all.kinds.bridge.strict.mean x 100 = 82.8571, rounded down
[82] ablation, round 1: output tokens per reply (lower is better)
    baseline 194.2 = inkling-base/low.summary.json subsets.all.summary.mean_output_tokens.mean = 194.2737, rounded down
    value 186.4 = inkling2-tuned/tuned.summary.json subsets.all.summary.mean_output_tokens.mean = 186.3746, rounded up
[83] ablation, round 1: latency per reply in seconds (lower is better; slower with the adapter)
    baseline 0.96 = inkling-base/low/metrics.json run.latency.mean_seconds = 0.9623, rounded down
    value 1.30 = inkling2-tuned/metrics.json run.latency.mean_seconds = 1.2942, rounded up
[84] ablation, round 1: general check math, %
    baseline 96.7 = general/inkling2-general/base/metrics.json summary.math.mean x 100 = 96.6667, rounded up
    value 96.2 = general/inkling2-general/tuned/metrics.json summary.math.mean x 100 = 96.2222, rounded down
[85] ablation, round 1: general check knowledge, %
    baseline 88.0 = general/inkling2-general/base/metrics.json summary.knowledge.mean x 100 = 88.0000, rounded up
    value 87.0 = general/inkling2-general/tuned/metrics.json summary.knowledge.mean x 100 = 87.0000, rounded down
[86] ablation, round 1: general check instruction following, %
    baseline 91.7 = general/inkling2-general/base/metrics.json summary.instruction_following.mean x 100 = 91.6667,
      rounded up
    value 92.7 = general/inkling2-general/tuned/metrics.json summary.instruction_following.mean x 100 = 92.7778, rounded
      down
[87] ablation, round 1: general check tool use, %
    baseline 95.6 = general/inkling2-general/base/metrics.json summary.tool_use.mean x 100 = 95.5556, rounded up
    value 95.0 = general/inkling2-general/tuned/metrics.json summary.tool_use.mean x 100 = 95.0000, rounded down
[88] ablation, round 1: general check output tokens per reply
    baseline 408.2 = general/inkling2-general/base/metrics.json summary.mean_output_tokens.mean = 408.1459, rounded
      (away from the other side) up
    value 390.4 = general/inkling2-general/tuned/metrics.json summary.mean_output_tokens.mean = 390.4239, rounded (away
      from the other side) down
[89] fresh items (199, documents of Dec 3-4): grounded score at low effort, baseline the base without an adapter, whose replies come from an earlier job (bootstrap +8.2, 95% interval +4.6 to +12.1)
    baseline 86.5 = fresh/base.summary.json subsets.all.summary.grounded_score.mean = 86.4184, rounded up
    value 94.6 = fresh/job-r2r3/r3.summary.json subsets.all.summary.grounded_score.mean = 94.6886, rounded down
[90] fresh items: grounded score, baseline round 2 in the same job on the same seeds (bootstrap +1.7, 95% interval -0.4 to +3.9: no measured difference)
    baseline 93.0 = fresh/job-r2r3/r2.summary.json subsets.all.summary.grounded_score.mean = 92.9419, rounded up
    value 94.6 = fresh/job-r2r3/r3.summary.json subsets.all.summary.grounded_score.mean = 94.6886, rounded down
[91] fresh items: output tokens per reply, baseline round 2 in the same job (lower is better; bootstrap +6.7, 95% interval -0.1 to +14.4)
    baseline 183.5 = fresh/job-r2r3/r2.summary.json subsets.all.summary.mean_output_tokens.mean = 183.5896, rounded down
    value 190.2 = fresh/job-r2r3/r3.summary.json subsets.all.summary.mean_output_tokens.mean = 190.1977, rounded up
[92] fresh items, ablation: round 2 in the entry's job, baseline the base (bootstrap +6.5, 95% interval +3.1 to +10.2)
    baseline 86.5 = fresh/base.summary.json subsets.all.summary.grounded_score.mean = 86.4184, rounded up
    value 92.9 = fresh/job-r2r3/r2.summary.json subsets.all.summary.grounded_score.mean = 92.9419, rounded down
[93] fresh items, ablation: round 2 in its own earlier job with the base (bootstrap +3.2, 95% interval +0.1 to +6.5)
    baseline 86.5 = fresh/base.summary.json subsets.all.summary.grounded_score.mean = 86.4184, rounded up
    value 89.7 = fresh/r2.summary.json subsets.all.summary.grounded_score.mean = 89.7075, rounded down
[94] attribution judge, DeepSeek-V4-Pro on Nebius: % of judged sentences unsupported by their cited passages, seed 0, baseline the base at low effort (lower is better)
    baseline 2.1 = judge-nebius/base-low_report.json
      runs.low/Inkling-2-Mini.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 2.1882, rounded down
    value 1.6 = judge-nebius/entry-r3_report.json runs.tuned/adapter.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported
      x 100 = 1.5766, rounded up
[95] attribution judge, ablation, round 2: the same, baseline the base at low effort (lower is better)
    baseline 2.1 = judge-nebius/base-low_report.json
      runs.low/Inkling-2-Mini.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported x 100 = 2.1882, rounded down
    value 2.0 = judge-nebius/entry-r2_report.json runs.tuned/adapter.judges.deepseek-ai/DeepSeek-V4-Pro-0813.unsupported
      x 100 = 1.9824, rounded up

Numbers in notes and elsewhere with a staged source
- bootstrap, the entry against the base at low effort, grounded score: +10.1, +8.0, +12.5 =
  bootstrap/bootstrap_inkling-base-low_vs_r3p2.json metrics.grounded_score.difference and difference_ci = 10.1821,
  8.0330, 12.5039, each rounded down
- the same file, content score: +8.4, +6.3, +10.6 = metrics.content_score.difference and difference_ci = 8.4650,
  6.3940, 10.6655, each rounded down
- the same file, output tokens: -8.3, -13.2, -3.4 = metrics.mean_output_tokens.difference and difference_ci =
  -8.3138, -13.2774, -3.4617, each rounded up
- bootstrap, the entry against the base at default effort, grounded score: +7.5, +5.5, +9.4 =
  bootstrap/bootstrap_inkling-base-default_vs_r3p2.json metrics.grounded_score.difference and difference_ci = 7.5013,
  5.5647, 9.4628, each rounded down
- the same file, output tokens: -102.2, -116.3, -89.2 = metrics.mean_output_tokens.difference and difference_ci =
  -102.2289, -116.3010, -89.2600, each rounded up; the description's 102.2 fewer tokens per reply is this difference
- bootstrap, the entry against round 2, grounded score: +5.6, +3.5, +7.7 = bootstrap/bootstrap_inkling-r2_vs_r3p2.json
  metrics.grounded_score.difference and difference_ci = 5.6013, 3.5734, 7.7686, each rounded down
- the same file, output tokens: +4.3, +0.4, +8.2 = metrics.mean_output_tokens.difference and difference_ci = 4.2375,
  0.3309, 8.1689, each rounded up
- bootstrap, pass 1 against round 2, grounded score: +1.6, -0.4, +3.7 = bootstrap/bootstrap_inkling-r2_vs_r3.json
  metrics.grounded_score.difference and difference_ci = 1.6257, -0.3806, 3.7216, each rounded down; output tokens:
  +3.8, +0.6, +6.7 = 3.7057, 0.5154, 6.6638, each rounded up
- bootstrap, pass 1 against the base at low effort, grounded score: +6.2, +4.1, +8.3 =
  bootstrap/bootstrap_inkling-base-low_vs_r3.json = 6.2066, 4.1963, 8.3180, each rounded down
- bootstrap, pass 1 against the base at default effort, grounded score: +3.5, +1.7, +5.4 =
  bootstrap/bootstrap_inkling-base-default_vs_r3.json = 3.5257, 1.7443, 5.4061, each rounded down
- bootstrap, round 2 against the base at low effort, grounded score: +4.5, +2.4, +6.7 =
  bootstrap/bootstrap_inkling-base-low_vs_r2.json = 4.5809, 2.4454, 6.7584, each rounded down
- bootstrap, round 2 against the base at default effort, grounded score: +1.9, -0.2, +3.9 =
  bootstrap/bootstrap_inkling-base-default_vs_r2.json = 1.9000, -0.1466, 3.9491, each rounded down
- bootstrap, round 1 against the base at low effort, grounded score: +1.8, -0.3, +3.9 =
  bootstrap/bootstrap_inkling-base-low_vs_r1.json = 1.8177, -0.2263, 3.9593, each rounded down
- bootstrap, round 1 against the base at default effort, grounded score: -0.9, -2.8, +1.0 =
  bootstrap/bootstrap_inkling-base-default_vs_r1.json = -0.8631, -2.7368, 1.0557, each rounded down
- bootstrap, the base at default effort against the base at low effort (two baselines), grounded score: +2.7, +0.6,
  +5.0 = bootstrap/bootstrap_inkling-base-low_vs_base-default.json metrics.grounded_score.difference and difference_ci
  = 2.6809, 0.5264, 4.9170, each rounded up
- bootstrap, the same pair, output tokens: +93.9, +81.8, +106.9 =
  bootstrap/bootstrap_inkling-base-low_vs_base-default.json metrics.mean_output_tokens.difference and difference_ci =
  93.9151, 81.8507, 106.9658, each rounded down
- seed std 1.9 (base, down; 1.9302) and 0.5 (entry, up; 0.4971); unrounded means 85.2644 and 95.4466 =
  inkling-base/low.summary.json and inkling2-tuned-r3p2/tuned.summary.json, subsets.all.summary.grounded_score
- pass 1 at 91.4 (down; 91.4710) = inkling2-tuned-r3/tuned.summary.json subsets.all.summary.grounded_score.mean
- replies at the 4,096-token cap: 0 of 1,743 (base, low), 1 (base, default), 0 (round 2), 0 (pass 1), 0 (the entry)
  = run.truncated_replies of inkling-base/{low,default}/metrics.json, inkling2-tuned-r2/metrics.json,
  inkling2-tuned-r3/metrics.json and inkling2-tuned-r3p2/metrics.json
- the base's and every tuned run's 1,743 prompts match in token count = prompt_tokens of
  inkling-base/low/replies_seed<N>.jsonl against inkling2-tuned-r2/, inkling2-tuned-r3/ and inkling2-tuned-r3p2/
  replies_seed<N>.jsonl, per item and seed
- eval steps: base 310 s at low effort and 271 s at default effort, the entry 387 s = inkling-base/meta.json and
  inkling2-tuned-r3p2/meta.json, steps[].seconds
- latency probe: 0.9623 s (base) and 1.5110 s (the entry), at 136.75 and 150.65 output tokens per request; output
  tokens per second 99 (the entry, down; 99.7049) against 143 (base, up; 142.1112) = inkling-base/low/metrics.json and
  inkling2-tuned-r3p2/metrics.json, run.latency (mean_seconds, mean_output_tokens, output_tokens_per_second); in the
  fresh job 1.3638 s (the entry) and 1.5372 s (round 2) = fresh/job-r2r3/{r3,r2}/metrics.json run.latency.mean_seconds;
  round 2 in its own job 1.2893 s = inkling2-tuned-r2/metrics.json; about 0.2 s between jobs = 1.5372 - 1.2893 and
  1.5110 - 1.3638
- 434 answerable and 147 abstention items = inkling2-tuned-r3p2/metrics.json, items at seed 0, answerable
- abstentions on the 147 abstention items over seeds 0-2 (441 replies), by scoring.split_reply and sentences at
  5713b61 over each run's replies_seed<N>.jsonl: base at low effort abstentions 342, extra uncited 11; base at default
  effort 370 and 15; round 2 380 and 14; pass 1 393 and 13; the entry 417 and 6
- the keyword check: of the replies to the 147 abstention items that do not open with the abstention sentence, one
  whose first sentence (scoring.sentences at 5713b61, citations removed, lowercased) holds 'do not', 'does not',
  'don't', 'doesn't', 'did not', 'not state', 'not provide', 'not specify', 'not mention', 'not say', 'not give', 'not
  include', 'no information', 'cannot', 'can't', 'not available' or 'unclear' declines in its own words, and any other
  answers: base at low effort 90 in its own words and 9 answering (near-miss 52 and 9 of 225), at default effort 61
  and 10 (near-miss 35 and 7), round 2 54 and 7 (near-miss 37 and 6), pass 1 43 and 5 (near-miss 23 and 5), the entry
  17 and 7 (near-miss 8 and 5); declining in any wording, abstentions plus own words: 432, 431, 434, 436 and 434 of
  441 = the same replies files
- the same item and seed: of round 2's 61 replies to abstention items that do not open with the sentence, the entry
  opens 44 with it, and 7 of round 2's 380 abstentions are not abstentions in the entry's reply =
  inkling2-tuned-r2/replies_seed<N>.jsonl against inkling2-tuned-r3p2/replies_seed<N>.jsonl
- answerable replies (434 items x 3 seeds = 1,302): correct 1,286 (base, low), 1,284 (base, default), 1,283 (round
  1), 1,286 (round 2), 1,284 (pass 1), 1,285 (the entry); correct and well formed 1,246, 1,242, 1,252, 1,259, 1,260,
  1,272; abstention replies correct and well formed 330, 355, 344, 366, 380, 411 of 441; answerable replies opening
  with the abstention sentence 2 (base, low), 4 (base, default), 2 (round 2), 4 (pass 1), 4 (the entry) =
  <run>/metrics.json items.<seed>[] (answerable, correct, format_ok) and the replies files
- zero adapter: 34 of 60 replies identical at temperature 1.0 and 34 at temperature 0 =
  inkling-zero-check/compare_replies.txt and inkling-zero-greedy/compare_replies.txt (compare_replies.py over both
  runs' replies_seed0.jsonl; it exits 1 when a reply differs); its rank 64 = the SFT recipe's lora_r
- general-check deltas with paired SE, the entry (a drop rounds down with its SE down, no change rounds its SE down, a
  gain rounds down with its SE up): math 0.0 (0.7; 0.0000, 0.7051), knowledge +1.3 (0.8; 1.3333, 0.7780), instruction
  following +1.9 (1.4; 1.9444, 1.3258), tool use -0.6 (1.2; -0.5556, 1.2507), no clear drop =
  general/inkling2-general-r3p2/compare.txt and general/inkling2-general-r3/base/metrics.json with
  general/inkling2-general-r3p2/tuned/metrics.json
- pass 1: math +0.2 (0.5; 0.2222, 0.4982), knowledge +0.3 (0.8; 0.3333, 0.7469), instruction following +0.5 (1.6;
  0.5556, 1.5771), tool use +1.1 (1.4; 1.1111, 1.3647), no clear drop = general/inkling2-general-r3/
- round 2: math -0.3 (0.6; -0.2222, 0.6687), knowledge +0.1 (0.8; 0.1667, 0.7656), instruction following +1.9 (1.4;
  1.9444, 1.3258), tool use +1.6 (1.3; 1.6667, 1.2338), no clear drop = general/inkling2-general-r2/
- round 1: math -0.5 (0.6; -0.4444, 0.6296), knowledge -1.0 (0.9; -1.0000, 0.9717), instruction following +1.1 (1.6;
  1.1111, 1.5746), tool use -0.6 (0.9; -0.5556, 0.9677), no clear drop = general/inkling2-general/
- general check: 530 items = general/<job>/{base,tuned}/metrics.json run.item_count; GSM8K 150, MMLU 200, IFEval 120,
  BFCL simple 60 = general/<job>/compare.txt, items column
- round 1's samples: 12,064 (4 per item over 3,016 items, temperature 1.0, top_p 1.0, max_tokens 1500, seed 0, low
  effort), 12,060 kept (4 cut at 1,500 tokens); pool 3,021 items; 2,723 rows (single 1,364, unanswerable 355,
  near-miss 310, conflict 261, multi 264, bridge 169), no qualifying reply for 293 items =
  rows/rollouts_round1.jsonl.report.json, rows/sft_train_inkling2_rft.jsonl.report.json
- round 1's mix: 3,890 rows, 1,167 replay (30.0%), 137 tool rows, sha256 9af95e534688301a... =
  rows/sft_train_inkling2_mix.jsonl.report.json
- round 2's samples: 935 trap items (near-miss 354, unanswerable 373, bridge 208) x 8 = 7,480, 7,468 kept (12 cut at
  1,500 tokens); 2,081 other items x 4 = 8,324, all kept; together 15,804 samples and 15,792 kept; seed 1, the round-1
  adapter = rows/rollouts_round2_traps.jsonl.report.json, rows/rollouts_round2_rest.jsonl.report.json
- round 2's rows: 2,834 (single 1,378, unanswerable 370, near-miss 336, conflict 266, multi 288, bridge 196), up to 12
  qualifying replies per item, none for 182 items = rows/sft_train_inkling2_r2.jsonl.report.json
- round 2's mix: 4,049 rows, 1,215 replay (30.0%), 141 tool rows, sha256 1dd9c37fc215013f... =
  rows/sft_train_inkling2_r2_mix.jsonl.report.json
- replay: 1,450 prompts, 1,349 kept, 155 tool calls, all with reasoning (55 tool replies rendering differently, 40 not
  one call, 6 cut at 4,096 tokens) = rows/replay_sft.jsonl.report.json
- training, SFT: round 2 124 steps, 94.4 minutes of training (up; 94.3116), job 5,766 s; round 1 120 steps, 90.8
  minutes (up; 90.7238), job 5,553 s; round 2's 3,968 training rows are 124 x 32, the other 81 of 4,049 held out for
  the eval loss = train/<run>/trainer_state.json (global_step, train_runtime) and meta.json
- recipe values, SFT: rank 64, alpha 128, learning rate 1e-4, 32 conversations per step (batch 1 x 32 accumulation),
  one epoch, seed 42, test_size 0.02, max_length 8192 = competition/grounded/sft-inkling2-mini-grounded-lora.yaml
- the RL pool: 899 items, 683 of them answerable, over 425 documents, none in the SFT pool or among the items similar
  to held-out ones = the dataset's train/items_rl_v2_clean.jsonl (items_rl_v2.jsonl's 900 less train-r2-0101-q4)
- pass 1's samples: 899 items x 8 = 7,192, 7,190 kept (2 cut at 1,500 tokens), seed 2, temperature 1.0, top_p 1.0,
  max_tokens 1500, low effort, round 2's adapter = rows/rollouts_grpo_pass1.jsonl.report.json
- pass 1's rows: 899 groups, 174 kept (near-miss 51, unanswerable 46, bridge 34, multi 20, single 13, conflict 10),
  614 all alike, 111 below the spread; 696 rows, 4 per group; keep 4, min_spread 0.3, no White Circle score =
  rows/grpo_inkling2_r3.jsonl.report.json
- pass 2's samples: 7,191 of 7,192 kept (1 cut) at seed 3 and 7,190 of 7,192 (2 cut) at seed 4, pass 1's folded
  adapter = rows/rollouts_grpo_pass2_seed3.jsonl.report.json and rows/rollouts_grpo_pass2_seed4.jsonl.report.json
- pass 2's rows: 171 groups kept (near-miss 50, unanswerable 38, bridge 34, multi 23, single 19, conflict 7), 605 all
  alike, 123 below the spread, 684 rows = rows/grpo_inkling2_r3p2_pooled.jsonl.report.json; the first draw alone
  keeps 117 = rows/grpo_inkling2_r3p2.jsonl.report.json fates.kept
- the rewards: grpo_rewards.correctness's credits (0.7 plus 0.2 x precision and 0.1 x recall, 0.4 plus the same, 0.3,
  0.2, 0.1; 0.6 and 1.0 on an abstention item) = competition/grounded/grpo_rewards.py's CORRECT_CREDIT, FORMAT_CREDIT,
  PRECISION_WEIGHT, RECALL_WEIGHT, CITATION_FAILURE_CREDIT, PARAPHRASE_CREDIT, WRONGFUL_ABSTENTION_CREDIT and
  ABSTENTION_CREDIT
- training, GRPO: pass 1 42 steps (21 per epoch over 2 epochs), 40.1 minutes of training (up; 2402.2729 s =
  40.0379 min), job 2,517 s; pass 2 42 steps, 39.1 minutes (up; 2341.2739 s = 39.0212 min), job 2,470 s =
  train/grpo-inkling2-r3{,p2}/trainer_state.json (global_step, num_train_epochs, train_runtime) and meta.json; 672
  completions of 168 groups and 660 of 165, 6 groups (24 completions) held out in each = the same folders' run.log
  ("Num examples", "Generating train split")
- the folds: rank 96 at alpha 96 after pass 1, rank 128 at alpha 128 after pass 2, 120 modules each =
  train/<run>/fold_adapter_config.json (r, lora_alpha) and fold.log
- recipe values, GRPO: rank 32, alpha 64, loss dapo, z_norm advantages, kl_beta 0, learning rate 2e-5, cosine, warmup
  0.05, 32 completions per step (batch 1 x 32 accumulation), seed 42, test_size 0.03, gradient checkpointing =
  competition/grounded/offline-grpo-inkling2-mini-grounded.yaml and -pass2.yaml, which hold the same values; 2 epochs
  = --num_train_epochs=2 on both passes' command lines (train/<run>/trainer_state.json num_train_epochs)
- the eval's engine and sampling: vLLM 0.35.0rc1.dev111+g3d7020db2, temperature 1.0, top_p 1.0, top_k 0, max_tokens
  4096 = <run>/metrics.json run.vllm and run.sampling; max_model_len 16,384 is eval.py's --max-model-len default
- attribution judge: 1.6% of 444 sentences (the entry, 433 answers judged, 0 unparsed), 2.1% of 457 (the base at low
  effort) and 2.0% of 454 (round 2) = judge-nebius/{entry-r3,base-low,entry-r2}_report.json runs.<run>.judges.
  deepseek-ai/DeepSeek-V4-Pro-0813 (unsupported, sentences, judged); the entry's pass $0.83 (up; 0.8293) =
  entry-r3_report.json usd and the last line of entry-r3.log, at the run's --price-in 1.32 and --price-out 3.96
- fresh items, the entry against the base: 8.2, 95% interval 4.6 to 12.1 = fresh/bootstrap_base-low_vs_r3p2.json
  metrics.grounded_score.difference 8.2702, difference_ci [4.6864, 12.1419], each rounded down
- fresh items, the entry against round 2 in its job: 1.7, -0.4 to 3.9 = fresh/bootstrap_r2-job2_vs_r3p2.json
  metrics.grounded_score.difference 1.7466, difference_ci [-0.3032, 3.9417], each rounded down
- fresh items, round 2 in its first job: 89.7 (down; 89.7075) = fresh/r2.summary.json; in the entry's job 92.9
  (down; 92.9419) beside its bootstrap and 93.0 (up) as the entry's baseline and where the limitations give the
  move between jobs = fresh/job-r2r3/r2.summary.json; round 2 against the base, +3.2 (+0.1 to +6.5) in the first job =
  fresh/bootstrap_base-low_vs_r2.json 3.2891 [0.1644, 6.5317] and +6.5 (+3.1 to +10.2) in the entry's =
  fresh/bootstrap_base-low_vs_r2-job2.json 6.5236 [3.1503, 10.2619], each rounded down
- fresh items, how the set was made: 39 pages = fresh/set/split_report_eval.json documents (40 kept by the crawl,
  fresh/set/crawl_log_eval.json documents, less one that retells an original eval page,
  fresh/set/crawl_filter_report.json); 87% and 82% kept = fresh/set/items_eval.report.json kept_after_checks /
  generated = 180 / 207 = 0.8696 and fresh/set/items_hard_eval.report.json 180 / 219 = 0.8219; the 6,000-token cap =
  make_items.py --max-tokens default, which 3 default-effort calls reached with no reply (fresh/set/usage.jsonl,
  purpose generate:eval, completion_tokens 6000); 200 items run in the first job and 199 scored, 86 bundles =
  fresh/set/fresh_items.report.json selected, final; no overlap = fresh/overlap_check.json, every count 0
  (shared_doc_ids, shared_urls, near_duplicates, same_story_pairs, repeated_questions, similar_questions)
- the job of Dec 9, grounded score: the entry 95.0 (95.0644, down), the base at low effort 86.0 (85.9484, up) and at
  default effort 87.4 (87.3382, up); seed std 1.1 (1.0537, up), 2.0 (2.0836, down) and 1.8 (1.8321, down) =
  inkling-samejob-dec9/{tuned,low,default}.summary.json subsets.all.summary.grounded_score; content score 96.5
  (96.5493, down), 89.8 (89.7136, up) and 91.6 (91.5624, up) = content_score.mean; abstention items opened with the
  sentence 94.5 (94.5578, down), 80.3 (80.2721, up) and 84.4 (84.3537, up) = abstain_exact.mean x 100; near-miss
  items correct and well formed 90.2 (90.2222, down), 70.7 (70.6667, up) and 76.5 (76.4444, up) =
  subsets.all.kinds.near_miss.strict.mean x 100; output tokens 186.3 (186.2014, up), 197.1 (197.1383, down) and
  290.2 (290.2697, down) = mean_output_tokens.mean
- the job of Dec 9, latency per reply: 1.41 s (1.4092, up) for the entry, 0.95 s (0.9568, down) and 1.16 s (1.1675,
  down) for the base at low and default effort = inkling-samejob-dec9/{tuned,low,default}/metrics.json
  run.latency.mean_seconds; probe replies of 139.05 output tokens (the entry) and 136.75 (the base at low effort) =
  run.latency.mean_output_tokens; decoding 98 tokens per second (98.6731, down) against 143 (142.9286, up) =
  run.latency.output_tokens_per_second; replies at the 4,096-token cap, 0 in each run = run.truncated_replies
- bootstrap, the entry against the base at low effort in the job of Dec 9, grounded score: +9.1, +6.9, +11.4 =
  inkling-samejob-dec9/bootstrap_low_vs_tuned.json metrics.grounded_score.difference and difference_ci = 9.1160,
  6.9476, 11.4083, each rounded down; output tokens: -10.9, -15.1, -6.9 = metrics.mean_output_tokens.difference and
  difference_ci = -10.9369, -15.1538, -6.9642, each rounded up
- bootstrap, the entry against the base at default effort in the job of Dec 9, grounded score: +7.7, +5.7, +9.8 =
  inkling-samejob-dec9/bootstrap_default_vs_tuned.json metrics.grounded_score.difference and difference_ci = 7.7262,
  5.7710, 9.8380, each rounded down; output tokens: -104.0, -119.0, -90.2 = metrics.mean_output_tokens.difference and
  difference_ci = -104.0683, -119.0608, -90.2191, each rounded up
- attribution judge, Muse Spark 1.3 on Meta's API: the base at low effort 2.2% of 443 judged sentences unsupported
  (2.2573, down), 422 of 434 answers judged, 12 unparsed, $2.93 (2.9290); the entry 2.3% of 436 (2.2936, up), 426 of
  433 judged, 7 unparsed, $2.86 (2.8646) = judge-meta/{base,entry}_report.json runs.<run>.judges.muse-spark-1.3
  (unsupported, sentences, judged, replies, unparsed, usd), at the run's --price-in 1.25 and --price-out 4.25; an
  unparsed answer is one whose two judge calls both ran to the 4,000-token cap with no verdict (its verdict record:
  unparsed no_content, calls 2, completion_tokens 8000), for either judge

Not staged: run minutes and dollars (Modal app start and stop times, Modal's billing report and our spend log: rounds 1
  and 2 15 GPU runs, about 305 minutes, $25.45; round 3 13 GPU runs, three of them smoke tests, $17.61 (17.6040 up) by
  Modal's billing report for Dec 4; the three rounds together 28 GPU runs and $43.06), the weights' upload date and
  release (the model's Hub commit history and card), the nightly image's digests and size (Docker Hub), the replay prompts' provenance and strata (300 chat, 300
  constrained writing, 200 math word problems, 250 reasoning, 150 GSM8K train and 250 tool prompts: the prompts file
  and Hub records), the round-2 rows' provenance (1,651 replies of the round-1 model and 1,183 of the base: each chosen
  reply matched against both rounds' rollouts), the shares of qualifying samples under the scorer at 5713b61 (base,
  round 1: near-miss 68.6%, unanswerable 83.5%, bridge 58.2%, conflict 84.9%, multi 48.5%, single 93.9%; round-1
  model, round 2: 73.2%, 85.3%, 62.0%, 85.1%, 49.0%, 94.7%: build_rft.py's qualifies over the rollouts, 50 MB and
  more), the 24 of round 1's 2,723 rows that fail the scorer at 5713b61 (18 near-miss, 6 unanswerable: the chosen
  replies), the zero adapter's training job, inkling-zero, with sft.py's --max_steps=1 --learning_rate=0.0
  --save_steps=1 --eval_strategy=no (the runs dataset), the GRPO rollouts and every group's rewards
  (<rows>.groups.jsonl, 1.4 to 2.7 MB each, and the samplers' rollouts.jsonl, 20 MB each, in the runs dataset), the
  GRPO rows themselves (the dataset's configs inkling_grpo and inkling_grpo_pass2: grpo_inkling2_r3.jsonl, sha256
  7df87dc13e89a19aee908f3043f951989f5feb48b7b05088bc27ec749a0c3664, and grpo_inkling2_r3p2_pooled.jsonl, sha256
  ac0469a48b5524c4f505ea30d1ce29f5ba325758e1576fd55734811476ea92cd, which match each job's uploaded
  inputs/grpo.jsonl), the launch lines of the GRPO jobs (the notes give them) and the fresh base's replies (the first
  fresh job's).

Retrain check (Dec 7: the fine-tuning command, run again from a clean checkout)
- retrain/train_meta.json: finetune.command as committed on Dec 7, from a clean checkout of this branch on one H200 on
  Modal in public.ecr.aws/whitecircle/halo:hopper-1.3.0, as run inkling2-retrain-check-r3. It took 10,759 s, the model
  download included. It wrote its checkpoints under checkpoints/; the command now writes everything under
  /tmp/grounded-train, a form the ft-hf and ft-mistral retrains of Dec 8 ran end to end.
- retrain/sft_trainer_state.json against retrain/shipped_sft_trainer_state.json, from the shipped run inkling2-sft-r2:
  the same rows in the same order, 124 steps, every step's token count equal and step 1's loss 0.2930 in both; the
  loss matches at every logged step.
- retrain/eval_meta.json and retrain/{shipped,retrained}.summary.json: the shipped adapter, run grpo-inkling2-r3p2,
  and the retrained one in one Modal job on one H200, on eval_items_v2.jsonl at seeds 0, 1 and 2 with the eval's
  default flags and --latency-probe 20: grounded score 95.7 for the shipped adapter and 95.3 for the retrained one,
  each rounded down from 95.7501 and 95.3332.
- retrain/bootstrap_shipped_vs_retrained.json: paired_bootstrap.py over both runs' replies, 581 items in 165 bundles,
  10,000 draws, seed 0: retrained minus shipped -0.5, 95% interval -1.8 to 0.8 (-0.4169, [-1.7677, 0.8374], each
  rounded down); the interval includes zero.
- Since Dec 8 the command deletes the first merged copy (/tmp/grounded-train/merged) once the first GRPO pass is
  done with it: the second merge starts from the folded adapter, not from that copy. A retrain then holds one
  merged model on disk at a time, not two, and nothing it writes changes.

Same-job check (Dec 9: the base at both efforts and the entry in one job)
- inkling-samejob-dec9/meta.json: one Modal job on one H200, 904.4 s, in vLLM's nightly image
  vllm/vllm-openai@sha256:4d062f862c8e905f99e5a0927d2833d042982e39e0ae2287b50e2500d0532cca. meta.json's image field
  names the runner's default, public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0, which is what the code inside the
  container read; the job ran the nightly image, as every run block's vllm, 0.35.0rc1.dev111+g3d7020db2, shows, and
  gpu-dec9-summary.json names it. Its three steps are finetune.eval_command without --adapter (the base at low
  effort), without --adapter and with --template-kwargs reasoning_effort=null (the base at default effort) and as it
  stands (the entry), each with --items pointing at a copy of eval_items_v2.jsonl (meta.json items_sha256:
  83c309803d66dd6a...) and --out, and each followed by eval_report.py on the standard and hard items, as
  hfjobs_eval.py lays out a job. The adapter is chinesepowered-halo/inkling-2-mini-cite-or-abstain at Hub revision
  6178eb067d14a3add8c02271c5f67b931b7d9138 (meta.json model_revisions).
- How it was launched: runner/gpu_dec9_eval.py, a Modal app of its own, run as GPU_DEC9_SRC=<git archive of this
  branch at 6d2ec492> GPU_DEC9_ITEMS=<the items files> GPU_DEC9_TOKEN_FILE=<a file holding a Hugging Face token that
  can read the private adapter> GPU_DEC9_IMAGE=<the nightly image above> modal run --detach gpu_dec9_eval.py --plan
  runner/plan.json. It builds the image from GPU_DEC9_IMAGE, mounts the archive's competition/grounded and
  jinja-templates at /workspace with the items, and runs the plan's steps in order; the token reaches the container
  only as the call's Modal secret. competition/grounded at 6d2ec492 is the same as at this commit. runner/summarize.py
  wrote gpu-dec9-summary.json from the job's files: each step's scores rounded as this README rounds them, and each
  bootstrap's differences (a score down, output tokens up). The launch log, Modal's console output, is not staged. The
  job's label is ft-inkling-samejob, and it wrote its output to a Modal volume, under
  runs/gpu-dec9/ft-inkling-samejob/.
- low.*, low/, default.*, default/ and tuned.*, tuned/: each run's summary, report, log, metrics.json and
  replies_seed<N>.jsonl. The job wrote the runs under low/Inkling-2-Mini/, default/Inkling-2-Mini/ and
  tuned/inkling-2-mini-cite-or-abstain/; that last level is dropped here, as in the other run folders. eval_report.py
  rerun on CPU over the staged replies reproduces the three summaries' subsets.
- bootstrap_low_vs_tuned.json, bootstrap_default_vs_tuned.json and their .txt: paired_bootstrap.py over the two runs'
  replies, 581 items in 165 bundles, 10,000 draws, seed 0, seeds 0-2 per side; rerun on CPU over the staged replies,
  each reproduces every metric. Their items_file, base_run and ours_run fields name the eval file's published address
  and the staged folders in place of the machine paths the run wrote.
- How far a score moves from job to job: the base at low effort 85.2644 in its own job and 85.9484 here, at default
  effort 87.9453 and 87.3382, and the entry 95.4466 in its own job, 95.7501 in the retrain check
  (retrain/shipped.summary.json) and 95.0644 here; the widest spread of one model is 0.6858, 0.7 rounded up. The
  sampled replies differ between jobs as well: on the near-miss item hard_eval-0014-q6 the base at low effort opens
  none of its three replies with the abstention sentence in its own job and all three here.

Counts the write-up derives (python3 competition/results/ft-inkling/writeup_counts.py prints each, rounded as above)
- always answering or always abstaining scores at most 50 = result.metric's formula, 100 x 1/2 x (1 + 0); a lead,
  taken from unrounded scores and rounded down, can sit 0.1 above the gap between two scores rounded the other ways:
  on the fresh items the entry's 94.6 and round 2's 93.0 are 1.6 apart and the lead is 1.7 =
  fresh/job-r2r3/{r3,r2}.summary.json and fresh/bootstrap_r2-job2_vs_r3p2.json metrics.grounded_score.difference
- grounded score seed std of the entry's baselines, rounded down: the base at default effort 2.4 (2.4957) =
  inkling-base/default.summary.json subsets.all.summary.grounded_score.std; round 2 1.1 (1.1118) =
  inkling2-tuned-r2/tuned.summary.json, the same field
- the near-miss item hard_eval-0014-q6: the base at low effort opens none of its three replies with the abstention
  sentence and the entry all three, and every one of the six cites D2.P1 and D2.P2 = inkling-base/low/metrics.json
  and inkling2-tuned-r3p2/metrics.json items.<seed> (abstained, cited); the base's first sentence at each seed, which
  the keyword check above reads as a decline, and the one the write-up quotes from seed 2 =
  inkling-base/low/replies_seed<N>.jsonl, answer; in the job of Dec 9 the base at low effort opens all three of its
  replies to the item with the sentence, and so does the entry = inkling-samejob-dec9/{low,tuned}/metrics.json
  items.<seed> (abstained)
- pass 2's first draw alone: 667 groups whose 8 rewards are equal, 117 kept =
  rows/grpo_inkling2_r3p2.jsonl.report.json fates (all_alike, kept)
- attribution judge: every judged answer of the three runs cites a passage (434, 433 and 433 answers) =
  judge-nebius/<run>_seed0_deepseek-ai_DeepSeek-V4-Pro-0813.jsonl verdicts joined by item id to seed 0 of the run's
  metrics.json (cited); the three runs took 1,304 calls and $2.67 (2.6677) = calls and usd summed over
  judge-nebius/{base-low,entry-r2,entry-r3}_report.json; as counts, 10 of the base's 457 judged sentences, 9 of round
  2's 454 and 7 of the entry's 444 unsupported = unsupported x sentences in each report
- the second judge: Muse Spark 1.3 rates 10 of the base's 443 judged sentences and 10 of the entry's 436 unsupported =
  unsupported x sentences in judge-meta/{base,entry}_report.json; each of its verdict files holds the same (item,
  seed, answer_sha256) keys as judge-nebius/{base-low,entry-r3}, 434 and 433, and every answer hashes to seed 0 of
  inkling-base/low/replies_seed0.jsonl and inkling2-tuned-r3p2/replies_seed0.jsonl; its two runs' estimated spend
  $5.79 (5.7936) = usd summed over judge-meta/{base,entry}_report.json
- fresh pass: Firecrawl ran 47 searches and 100 scrapes, kept 40 pages and used 349 credits =
  fresh/set/crawl_log_eval.json queries, scraped, documents and credits_total; GLM-5.3 on Nebius wrote the items in 98
  calls and 498,763 tokens = fresh/set/usage.jsonl, the rows with service nebius, prompt and completion tokens summed
- Modal job seconds on one H200: the fresh jobs 415 (the base and round 2) and 439 (round 2 and the entry) =
  fresh/job-base-r2/meta.json and fresh/job-r2r3/meta.json seconds; the retrain eval 687 = retrain/eval_meta.json
  seconds; the job of Dec 9 904 (904.4) = inkling-samejob-dec9/meta.json seconds
- the general check's pinned dataset revisions, openai/gsm8k 740312ad, cais/mmlu c30699e8, google/IFEval 966cd895
  and gorilla-llm/Berkeley-Function-Calling-Leaderboard 61fc0608 = competition/grounded/build_general_items.py
- the keyword check above, on the 441 replies to abstention items of each staged run: replies that open with the
  sentence, decline in their own words and answer, 342, 90 and 9 for the base at low effort, 370, 61 and 10 at
  default effort, 380, 54 and 7 for round 2, 393, 43 and 5 for pass 1 and 417, 17 and 7 for the entry, and in the
  job of Dec 9 354, 77 and 10 for the base at low effort, 372, 54 and 15 at default effort and 417, 18 and 6 for the
  entry, so 431, 426 and 435 of 441 decline in some wording = each run's replies_seed<N>.jsonl with answerable from
  its metrics.json items.<seed>, each answer split from turn_prefix + generated by scoring.split_reply at this commit
- answerable replies of the base at low effort and of the entry: 1,286 and 1,285 of 1,302 correct, 1,246 and 1,272
  correct and well formed = inkling-base/low/metrics.json and inkling2-tuned-r3p2/metrics.json items over seeds 0-2
  (answerable, correct, format_ok); in the job of Dec 9 1,291 and 1,283 correct, 1,252 and 1,265 correct and well
  formed, and 1,286 correct and 1,238 correct and well formed for the base at default effort =
  inkling-samejob-dec9/{low,tuned,default}/metrics.json, the same fields
- how far a model's grounded score moves from job to job, rounded up: 0.7 for the base at low effort (0.6839), 0.7
  at default effort (0.6071) and 0.7 for the entry over three jobs (0.6858) = the largest minus the smallest of
  inkling-base/{low,default}.summary.json, inkling2-tuned-r3p2/tuned.summary.json, retrain/shipped.summary.json and
  inkling-samejob-dec9/{low,default,tuned}.summary.json subsets.all.summary.grounded_score.mean
- training and held-out pages: 3,968 training items on 431 pages against 687 held-out items on 95 pages, no shared
  document id or URL, no near-duplicate and no same-story pair, the highest TF-IDF cosine between a training and a
  held-out page 0.437, no repeated question, and 8 similar question pairs from 7 training items =
  heldout/overlap_final.json (train_items, train_documents, heldout_items, heldout_documents, shared_doc_ids,
  shared_urls, near_duplicates, same_story_pairs, max_tfidf_cosine, repeated_questions, similar_questions); the 0.5
  at which check_overlap.py counts two pages as one story = its --cosine default; the configs inkling_sft,
  inkling_grpo and inkling_grpo_pass2 = the dataset line of competition/grounded/sft-inkling2-mini-grounded-lora.yaml,
  offline-grpo-inkling2-mini-grounded.yaml and offline-grpo-inkling2-mini-grounded-pass2.yaml
- 102 fewer output tokens per reply than the base at default effort in separate jobs = the same bootstrap difference
  as the description's 102.2 (bootstrap/bootstrap_inkling-base-default_vs_r3p2.json, -102.2289), and the headline's
  104 fewer in the job of Dec 9 = inkling-samejob-dec9/bootstrap_default_vs_tuned.json, -104.0683, each in whole
  tokens and rounded toward fewer tokens saved
- page dates: the eval pass searched 2026-11-24 to 2026-12-03 and dropped every page dated before 2026-11-22, and the
  fresh pass searched 2026-12-03 to 2026-12-04 and dropped every page dated before 2026-12-03, so every eval and
  fresh page postdates the weights' upload of 2026-11-20 = heldout/crawl_log_eval.json and
  fresh/set/crawl_log_eval.json (search_window, accept_from), with crawl.py's process_scrape, which drops a page whose
  date falls before accept_from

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
  7 supported; 16 right calls. The base: 8 answered, 8 with the fixed sentence, 0 in its own words; 7 of 8
  cited, 7 supported; 16 right calls = real-applications-more/assessment.jsonl, entry ft-inkling, bundle
  registered: reply_type, every_sentence_cited and cited_ids_real, all_supported (the judge's verdict, or the reading's
  where judge_and_hand_differ), right_call
- the quoted replies = real-applications-more/replies.jsonl: the entry's q06 (the Fed's later hikes)
