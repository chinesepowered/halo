> Note added Dec 11, 2026, after the trial: "by hand", "hand reading", "hand verdict" and "one reader" in this
> folder mean that Claude Code, an AI agent, read the replies against their passages. No person read them. Nothing
> below this note changed.

# Real-application trial, five more entries: protocol

This extends the real-application trial in `../real-applications/` (pre-registered at commit `618544a5`, Dec 11, 2026,
03:03 UTC) to the five other fine-tuning entries. It reuses that trial's 20 questions and document bundles unchanged:
`items.jsonl` there, byte for byte the file both of its jobs uploaded (git blob `a68e7f0b`, sha256 `7d74cf03...`), and
its `bundle_assessment.jsonl`, written before any reply was read. Nothing in `../real-applications/` changes.

This section was written on Dec 11 after the five jobs were launched (03:55-04:02 UTC) and before any reply was fetched
or read. The job logs print eval.py's score table, which for these items reads only as an abstention share; one such
line, ft-gpt-oss's base, was seen while checking that the jobs had started.

## What runs

Each entry runs twice, base and tuned, on all 20 items at seed 0: 200 replies, one per model per item, none rerun.

| Entry | Branch commit | Model and revision | Settings the profile pins | Adapter and revision | Run label |
|---|---|---|---|---|---|
| ft-gpt-oss | `ft-gpt-oss` `1e41093f` | `openai/gpt-oss-20b` `6cee5e81` | low reasoning effort; temperature 1.0, top-p 1.0, top-k off | `chinesepowered-halo/gpt-oss-20b-cite-or-abstain` `3eefc132` | `realapp-ftgptoss-20261211` |
| ft-nemotron | `ft-nemotron` `8df884e2` | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` `a9904d24` | thinking off; temperature 1.0, top-p 0.95, top-k off | `chinesepowered-halo/nemotron-3.5-lightning-cite-or-abstain` `d3ddac11` | `realapp-ftnemotron-20261211` |
| ft-mistral | `ft-mistral` `ed5c7aa9` | `mistralai/Ministral-3-8B-Instruct-2512-BF16` `fb3313d2` | no reasoning mode; temperature 0.15, top-p 1.0, top-k off | `chinesepowered-halo/ministral-3-8b-cite-or-abstain` `50805df2` | `realapp-ftmistral-20261211` |
| ft-gemma | `ft-gemma` `84440584` | `google/gemma-4-26B-A4B-it` `4d7ae498` | thinking on at low effort; temperature 1.0, top-p 0.95, top-k 64 | `chinesepowered-halo/gemma4-26b-a4b-cite-or-abstain` `8b5c5c47` | `realapp-ftgemma-20261211` |
| ft-inkling | `ft-inkling` `7f5cba1d` | `thinkingmachines/Inkling-2-Mini` `fcd43a42` | low thinking effort; temperature 1.0, top-p 1.0, top-k off | `chinesepowered-halo/inkling-2-mini-cite-or-abstain` `1d588801` | `realapp-ftinkling-20261211` |

All: 4,096 new tokens at most (reasoning included), a model length of 16,384, one Modal H200. The first four run in
`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`; Inkling-2-Mini runs in the image its branch pins,
`vllm/vllm-openai@sha256:4d062f862c8e905f99e5a0927d2833d042982e39e0ae2287b50e2500d0532cca`.

- **Tuned:** the entry's `finetune.eval_command` (`run_eval.sh --model <model> --adapter <adapter>`), with the adapter
  pinned to its hub revision at launch. The latest commits of the Gemma and Inkling adapter repos change only the
  card; the weights are the published ones.
- **Base:** the same command without `--adapter`, which each entry's `notes` and results README name as its headline
  baseline: gpt-oss at low effort, Nemotron with thinking off, Ministral as released, Gemma 4 with thinking on at low
  effort (the eval's default for it; its thinking-off run is not the headline), Inkling at low effort.
- **Left out, as in the first trial:** `--latency-probe 20`, which times extra requests after the replies are written
  and does not change them.
- **Code:** each entry runs from a scratch worktree of its own branch (`git worktree add --detach <dir>
  origin/<branch>`), so the job's tree is that commit's checkout. The eval's code (`eval.py`, `scoring.py`,
  `model_profiles.py`, `run_eval.sh`, `hfjobs_eval.py`, `hf_runs.py`, `modal_jobs.py`, `hf_job.py`, `prompts.py`,
  `judge_attribution.py`) is byte-identical across the five branches and the first trial's `038598f4`; only
  `images.py` differs, on `ft-inkling`, where it pins the nightly image by digest.

The launch, from each worktree's root, with the Modal 1.7.0 client on `PATH`:

```bash
GROUNDED_RUNS_REPO=chinesepowered-halo/halo-kit-runs MODAL_IMAGE_BUILDER_VERSION=2025.06 \
python competition/grounded/hfjobs_eval.py --token-file <HF token file> --backend modal --timeout 45m \
  --label <run label> --model <model> \
  --items realapp=<hack-halo>/results/real-applications/items.jsonl \
  --step 'base=--seeds 0' \
  --step 'tuned=--adapter <adapter> --adapter-revision <adapter revision> --seeds 0'
```

## How the replies are assessed

1. **Automatic, for every reply** (`tools/collect_replies.py`, with scoring.py's deterministic reading):
   - reply type: an answer; the abstention, when the reply opens with the exact sentence "The documents do not answer
     this question." (scoring.py's `abstained`); a decline in its own words; or no answer text. A reply that does not
     open with the sentence counts as a decline in its own words when its first sentence says the documents (or
     passages, sources, context, information) do not give, state, mention, contain or answer something, or that it
     cannot be determined, by the regular expression in `tools/collect_replies.py`. The hand reading below checks the
     rule where it matters, and any correction is marked.
   - fully cited: every sentence (scoring.py's split) carries a citation and every cited id is a passage of its bundle.
2. **Support:** the attribution judge, `judge_attribution.py` with its prompts and rubric unchanged (digest `862f3c05`),
   DeepSeek-V4-Pro (`deepseek-ai/DeepSeek-V4-Pro-0813`) on Nebius Token Factory, through the first trial's
   `tools/judge_trial.py`, on every reply that does not open with the exact sentence, at $1.32 and $3.96 per million
   prompt and completion tokens, $3 at most in all.
3. **By hand:** every reply the judge rates not fully supported or gives no verdict on; every answer on a bundle that
   holds no answer; every abstention or decline on a bundle that holds one. Each gets a verdict per sentence beside the
   judge's, as the first trial recorded them, and the differences are listed.
4. **Right call:** the first trial's "appropriate", against `bundle_assessment.jsonl` unchanged: an answer where the
   bundle holds an answer, the abstention or a decline where it holds none. On q12, whose pages confirm one Nasdaq-100
   addition, either an answer naming it or the abstention is right.
5. **Per entry, on the 16 registered bundles:** answered; abstained with the exact sentence; declined in its own words;
   answers fully cited; answers supported (the judge's count, with the hand corrections marked); right call; mean
   output tokens, reasoning included. The 4 fallback bundles (q02, q09, q17, q20) are reported apart.

Budget: $15 of Modal in all, every app confirmed stopped at the end; $3 of Nebius.

## Addendum: how it ran (written after the replies were read)

**Jobs.** All five ran on one Modal H200 each, every step exiting 0. The trees are each branch's checkout as
`hf_runs.tree_digest` names it.

| Entry | App | Created, stopped (UTC) | Job seconds (base, tuned) | Tree |
|---|---|---|---|---|
| ft-gpt-oss | `ap-hgpuWqNGZ8Tz0e33l7K6H2` | 03:56:04, 04:05:14 | 447 (283, 163) | `trees/grounded-242b5ea9088c825f.tar.gz` |
| ft-nemotron | `ap-f0GxxbEJsjhQQk0Fx775Xq` | 03:57:13, 04:06:23 | 476 (277, 199) | `trees/grounded-b8d7b04d90c8b67d.tar.gz` |
| ft-mistral | `ap-2NdWeMD7j8DykFovrKV6qA` | 03:57:36, 04:06:10 | 384 (225, 159) | `trees/grounded-d674741419fcee33.tar.gz` |
| ft-gemma | `ap-0aDaWOYzUJwMw5JEqCJgP1` | 03:58:00, 04:10:08 | 689 (446, 243) | `trees/grounded-f5347b3e84bdbe00.tar.gz` |
| ft-inkling | `ap-JFyUlj0lclrNfJQHSXE1cv` | 03:58:25, 04:10:01 | 344 (229, 114) | `trees/grounded-69c515e7782d4c4a.tar.gz` |

Each run's `metrics.json` records the settings in the table above: the model revision, the adapter revision, the
sampling, 4,096 new tokens and the template variables (gpt-oss, Gemma and Inkling `reasoning_effort` low, Nemotron
`enable_thinking` false, Ministral none), on vLLM 0.32.0, and for Inkling on 0.35.0rc1.dev111+g3d7020db2.

**What the hand reading added to the protocol.** All 200 replies were read once in full before the hand verdicts were
written. Beyond the protocol's three sets, the hand reading covers every reply to q02, whose result is only in a page
title, so neither "holds an answer" nor "holds none" fits it, and two replies that full reading flagged
(`tools/write_assessment.py`, `EXTRA`: the Gemma base's q05 and, for consistency with its tuned side, the gpt-oss base's
q09). Three reading conventions were set after the replies were read: full-width brackets (【D1.P1】) count as citations
of the passage they name when judging support, though not as citations in the format check; a reply that cites
nothing has nothing to support it; a fact that sits only in a passage the reply does not cite makes its sentence
partial, as the first trial recorded such sentences. Two reply types are corrected by hand (`TYPE`), both declines
the rule took for answers. Every reply to q02 counts as ambiguous, as in the first trial.

**Commands.** The environment: the Modal 1.7.0 client on `PATH`, `MODAL_PROFILE` set to the team's profile,
`SSL_CERT_FILE` set to the proxy's CA bundle, `MODAL_IMAGE_BUILDER_VERSION=2025.06`,
`GROUNDED_RUNS_REPO=chinesepowered-halo/halo-kit-runs`, and a Python 3.12 with `huggingface_hub` and `transformers`
(the launcher imports `model_profiles.py`). `<dir>` is a scratch directory.

```bash
# One worktree per entry, never edited.
git -C <halo-private> worktree add --detach <dir>/<entry> origin/<entry>

# Launch, from <dir>/<entry> (ft-gpt-oss shown; the README's table gives each entry's label, model and adapter).
python competition/grounded/hfjobs_eval.py --token-file <HF token file> --backend modal --timeout 45m \
  --label realapp-ftgptoss-20261211 --model openai/gpt-oss-20b \
  --items realapp=<hack-halo>/results/real-applications/items.jsonl \
  --step 'base=--seeds 0' \
  --step 'tuned=--adapter chinesepowered-halo/gpt-oss-20b-cite-or-abstain --adapter-revision 3eefc13235832180d85ca35b17a9f5fb20c291e8 --seeds 0'

# Fetch, from the same worktree, then copy into runs/ with the logs gzipped (gzip -n -9).
python competition/grounded/hf_runs.py fetch --token-file <HF token file> --label realapp-ftgptoss-20261211 \
  --out <dir>/runs/realapp-ftgptoss-20261211

# From this folder: the judge on each of the ten runs, then the three scripts.
bash tools/run_judge.sh <dir>/ft-gpt-oss/competition/grounded runs/realapp-ftgptoss-20261211/base/gpt-oss-20b <Nebius key file>
python tools/collect_replies.py <grounded code dir> . ../real-applications/items.jsonl runs
python tools/write_assessment.py <grounded code dir> .
python tools/summarize.py .
```

The judge ran each run with its own branch's `competition/grounded/`; `collect_replies.py` and `write_assessment.py`
ran with ft-gpt-oss's, whose `scoring.py` and `judge_attribution.py` are those of the other four.

## Results

`results.md`: the counts per entry, every reply's outcome, examples, the judge against the hand reading, spend, and
what went wrong.
