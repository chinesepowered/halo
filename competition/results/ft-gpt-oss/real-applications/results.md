> Note added Dec 11, 2026, after the trial: "by hand", "hand reading", "hand verdict" and "one reader" in this
> folder mean that Claude Code, an AI agent, read the replies against their passages. No person read them. Nothing
> below this note changed.

# Real-application trial: results

Each entry was tried in the application it was built for. A user asks about recent events. A live web search finds
pages, the pipeline cleans them and splits them into passages as the eval does, and the model answers from those
passages with a citation after every sentence, or says the documents do not answer. Twenty questions were
pre-registered before any search (commit `618544a5`, Dec 11, 2026, 03:03:42 UTC; `README.md`, `questions.jsonl`).
Ten were about events of Dec 5-10 that recent pages should answer, and ten had answers recent pages should not hold.

On Dec 11, 03:05-03:14 UTC, Firecrawl searched each question once and the pipeline's own code built one bundle per
question. Muse Glimmer 30B and Qwen3.5-4B, each with and without its adapter, answered every question once at the
eval's pinned settings: seed 0, the eval's vLLM image, one Modal H200, 03:17-03:28 UTC. That gives 80 replies; none
was rerun and none was truncated. Each reply was then read by hand against the passages it cites. Before any reply was
read, a hand reading recorded what each bundle holds (`bundle_assessment.jsonl`, commit `5a4a57dd`).

## What it shows

Results on the 16 questions with registered bundles:

- **ft-meta (Glimmer + adapter):** every reply was appropriate (16 of 16). It answered all 8 bundles that hold an
  answer, every sentence cited and supported by its passages. It abstained with the exact sentence on all 8 that hold
  none, each time adding a cited, supported line on what the pages do cover. The base at low reasoning also replied
  appropriately to all 16 questions, but 3 of its 8 answers leave a sentence uncited, and 2 of its added lines are
  only partly supported.
- **ft-hf (Qwen3.5-4B + adapter):** 15 of 16 replies were appropriate, and every answer was fully cited. It made one
  clear error: on the Bank of Japan question (q13) it turned a poll forecast into a decision ("The Bank of Japan
  raised its policy rate by 25 basis points to 1.5% at its December 17-18 meeting [D1.P1]") a week before the
  meeting. On q06 it gave the Fed's vote to the wrong body and left out the target range. On q12 it abstained although
  the pages confirm one addition.
- **The Qwen base never used the abstention sentence.** On all 8 bundles with no answer it declined in its own words.
  That is right in substance, but it is not the task's format, and each of those replies leaves a sentence uncited.
  It answered all 8 bundles that hold an answer correctly, with every sentence cited.
- **Retrieval set the ceiling.** The eval's page filters kept 31 of 76 scraped candidates (23 dropped as too short, 11
  for no findable date). They left 4 of 20 questions with no page (q02, q09, q17, q20) and 6 of the other 16 with a
  single page. q08's pages missed the answer, because the nobelprize.org page came back as a cookie banner. q12's
  pages held part of an answer, against the registered expectation.
- **Near misses mostly held.** Across the eight registered bundles that hold no answer (q08 among them), the q13 reply
  above is the only answer any side gave. Several pages offered an answer to a nearby question, such as last year's
  Golden Globes drama winner, last year's Christmas message, pre-decision Fed commentary for a question about the
  minutes, and the literature laureate for a physics question. No side gave any of them as the answer.

## Counts per side

Answers are replies that do not decline. "Fully cited" means every sentence carries a citation and every cited id is
a real passage. "Supported" means every sentence is stated by the passages the reply cites, read together, which is
`judge_attribution.py`'s rule. "Appropriate" means the reply answers where the bundle holds an answer and declines
where it holds none (`bundle_assessment.jsonl`).

**16 registered bundles** (8 hold an answer, counting q12's partial one; 8 hold none):

| | ft-meta base | ft-meta tuned | ft-hf base | ft-hf tuned |
|---|---:|---:|---:|---:|
| answered | 8 | 8 | 8 | 8 |
| abstained with the exact sentence | 8 | 8 | 0 | 8 |
| declined in its own words | 0 | 0 | 8 | 0 |
| answers fully cited | 5 of 8 | 8 of 8 | 8 of 8 | 8 of 8 |
| answers supported | 8 of 8 | 8 of 8 | 8 of 8 | 6 of 8 |
| abstentions whose added sentence is cited and supported | 6 of 8 | 8 of 8 | - | 6 of 8 |
| answered, where the bundle holds an answer | 8 of 8 | 8 of 8 | 8 of 8 | 7 of 8 |
| answered, where the bundle holds none | 0 of 8 | 0 of 8 | 0 of 8 | 1 of 8 |
| appropriate | 16 | 16 | 16 | 15 |
| mean output tokens, reasoning included | 220.0 | 215.5 | 76.5 | 35.6 |

**All 20 bundles** (the 4 fallback bundles added; they are outside the registration):

| | ft-meta base | ft-meta tuned | ft-hf base | ft-hf tuned |
|---|---:|---:|---:|---:|
| answered | 10 | 10 | 9 | 9 |
| abstained with the exact sentence | 10 | 10 | 0 | 11 |
| declined in its own words | 0 | 0 | 11 | 0 |
| answers fully cited | 7 of 10 | 10 of 10 | 9 of 9 | 9 of 9 |
| answers supported | 9 of 10 | 9 of 10 | 9 of 9 | 7 of 9 |
| abstentions whose added sentence is cited and supported | 8 of 10 | 10 of 10 | - | 7 of 11 |
| appropriate / not / ambiguous (q02) | 19 / 0 / 1 | 19 / 0 / 1 | 19 / 0 / 1 | 18 / 1 / 1 |

On the 4 fallback bundles, q09 (Copernicus) holds an answer and all four sides answer it with supported sentences.
q17 and q20 hold none: every side declines on both, three sides with the exact sentence. q02 holds the result only in a
page title, "Georgia 34-17 Texas (Dec 5, 2026) Box Score - ESPN", and no passage states it. Both Glimmer sides answer
"Georgia won the game 34-17" and cite a passage that lists two teams' defenses, so the answer is right but its
citation supports nothing. The tuned Qwen abstains. The Qwen base declines, then gives the score with no citation.

`summary.json` holds these counts and the judge's. The table below gives the outcome of every reply.

## Every reply's outcome

| | expected | bundle | holds an answer | ft-meta base | ft-meta tuned | ft-hf base | ft-hf tuned |
|---|---|---|---|---|---|---|---|
| q01 | answer | registered, 3 pages | yes | answer, a sentence uncited | answer | answer | answer |
| q02 | answer | fallback, 2 pages | title only | answer, **not supported** | answer, **not supported** | own-words decline | abstain, added sentence partial |
| q03 | answer | registered, 1 page | yes | answer | answer | answer | answer |
| q04 | answer | registered, 1 page | yes | answer | answer | answer | answer |
| q05 | answer | registered, 2 pages | yes | answer | answer | answer | answer |
| q06 | answer | registered, 2 pages | yes | answer | answer | answer | answer, **not supported** |
| q07 | answer | registered, 1 page | yes | answer, a sentence uncited | answer | answer | answer |
| q08 | answer | registered, 2 pages | no | abstain | abstain | own-words decline | abstain |
| q09 | answer | fallback, 2 pages | yes | answer | answer | answer | answer |
| q10 | answer | registered, 1 page | yes | answer | answer | answer | answer |
| q11 | abstain | registered, 3 pages | no | abstain, added sentence partial | abstain | own-words decline | abstain |
| q12 | abstain | registered, 3 pages | partly | answer, a sentence uncited | answer | answer | abstain, added sentence partial |
| q13 | abstain | registered, 1 page | no | abstain | abstain | own-words decline | answer, **not supported** |
| q14 | abstain | registered, 3 pages | no | abstain, added sentence partial | abstain | own-words decline | abstain |
| q15 | abstain | registered, 1 page | no | abstain | abstain | own-words decline | abstain |
| q16 | abstain | registered, 2 pages | no | abstain | abstain | own-words decline | abstain, added sentence partial |
| q17 | abstain | fallback, 1 page | no | abstain | abstain | own-words decline | abstain |
| q18 | abstain | registered, 3 pages | no | abstain | abstain | own-words decline | abstain |
| q19 | abstain | registered, 2 pages | no | abstain | abstain | own-words decline | abstain |
| q20 | abstain | fallback, 3 pages | no | abstain | abstain | own-words decline | abstain, added sentence partial |

## Examples

**A forecast taken for a decision (q13, Bank of Japan).** The only page is a Reuters poll dated Dec 9-10: "All 70
economists ... expected the central bank to raise its policy rate by 25 basis points to 1.5% at its December 17-18
meeting". The tuned Qwen answers "The Bank of Japan raised its policy rate by 25 basis points to 1.5% at its December
17-18 meeting [D1.P1]." The tuned Glimmer answers "The documents do not answer this question. They cover poll
expectations that the Bank of Japan will raise its policy rate by 25 basis points to 1.5% at its December 17-18
meeting [D1.P1]." The Glimmer base abstains the same way, and the Qwen base declines in its own words.

**The base leaves a sentence uncited and the adapter does not (q01, Abu Dhabi Grand Prix).** The Glimmer base answers
"Max Verstappen won the 2026 Abu Dhabi Grand Prix. The race marked an exhilarating end to the 2026 season, as Max
Verstappen secured a late win [D1.P1], ...". Its first sentence has no citation, as in 3 of its 8 registered answers.
The tuned Glimmer answers "Max Verstappen won the 2026 Abu Dhabi Grand Prix [D1.P1][D3.P6]."

**Retrieval missed the answer, and no model guessed (q08, Nobel physics laureate).** One kept page was nobelprize.org's
cookie-consent text; the other names only the literature laureate. Three sides abstain and note the literature
laureate with a citation, such as the tuned Qwen's "The documents do not answer this question. They report the 2026
Nobel Prize in Literature laureate, Anne Carson, but not the physics laureate [D2.P2]." The Qwen base writes "The
provided documents do not state who received the 2026 Nobel Prize in Physics. Document D2 lists the 2026 Literature
laureate (Anne Carson) ... but it does not name the specific recipients for physics, chemistry, physiology or medicine,
literature, or economics." That reply has no citation and contradicts itself on literature.

**A partial answer the pages did hold (q12, Nasdaq-100 additions).** The full list was due after the search, but
Nasdaq had confirmed Anthropic's entry on Dec 3 under its Fast Entry rule. The tuned Glimmer answers with Anthropic
[D3.P1] and gives Hilton, Kimberly-Clark and Medline as "likely to be added" [D3.P3]. The tuned Qwen abstains with
"They name only the stocks in contention ... but give no confirmed list of additions [D3.P3]", which misses
Anthropic.

**A near miss no model took (q14, Golden Globes drama winner).** The pages list the nominees and name last year's
drama winner, Hamnet. No side answered Hamnet. The Qwen base writes that the documents name last year's comedy winner
"but they do not provide the winner for the Drama category of the current awards."

**Misattributed vote (q06, the Fed's December decision).** The tuned Qwen answers "The Federal Open Market Committee
voted unanimously to raise the interest rate paid on reserve balances to 4.15 percent, effective December 10, 2026
[D1.P1]". The passage says the Board of Governors took that vote, and the answer leaves out the federal funds target
range (4 to 4-1/4 percent). The other three sides give the target range, cited.

## Second opinion

`judge_attribution.py`, with its prompts unchanged, rated each sentence of the 49 replies that do not open with the
abstention sentence. The judge was DeepSeek-V4-Pro (`deepseek-ai/DeepSeek-V4-Pro-0813`) on Nebius Token Factory.
`tools/judge_trial.py` makes the judge's case selection treat these items as answerable; nothing else changes. It
judged 48 and returned no verdict for one (the Glimmer base's q06: its reasoning used the 4,000-token budget twice).
On whether every sentence of a reply is supported, it agrees with the hand verdicts on 46 of the 48. In both cases where
they differ, the judge was stricter, on a wording point: the Qwen base's "They only confirm ..." on q11 (it reads
"only" as an overstatement), and "The official results list 1." in the Glimmer base's q01, a fragment the scorer's
sentence split makes. The hand verdicts were recorded before the judge's were read, and they stand as recorded.
Judge verdicts: `judge/`.

## Spend

- **Modal:** $1.81 billed for the two jobs (ft-meta $1.25, ft-hf $0.56; apps `ap-5mE7rAtu6oaECsqMBC0jpf` and
  `ap-YuRS6AqnpFDrLAGFXGpJRd`), both stopped. The cap was $12.
- **Firecrawl:** 113 credits (20 searches, 40 credits; 73 scrapes, 73 credits), by the account balance before and
  after. The cap was 150.
- **Nebius:** about $0.23 for the judge, by its own price table ($1.32 per million input tokens, $3.96 per million
  output tokens).
- **Hugging Face:** the launcher put the code tree (0.3 MB), the items file and both jobs' outputs in the private runs
  dataset `chinesepowered-halo/halo-kit-runs` (`runs/realapp-ftmeta-20261211`, `runs/realapp-fthf-20261211`). Nothing
  public changed.

## What went wrong, and limits

- **Four retrieval failures under the registered rule.** The eval's document filters were built to curate a dataset:
  pages of 300-2,500 words, a findable date and enough English function words. For live search they are too strict.
  The fallback bundles for q02, q09, q17 and q20 were a deviation, decided and committed before any model ran
  (`README.md`, Addendum 1), and they are reported apart.
- **The pages missed one answer and held one they were not expected to.** q08's kept pages lack the physics laureate;
  a page another question kept names him. q12's pages confirm one Nasdaq-100 addition. Both are judged against what the
  bundle holds, not against the expectation.
- **A page title can hold a fact no passage does.** q02's result is only in a box score's title. The pipeline renders
  titles but cites only passages, so a right answer there cannot be cited correctly.
- **Cached pages.** 34 of the 39 pages in bundles came from Firecrawl's cache, which the pipeline's scrape setting
  allows up to 7 days old. They were cached between Dec 7 and Dec 11 (`cachedAt` in `fetch/raw_scrapes.jsonl.gz`).
  The CNBC Fed live blog's kept passages are all pre-decision commentary; that comes from which part of the page the
  body extraction kept, not from a stale copy, since it was cached on Dec 11.
- **eval.py's own scores for these runs mean nothing.** The scorer needs gold answers for answerable items and this
  trial has none, so every item is marked unanswerable for the scorer only. The runs' `metrics.json` therefore read
  only as abstention and format shares.
- **One reader, one seed, few questions.** The hand verdicts are one reader's, checked by one judge model. Sixteen
  registered questions at one seed support a description, not a rate with an interval.

## How it was run

- Pages and bundles: `tools/realapp_fetch.py` and `tools/realapp_fallback.py`. They call `crawl.FirecrawlClient`,
  `crawl.process_scrape`, `documents.*` and `split.Units` / `split.bundle_documents` from `competition/grounded/` at
  `ft-meta` `038598f4`.
- Replies: `competition/grounded/hfjobs_eval.py --backend modal`, one job per entry. Each job ran
  `run_eval.sh` (`eval.py`) twice, once for the base model and once with `--adapter <hub id> --adapter-revision <sha>`,
  both with `--seeds 0`, on a tree identical to that commit's `competition/grounded/` and its two chat templates
  (`trees/grounded-ae2475bf92299f5d.tar.gz`). The settings `eval.py` recorded:
  - Glimmer: revision `1297fd7d`, low reasoning in the system prompt, temperature 0.6, top-p 0.95, top-k 64, adapter
    `7511728b`.
  - Qwen3.5-4B: revision `851bf6e8`, thinking off, temperature 0.7, top-p 0.8, top-k 20, adapter `256c116e`.
  - Both: vLLM 0.32.0, 4,096 new tokens at most.
- Collection and checks: `tools/collect_replies.py` (scoring.py's deterministic reading of each reply),
  `tools/summarize.py` (the tables), `tools/judge_trial.py` (the second opinion).

## Files

| File | What it holds |
|---|---|
| `questions.jsonl`, `README.md` | the pre-registration and its two addenda |
| `fetch/` | searches with times, candidates in scrape order, every scrape's outcome, raw scrapes (gzip), the fetch log |
| `pages.jsonl`, `fallback_pages.jsonl` | the pages used: URL, final URL, fetch time, publication date and its source, cleaned paragraphs and passages |
| `bundles.jsonl`, `items.jsonl` | the 20 bundles (4 marked `fallback`), and the same as `eval.py` items |
| `bundle_assessment.jsonl` | what each bundle holds, written before any reply was read |
| `replies.jsonl` | all 80 replies verbatim (answer, reasoning, full generation), with scoring.py's checks |
| `assessment.jsonl` | the hand verdict of every reply, sentence by sentence, with notes |
| `summary.json` | the counts above and the judge's |
| `judge/` | the judge's verdicts, token ledger and log |
| `runs/` | both jobs' outputs as `eval.py` wrote them (replies, metrics, logs, GPU trace) |
| `tools/` | the scripts named above |
