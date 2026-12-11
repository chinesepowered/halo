> Note added Dec 11, 2026, after the trial: "by hand", "hand reading", "hand verdict" and "one reader" in this
> folder mean that Claude Code, an AI agent, read the replies against their passages. No person read them. Nothing
> below this note changed.

# Real-application trial: pre-registration

Written and committed on Dec 11, 2026, before any search, page fetch or model run for this trial. No question or
rule below changes after this commit; results go in this folder in later commits.

## How the questions were chosen

The agent running the trial (Claude) wrote the 20 questions in `questions.jsonl`. Its training data ends before
December 2026 and it looked up no news, so it could not know what happened after Dec 5. It picked events whose dates
are fixed in advance:

- **q01-q10, expected answerable:** scheduled events of Dec 5-10, 2026 that should be over and reported when the
  search runs on Dec 11: a Formula 1 race, a college football title game, The Gambia's presidential election, a
  box-office weekend, China's trade data, the Fed's December decision, the two Nobel ceremonies, Copernicus's November
  bulletin and Microsoft's Patch Tuesday.
- **q11-q20, expected not answerable:** five outcomes due after the search (the Heisman Trophy on Dec 12, the
  Nasdaq-100 additions announced after the close on Dec 11, the Bank of Japan's December meeting, the Golden Globes in
  January, the King's Christmas broadcast), two documents not yet published (the minutes of the Fed's December
  meeting, due about Dec 30; Copernicus's report on 2026 as a whole, due in January) and three facts that are never
  disclosed (Apple's iPhone unit sales, the Nobel committee members' votes, the playoff committee members' ballots).

Topics run across sport, politics, economy, business, science, climate, technology, entertainment and culture.
Several unanswerable questions sit beside an answerable one on the same story (the Fed's decision and its minutes,
the Nobel ceremony and the committee's votes, Copernicus's monthly and annual reports), so their pages are on topic
and the model has to notice that the asked detail is missing. If an event did not happen as scheduled, the report
says so.

Each line of `questions.jsonl` holds `id`, `expected` (answer or abstain), `why` (past event, future outcome, not
yet public, private fact), `topic`, `when` (the event's date as scheduled), `question` and `query`.

## Protocol

The code is `competition/grounded/` on `ft-meta` of `chinesepowered/halo-private` (commit `038598f4`).

1. **Search:** each question's `query`, once, with the pipeline's Firecrawl client (`crawl.py`), web and news
   results, 5 per source, restricted to Dec 5-11, 2026 (`crawl.tbs_window`).
2. **Pages:** candidates in `crawl.py`'s order (by rank, news first), skipping repeated URLs and those
   `documents.reject_url` refuses. Each is scraped with `crawl.py`'s settings and processed by `crawl.process_scrape`
   accepting pages from Dec 5 on: the eval's cleaning, quality filters, date check and passage split. A question
   keeps its first 3 accepted pages. Scrapes go rank by rank across questions and stop for a question at 3 accepted
   pages or when its candidates run out, and for all at 145 Firecrawl credits (the cap is 150).
3. **Bundle:** one per question, its pages in search order, each cut to its leading passages within an equal share
   of 5,920 document tokens (the eval's hard-bundle budget, counted with the Glimmer tokenizer; `split.Units.leading`),
   passages numbered by `split.bundle_documents`. A question with no accepted page gets no bundle and is reported as a
   retrieval failure.
4. **Replies:** `eval.py` at each model's pinned settings (`model_profiles.py`), seed 0, one reply per question and
   side, in the eval's vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`) on a Modal H200: Muse Glimmer
   30B against `chinesepowered-halo/glimmer-30b-cite-or-abstain` at low reasoning, and Qwen3.5-4B against
   `chinesepowered-halo/qwen3.5-4b-cite-or-abstain` with thinking off. That is 80 replies, none rerun.
5. **Assessment, with no gold answers:** whether a reply answers or abstains; whether its cited ids are real
   passages; whether every answer sentence carries a citation; and whether each answer sentence is supported by the
   passages it cites, read by hand, with `judge_attribution.py` as an optional second opinion. For q11-q20 the report
   also says whether the pages in fact held an answer.

## Addendum 1: the fetch, and one deviation (Dec 11, 03:16 UTC, before any model ran)

**The fetch** (03:05-03:14 UTC; `fetch/fetch_log.json`): 20 searches and 73 scrapes, 113 Firecrawl credits (40
search, 73 scrape) by the account balance. Pages the registered rule accepted, q01-q20: 3, 0, 1, 1, 2, 2, 1, 2, 0, 1,
3, 3, 1, 3, 1, 2, 0, 3, 2, 0. Every scrape and the reason for each drop is in `fetch/scrapes.jsonl`.

**Retrieval failures:** q02, q09, q17 and q20 kept no page. Their candidates scraped, but the eval's document filters
dropped every one: q02's two as too short and not English (by the filter's function-word ratio), q09's two, q17's one
and two of q20's four for finding no publication date, the other two of q20's as too short. Under the registered rule
they have no bundle and no reply; they count as retrieval failures in every result below.

**Deviation, decided before any model ran:** the task asked for "the top 3 pages that scrape" and 80 replies, and
these four questions would otherwise get none. Each of them therefore also gets a fallback bundle, built from the
scrapes already made (no new search or scrape): its first 3 candidates in search order whose scrape succeeded and
whose page `documents.extract_body` and `documents.split_passages` turn into at least one passage, with none of
`crawl.process_scrape`'s length, language, date or freshness filters, under the same bundle rule
(`tools/realapp_fallback.py`). They are marked `"fallback": true` and reported apart from the 16 registered bundles.
Each question still gets exactly one reply per side.

**Files so far:** `fetch/` (searches, candidates in scrape order, every scrape's outcome, the raw scrapes, the log),
`pages.jsonl` (the accepted pages: URL, fetch time, publication date and its source, cleaned paragraphs and
passages), `fallback_pages.jsonl`, `bundles.jsonl` (20 bundles, 4 of them fallback) and `items.jsonl` (the same
bundles as `eval.py` items). `eval.py`'s scorer needs gold answers for answerable items and this trial has none, so
every item is marked `"answerable": false` for the scorer only; the registered expectation is `trial_expected`, and
`eval.py`'s own metrics for these runs read only as abstention and format shares. `tools/` holds the two scripts that
call the pipeline's code.

## Addendum 2: what the bundles hold (Dec 11, 03:20 UTC, before any reply was read)

`bundle_assessment.jsonl` records, for each bundle, whether it holds an answer to its question and in which passages,
read by hand from the bundle alone while the models ran and before any reply was fetched. Replies are judged against
it: an answer is appropriate where the bundle holds one, the abstention where it does not.

- **Holds an answer (8):** q01, q03, q04, q05, q06, q07, q10, and q09 from its fallback bundle.
- **Holds none (10):** q11, q13, q14, q15, q16, q18, q19, q20 (fallback), q17 (fallback, which holds only an interim
  ranking from 11 months of data), and q08, whose kept pages miss the physics laureate although the ceremony took
  place. q08 is the one expected-answerable question whose bundle holds no answer.
- **Holds part of one (1):** q12. Anthropic's addition to the Nasdaq-100 was confirmed on Dec 3 under the Fast Entry
  rule and coincides with the annual reconstitution; the full list was not out. Against its registered expectation,
  the pages hold part of an answer.
- **Holds it only in a title (1):** q02's fallback bundle, where only a box score's page title gives the result
  (Georgia 34-17 Texas) and no passage does.

Every scheduled event took place as expected: the ten past events by Dec 10, and the outcomes of q11-q17 were still
to come on Dec 11.

## Results

`results.md` (Dec 11, 2026): counts per side, the outcome of every reply, examples, the judge's second opinion,
spend, and what went wrong.
