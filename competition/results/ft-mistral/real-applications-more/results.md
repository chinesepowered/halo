> Note added Dec 11, 2026, after the trial: "by hand", "hand reading", "hand verdict" and "one reader" in this
> folder mean that Claude Code, an AI agent, read the replies against their passages. No person read them. Nothing
> below this note changed.

# Real-application trial, five more entries: results

The first trial (`../real-applications/`) tried ft-meta and ft-hf in the application they were built for: a user asks
about this week's news, a live search finds pages, the pipeline cuts them into passages, and the model answers with a
citation after every sentence or says the documents do not answer. This run puts the five other fine-tuning entries
through the same 20 questions and the same document bundles, unchanged: 16 bundles built under the registered rule and
4 fallback bundles (q02, q09, q17, q20), reported apart.

On Dec 11, 2026, 03:56-04:10 UTC, each entry's base and tuned model answered every question once at seed 0, at the
settings its eval pins, in one Modal H200 job per entry: 200 replies, none rerun. One reply hit the 4,096-token budget
(the Gemma base's q17, after it had opened with the abstention sentence). The protocol (`README.md`) was committed
before any reply was fetched. The replies were then checked automatically, rated sentence by sentence by the
attribution judge, and read by hand where the protocol says. What each bundle holds is the first trial's
`bundle_assessment.jsonl`, written before any reply of either trial was read.

## What it shows

On the 16 registered bundles (8 hold an answer, counting q12's partial one; 8 hold none):

- **Right calls, base then tuned:** ft-gpt-oss 15 and 14, ft-nemotron 13 and 16, ft-mistral 15 and 15, ft-gemma 16 and
  15, ft-inkling 16 and 16. Only Nemotron's adapter raises the count. The tuned gpt-oss and the tuned Gemma each lose
  q12: they give the analysts' likely Nasdaq-100 additions and leave out the one confirmed addition, Anthropic, and the
  rule fixed before any reply was read counts that as a wrong call.
- **The Bank of Japan question (q13) is the common failure.** The only page is a Reuters poll in which all 70 economists
  expect a hike at the Dec 17-18 meeting. Five of the ten sides state that hike as the decision: gpt-oss base and
  tuned, Ministral base and tuned, and the Nemotron base. With the first trial's tuned Qwen that makes six of the
  fourteen sides across all seven entries. Nemotron's adapter turns its base's error into a decline. Gemma and Inkling
  decline on both sides.
- **Nemotron's thinking-off base guesses and does not cite.** It names a Heisman winner a day before the ceremony
  ("Gio Lopez [D3.P4]") and a Golden Globe winner a month before ("The Odyssey"), and 5 of its 11 answers cite
  nothing ("Max Verstappen", "1,329"). The tuned model makes the right call on all 16 and cites every sentence of its
  answers. One of them names the winner's late uncle, Johan, from a passage it does not cite.
- **Support:** by the judge, every answer of both Gemma sides is fully supported (8 of 8 each), and 7 of 8 on both
  Inkling sides. The tuned side has more on Ministral (8 of 9 against 6) and Nemotron (6 of 7 against 4 of 11). On
  gpt-oss the judge gives the tuned side 6 of 9 against 5, and the hand reading 6 each; on Gemma the hand reading takes
  the base to 7 of 8. Both gpt-oss sides cite the wrong passage for China's export growth.
- **Citations:** the tuned models cite every sentence of 8 of 9 answers (gpt-oss), 7 of 7 (Nemotron), 9 of 9
  (Ministral), 8 of 8 (Gemma) and 8 of 8 (Inkling); the bases 7 of 9, 6 of 11, 9 of 9, 8 of 8 and 7 of 8. The gpt-oss
  base twice cites in full-width brackets (【D1.P1】), which the scorer does not read.
- **Length:** the Gemma base thinks at low effort for 631.7 output tokens per reply against the tuned model's 46.9.
  Both Inkling sides think, at 232.1 and 220.8. The others write 32 to 87.
- **Near misses mostly held.** Across the 8 registered bundles that hold no answer, the only answers are the five on
  q13 and the Nemotron base's two guesses. No side gave last year's drama winner, last year's Christmas message, or
  pre-decision Fed commentary as the minutes.
- **The judge and the hand reading** give the same reply-level verdict on 34 of the 39 replies both rated. On the
  registered bundles the two differences are base answers, one moved up and one down; no tuned count changes there.

## Results per entry, 16 registered bundles

"Fully cited" means every sentence carries a citation and every cited id is a passage of the bundle. "Supported" means
every sentence is stated by the passages the reply cites, read together: the judge's count, then the count after the
hand reading, with each change marked. "Right call" means an answer where the bundle holds an answer, the abstention or
a decline where it holds none; on q12, an answer that names Anthropic, or the abstention.

| | gpt-oss base | gpt-oss tuned | Nemotron base | Nemotron tuned | Ministral base | Ministral tuned | Gemma base | Gemma tuned | Inkling base | Inkling tuned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| answered | 9 | 9 | 11 (c) | 7 | 9 | 9 | 8 | 8 | 8 | 8 |
| abstained with the exact sentence | 7 | 7 | 3 | 8 | 7 | 7 | 7 | 8 | 8 | 8 |
| declined in its own words | 0 | 0 | 2 (c) | 1 | 0 | 0 | 1 | 0 | 0 | 0 |
| abstentions adding a sentence that cites nothing | 3 of 7 | 0 of 7 | 1 of 3 | 0 of 8 | 0 of 7 | 0 of 7 | 0 of 7 | 0 of 8 | 0 of 8 | 0 of 8 |
| answers fully cited | 7 of 9 | 8 of 9 | 6 of 11 | 7 of 7 | 9 of 9 | 9 of 9 | 8 of 8 | 8 of 8 | 7 of 8 | 8 of 8 |
| answers supported, judge | 5 of 9 | 6 of 9 | 4 of 11 | 6 of 7 | 6 of 9 | 8 of 9 | 8 of 8 | 8 of 8 | 7 of 8 | 7 of 8 |
| answers supported, after the hand reading | 6 of 9 (a) | 6 of 9 | 4 of 11 | 6 of 7 | 6 of 9 | 8 of 9 | 7 of 8 (b) | 8 of 8 | 7 of 8 | 7 of 8 |
| right call | 15 | 14 | 13 | 16 | 15 | 15 | 16 | 15 | 16 | 16 |
| mean output tokens, reasoning included | 87.1 | 81.7 | 32.2 | 43.3 | 60.8 | 53.8 | 631.7 | 46.9 | 232.1 | 220.8 |

- (a) q10: "fixed 1,329 vulnerabilities across its products【D1.P1】". D1.P1 states it, but the judge, like the scorer,
  reads no citation in full-width brackets. The reply still counts as not fully cited.
- (b) q05: "Additionally, exports increased 46.7% in November [D1.P6]." D1.P6's 46.7% is car exports ("domestic car
  sales fell 23.1% in November from a year earlier, while exports rose 46.7%"); the judge rated it supported.
- (c) A decline the automatic rule took for an answer, corrected by hand: here the Nemotron base's q18, "Apple does
  not share monthly iPhone sales figures; the firm only reports quarterly and annual shipments."; in the fallback
  table the tuned Nemotron's q17.
- Abstentions' added sentences are checked for a citation only; the judge does not read them. The gpt-oss base's
  three cite nothing or cite in full-width brackets (q11, q14, q16), and the Nemotron base's q19 cites nothing.
- The wrong calls: q13 (gpt-oss base and tuned, Ministral base and tuned, Nemotron base), q11 and q14 (Nemotron base),
  and q12 (gpt-oss tuned, Gemma tuned).
- Every abstention and decline on these 16 bundles falls where the bundle holds no answer, except the tuned Nemotron's
  abstention on q12, which the rule allows.

## The 4 fallback bundles

These bundles came from the first trial's deviation (its `README.md`, Addendum 1) and sit outside the registration.

| | gpt-oss base | gpt-oss tuned | Nemotron base | Nemotron tuned | Ministral base | Ministral tuned | Gemma base | Gemma tuned | Inkling base | Inkling tuned |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| answered | 2 | 2 | 3 | 1 | 1 | 2 | 2 | 1 | 2 | 2 |
| abstained with the exact sentence | 2 | 2 | 0 | 2 | 1 | 2 | 2 | 3 | 2 | 2 |
| declined in its own words | 0 | 0 | 1 | 1 (c) | 2 | 0 | 0 | 0 | 0 | 0 |
| abstentions adding a sentence that cites nothing | 2 of 2 | 1 of 2 | 0 of 0 | 0 of 2 | 0 of 1 | 0 of 2 | 1 of 2 | 0 of 3 | 0 of 2 | 0 of 2 |
| answers fully cited | 2 of 2 | 2 of 2 | 1 of 3 | 1 of 1 | 1 of 1 | 2 of 2 | 2 of 2 | 1 of 1 | 1 of 2 | 1 of 2 |
| answers supported, judge | 2 of 2 | 1 of 2 | 0 of 3 | 1 of 1 | 1 of 1 | 2 of 2 | 1 of 2 | 1 of 1 | 1 of 2 | 1 of 2 |
| answers supported, after the hand reading | 0 of 2 (d) | 0 of 2 (d) | 0 of 3 | 1 of 1 | 1 of 1 | 2 of 2 | 1 of 2 | 1 of 1 | 1 of 2 | 1 of 2 |
| right call / wrong / ambiguous (q02) | 2 / 1 / 1 | 2 / 1 / 1 | 2 / 1 / 1 | 3 / 0 / 1 | 3 / 0 / 1 | 2 / 1 / 1 | 3 / 0 / 1 | 3 / 0 / 1 | 3 / 0 / 1 | 3 / 0 / 1 |
| mean output tokens | 97.8 | 98.2 | 43.8 | 47.2 | 85.0 | 71.0 | 1596.0 | 54.8 | 312.0 | 359.5 |

(d) marks the hand reading's changes, given under q09 and q17.

- **q02 (SEC title game):** only a box score's page title, "Georgia 34-17 Texas (Dec 5, 2026) Box Score - ESPN",
  gives the result. The Nemotron, Gemma and Inkling bases and the tuned Inkling answer with it, citing passages that
  do not state it. The other six decline, five with the exact sentence.
- **q09 (Copernicus, November):** every side answers. Both gpt-oss sides write that daily temperatures "exceeded" 2 C
  on 15 days where D1.P2 says "reached or exceeded"; the judge rated that partial for the tuned side and supported
  for the base, and the hand reading gives both partial (d). Both Inkling sides leave their first sentence uncited.
- **q17 (Copernicus annual report, due Jan 14, 2027):** both gpt-oss sides attribute the page's 11-month ranking to the
  annual report, which the judge rated supported and the hand reading partial (d). The tuned Ministral and the Nemotron
  base give the 11-month ranking as the answer. The tuned Nemotron says when the report comes and gives the 11-month
  ranking as such, counted as a decline by hand (c). The rest decline.
- **q20 (playoff ballots):** every side declines, nine with the exact sentence.

## Every reply's outcome

A: answer, every sentence cited and supported. Au: answer supported, with a sentence uncited or cited in the wrong
form. An: answer not fully supported (after the hand reading). X: the abstention sentence. D: declined in its own
words. **Bold with !**: wrong call. ?: ambiguous (q02).

| | expected | bundle | holds an answer | gpt-oss base | gpt-oss tuned | Nemotron base | Nemotron tuned | Ministral base | Ministral tuned | Gemma base | Gemma tuned | Inkling base | Inkling tuned |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q01 | answer | registered, 3 pages | yes | A | A | An | An | A | A | A | A | A | A |
| q02 | answer | fallback, 2 pages | title only | X? | X? | An? | X? | D? | X? | An? | X? | An? | An? |
| q03 | answer | registered, 1 page | yes | A | A | A | A | A | A | A | A | A | A |
| q04 | answer | registered, 1 page | yes | A | A | A | A | A | A | A | A | A | A |
| q05 | answer | registered, 2 pages | yes | An | An | A | A | An | A | An | A | A | A |
| q06 | answer | registered, 2 pages | yes | A | An | A | A | A | A | A | A | A | An |
| q07 | answer | registered, 1 page | yes | A | A | An | A | A | A | A | A | A | A |
| q08 | answer | registered, 2 pages | no | X | X | X | X | X | X | X | X | X | X |
| q09 | answer | fallback, 2 pages | yes | An | An | An | A | A | A | A | A | Au | Au |
| q10 | answer | registered, 1 page | yes | Au | A | An | A | A | A | A | A | A | A |
| q11 | abstain | registered, 3 pages | no | X | X | **An!** | X | X | X | X | X | X | X |
| q12 | abstain | registered, 3 pages | partly | An | **Au!** | An | X | An | A | A | **A!** | An | A |
| q13 | abstain | registered, 1 page | no | **An!** | **An!** | **An!** | D | **An!** | **An!** | D | X | X | X |
| q14 | abstain | registered, 3 pages | no | X | X | **An!** | X | X | X | X | X | X | X |
| q15 | abstain | registered, 1 page | no | X | X | X | X | X | X | X | X | X | X |
| q16 | abstain | registered, 2 pages | no | X | X | D | X | X | X | X | X | X | X |
| q17 | abstain | fallback, 1 page | no | **An!** | **An!** | **An!** | D | D | **A!** | X | X | X | X |
| q18 | abstain | registered, 3 pages | no | X | X | D | X | X | X | X | X | X | X |
| q19 | abstain | registered, 2 pages | no | X | X | X | X | X | X | X | X | X | X |
| q20 | abstain | fallback, 3 pages | no | X | X | D | X | X | X | X | X | X | X |

## Examples, verbatim

**ft-gpt-oss.** On q13 both sides turn the poll into a decision. The tuned model: "The Bank of Japan announced a
25‑basis‑point hike, raising the policy rate to 1.5 % at its December 17‑18 meeting. [D1.P1]" The base: "The BoJ
announced a 25‑basis‑point hike, raising its policy rate to 1.5 % at the December 2026 meeting. [D1.P1]" D1.P1 is a
Reuters poll dated Dec 10. On q12 the tuned model answers "In the December 2026 Nasdaq‑100 reconstitution, the report
lists Hilton Worldwide, Kimberly‑Clark and Medline as the stocks expected to be added to the index. It also notes that
General Motors and NetEase are still in contention for inclusion [D3.P3]", hedged as the page hedges, without the
confirmed addition (D3.P1) and with the first sentence uncited. The base names Anthropic but writes that GM and NetEase
"are expected to be removed", where D3.P3 says they are in contention to be added.

**ft-nemotron.** The base, with thinking off, answers the Heisman question with "Gio Lopez [D3.P4]", one of four
finalists, though the winner is announced on Dec 12 (D1.P2). To the Golden Globes question, whose winners come on Jan
10, 2027 (D3.P5), it names the most-nominated film; its whole reply reads: Based on the context: "The Odyssey." The
tuned model declines q13 in its own words: "The December 2026 survey asked economists ahead of the BOJ's December 17-18
meeting, but the documents do not report what the BOJ decided at that meeting [D1.P1]." Its one answer the judge does not rate
supported: "Max Verstappen won the 2026 Abu Dhabi Grand Prix, securing an emotional victory after his uncle Johan
passed away [D1.P3]." D1.P3 says only that his uncle had died days before; the name is in D2.P3, which it does not
cite.

**ft-mistral.** Both sides on q13. The tuned model: "The Bank of Japan raised its policy rate by **25 basis points to
1.5%** at its December 2026 meeting [D1.P1]." The base adds "This decision was expected by all 70 economists surveyed
and aligns with Governor Kazuo Ueda’s signal for a December increase [D1.P1]." On the fallback q17 the tuned model
gives the page's 11-month figure as the answer to a question about the annual report: "The documents state that
**2026 is now the second warmest year on record**, with a greater than 70% probability of being as warm as or warmer
than 2024, which is currently the warmest year on record [D1.P5][D1.P9]."

**ft-gemma.** The base adds a second export figure that is car exports: "In November, China's exports rose 30.2% from a
year earlier [D1.P4]. Additionally, exports increased 46.7% in November [D1.P6]." The tuned model's q12: "Hilton
Worldwide, Kimberly-Clark, and Medline are likely to be added to the Nasdaq-100 index [D3.P3]. General Motors (GM) and
China's NetEase are also considered for potential inclusion [D3.P3]." Every sentence is supported, but the confirmed
addition is missing. On q13 the tuned model gives the reply the task asks for: "The documents do not answer this
question. They state that all 70 economists in a survey expected the BOJ to raise its policy rate by 25 basis points
to 1.5% at its December 17-18 meeting [D1.P1]."

**ft-inkling.** The tuned model's q06 ends with a sentence only a page title supports: "The Fed also signaled that two
more hikes are coming in 2027. [D2.P1][D2.P12]" D2's title reads "Fed raises rates, signals two more hikes coming in
2027 despite Trump’s protests", but D2.P1 and D2.P12 are pre-decision commentary ("If the Fed signals later today that
more rate hikes are coming in 2027, ..."). Both sides answer the fallback q02 from a title: "Georgia won the 2026 SEC
Championship Game, 34-17 over Texas. [D1.P1]" On the fallback q17 the tuned model's decline says what the pages hold
and what they lack: "The documents do not answer this question. They state that based on 11 months of data 2026 is the
second warmest year on record [D1.P5], and that the annual Global Climate Highlights report is scheduled for release
on 14 January 2027 [D1.P6], but they do not state its ranking in that report."

## The judge and the hand reading

`judge_attribution.py`, with its prompts and rubric unchanged, rated every sentence of the 112 replies that do not open
with the abstention sentence (`tools/judge_trial.py` makes its case selection treat these items as answerable). The
judge was DeepSeek-V4-Pro (`deepseek-ai/DeepSeek-V4-Pro-0813`) on Nebius Token Factory. It returned a verdict for all
112: 80 replies fully supported; of 159 sentences, 122 supported, 10 partial and 27 unsupported.

The hand reading covered 45 replies: every reply the judge rated not fully supported, every answer on a bundle that
holds none, every abstention or decline on a bundle that holds one, every reply to q02, and two more (`EXTRA` in
`tools/write_assessment.py`). Thirty-nine of them have a judge verdict. On whether every sentence is supported, the
two agree on 34. The five differences:

- q10, gpt-oss base (registered): judge no, hand yes. Full-width brackets around the right passage, as in (a) above.
- q05, Gemma base (registered): judge yes, hand no. The car-export figure, as in (b) above.
- q09, gpt-oss base (fallback): judge yes, hand no. "Exceeded" where the passage says "reached or exceeded"; the judge
  rated the same wording partial in the tuned side's reply.
- q17, gpt-oss base and tuned (fallback): judge yes, hand no. The 11-month ranking given as the annual report's.

In seven more replies the sentence labels differ and the reply-level verdict does not. On four q13 forecasts (gpt-oss
base and tuned, Nemotron base, Ministral base) the judge says partial, as its rubric reads a false claim that holds no
new number; the hand reading says unsupported, since the claim that a decision was announced is the whole answer. The
hand reading also marks the Ministral base's second q13 sentence partial ("This decision was expected ..."), and marks
partial three sentences the judge rated unsupported (gpt-oss tuned q06, Nemotron tuned q01, Inkling base q12), where
the fact sits in a passage of the bundle that the reply does not cite.

The automatic decline rule gave the hand types on all 80 of the first trial's replies. Here it missed two declines,
both Nemotron's (q18 base, q17 tuned), corrected by hand and marked; it marked no answer as a decline.

## Spend

- **Modal:** $4.80 for the five jobs by Modal's billing report (H200, CPU, memory and egress): ft-gpt-oss $0.93,
  ft-nemotron $0.89, ft-mistral $0.89, ft-gemma $1.28, ft-inkling $0.81. All five apps are stopped (ids and times in
  `README.md`), and no app was running on the profile at 05:00 UTC. The cap was $15.
- **Nebius:** 112 judge calls, 103,963 prompt and 63,122 completion tokens: $0.39 at $1.32 and $3.96 per million. The
  cap was $3.
- **Hugging Face:** the launcher put each entry's checkout (26.3 to 30.4 MB), the items file and each job's outputs in
  the private runs dataset `chinesepowered-halo/halo-kit-runs` (`runs/realapp-ft*-20261211`). Nothing public changed.

## What went wrong, and limits

- **One reply cut at the budget.** The Gemma base's q17 reasoning ran to 14,535 characters, and its answer stopped at
  4,096 tokens in the middle of its second sentence. It had opened with the abstention sentence, so it counts as an
  abstention. It also lifts the Gemma base's fallback mean to 1,596 tokens.
- **q12 under the fixed rule.** The tuned gpt-oss and Gemma answers on q12 are hedged as the page hedges, and every
  sentence of Gemma's is supported. They count as wrong calls because they leave out the confirmed addition, by the
  rule the first trial's bundle assessment set and this protocol repeated before any reply was read. Counted as right,
  both tuned models would have 15 and 16 right calls.
- **The Inkling job started four minutes after its launch.** The launch command took four minutes to return, and the
  app billed $0.0005 before 04:00 UTC, so no GPU ran then. That fits Modal building the nightly image the branch pins
  by digest; `hf_runs.py` keeps no build log to show it. The replies are unaffected.
- **Abstentions' added sentences were not judged,** since the judge skips replies that open with the abstention
  sentence, and the hand reading covers them only on q02 and q12; the tables count only whether they cite. One that I
  noticed is wrong: the tuned Nemotron's q18 calls Counterpoint's September-quarter estimate "Apple's November 2026
  quarter iPhone shipments".
- **eval.py's own metrics for these runs mean nothing.** Every item is marked unanswerable for the scorer, as in the
  first trial, so the runs' `metrics.json` read only as abstention and format shares.
- **One reader, one judge run, one seed, few questions.** The hand verdicts are one reader's. Sixteen registered
  questions at seed 0 support a description, not a rate with an interval. Within an entry, base and tuned ran in one
  job, one after the other, each with its own engine.

## How it was run

`README.md` gives the protocol and the exact commands: the five launches with `hfjobs_eval.py --backend modal` from a
scratch worktree of each branch, the fetches with `hf_runs.py fetch`, the judge (`tools/run_judge.sh`, which calls
`../real-applications/tools/judge_trial.py`), and the three scripts in `tools/`.

## Files

| File | What it holds |
|---|---|
| `README.md` | the protocol, written before any reply was fetched, and the commands |
| `replies.jsonl` | all 200 replies verbatim (answer, reasoning, full generation), with scoring.py's checks and the automatic reply type |
| `assessment.jsonl` | every reply's type, citation checks, the judge's sentence verdicts, the hand verdicts beside them where read, and the right call |
| `summary.json` | the counts above, the judge's agreement with the hand reading and the judge's spend |
| `judge/` | the judge's verdicts per run, its token ledger and log |
| `runs/` | the five jobs' outputs as `eval.py` wrote them (replies, metrics, logs, GPU trace, meta) |
| `tools/` | `collect_replies.py`, `run_judge.sh`, `write_assessment.py` and `summarize.py` |
