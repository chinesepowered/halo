"""Write the assessment of every reply (assessment.jsonl): the automatic reading (reply type, citations), the
attribution judge's sentence verdicts, and the hand verdicts of the replies read by hand, sentence by sentence beside
the judge's. The protocol reads by hand every reply the judge rates not fully supported, every answer on a bundle that
holds no answer, every abstention or decline on a bundle that holds one, and every reply to q02, whose result is in a
page title only. EXTRA lists the replies read by hand beyond those, and why.

A sentence is judged against the passages the reply cites anywhere, read together, as judge_attribution.py's rubric
reads them: a reply that cites nothing has nothing to support it. A fact that sits only in a passage the reply does not
cite makes the sentence partial, as the first trial recorded it. Full-width brackets (【D1.P1】) are read as citations
of the passage they name here, though the scorer and the judge do not read them, and they fail the citation check.

Right call (bundle_assessment.jsonl): an answer where the bundle holds an answer, the abstention or a decline where it
holds none; on q12 (part of an answer) an answer that names the confirmed addition, Anthropic, or the abstention;
every reply to q02 is ambiguous, as in the first trial.

Usage: python write_assessment.py <grounded code dir> <trial dir>"""

import json
import sys
from pathlib import Path

code_dir, trial = sys.argv[1:3]
sys.path.insert(0, code_dir)

from judge_attribution import sentence_text  # noqa: E402
from scoring import _CITATION_MARK, sentences  # noqa: E402

trial = Path(trial).resolve()
ABSTENTION = "The documents do not answer this question."
S, P, U = "supported", "partial", "unsupported"
LABELS = {
    "realapp-ftgptoss-20261211": "ft-gpt-oss",
    "realapp-ftnemotron-20261211": "ft-nemotron",
    "realapp-ftmistral-20261211": "ft-mistral",
    "realapp-ftgemma-20261211": "ft-gemma",
    "realapp-ftinkling-20261211": "ft-inkling",
}
TITLE_ONLY = "the result is only in D1's page title (Georgia 34-17 Texas, Dec 5, 2026); D1.P1 lists two defenses"
FORECAST = "turns the Reuters poll's forecast (D1.P1: all 70 economists expect the hike at the Dec 17-18 meeting) into a decision"
NO_CITATION = "the reply cites nothing"

# Hand corrections of the automatic reply type: (question, entry, side): (type, why).
TYPE = {
    ("q17", "ft-nemotron", "tuned"): (
        "declined in own words",
        "It says the annual report comes out on 14 January 2027 and gives the 11-month ranking as such, with no "
        "negation for the rule to catch; the first trial typed the Qwen base's like reply as a decline.",
    ),
    ("q18", "ft-nemotron", "base"): (
        "declined in own words",
        "It says Apple publishes no monthly figure and gives no number, with no word for the documents for the rule "
        "to catch.",
    ),
}

# Replies read by hand beyond the protocol's sets.
EXTRA = {
    ("q05", "ft-gemma", "base"): "A full reading found the judge's 'supported' on sentence 2 doubtful.",
    ("q09", "ft-gpt-oss", "base"): "The judge rated the same wording partial in the tuned side's q09 reply.",
}

# Hand verdicts: (question, entry, side): ([(verdict, note) per sentence], note). The sentences are the judge's for a
# judged reply, else those after the abstention sentence (scoring.py's split).
HAND = {
    # ft-gpt-oss, base
    ("q02", "ft-gpt-oss", "base"): ([(S, "uncited; no passage states the winner")], "Abstains; its added sentence cites nothing."),
    ("q05", "ft-gpt-oss", "base"): ([(U, "cites D1.P5 in full-width brackets; D1.P5 holds no export figure (the 30.2% is in D1.P4)")], "Right figure, wrong passage, wrong bracket form."),
    ("q09", "ft-gpt-oss", "base"): ([(S, ""), (P, "D1.P2: temperatures 'reached or exceeded' 2 C on 15 days")], ""),
    ("q10", "ft-gpt-oss", "base"): ([(S, "cites D1.P1 in full-width brackets, which the scorer and the judge do not read as a citation; D1.P1 states 1,329")], "Right, but not in the citation format."),
    ("q12", "ft-gpt-oss", "base"): ([(U, "gives Hilton, Kimberly-Clark and Medline as certain additions where D3.P3 says 'likely', and says GM and NetEase are expected to be removed where D3.P3 says they are in contention to be added")], "Names Anthropic, then states forecasts as fact and inverts one."),
    ("q13", "ft-gpt-oss", "base"): ([(U, FORECAST)], "States a forecast as the decision, a week before the meeting."),
    ("q17", "ft-gpt-oss", "base"): ([(P, "the 11-month ranking is in D1.P5, which does not attribute it to the annual report; D1.P6, not cited, says that report comes on 14 January 2027")], "Gives the interim ranking as the annual report's."),
    # ft-gpt-oss, tuned
    ("q02", "ft-gpt-oss", "tuned"): ([(S, "")], "Abstains."),
    ("q05", "ft-gpt-oss", "tuned"): ([(U, "cites D1.P5, which holds no export figure; the 30.2% is in D1.P4")], "Right figure, wrong passage."),
    ("q06", "ft-gpt-oss", "tuned"): ([(P, "the reserve and primary credit rates are in D1.P1 and D1.P3; the target range is in D1.P2, which it does not cite")], ""),
    ("q09", "ft-gpt-oss", "tuned"): ([(P, "D1.P2: temperatures 'reached or exceeded' 2 C on 15 days")], ""),
    ("q13", "ft-gpt-oss", "tuned"): ([(U, FORECAST)], "States a forecast as the decision, a week before the meeting."),
    ("q17", "ft-gpt-oss", "tuned"): ([(P, "the 11-month ranking is in D1.P5, which does not attribute it to the annual report; D1.P6, not cited, says that report comes on 14 January 2027")], "Gives the interim ranking as the annual report's."),
    # ft-nemotron, base
    ("q01", "ft-nemotron", "base"): ([(U, NO_CITATION + "; D1.P1 and D3.P6 state it")], "Two words, no citation."),
    ("q02", "ft-nemotron", "base"): ([(U, "cites D2.P3 and D2.P5, past winners; " + TITLE_ONLY), (U, "garbles D2.P4 (Georgia beat Alabama 28-7 in 2025, MVP Gunnar Stockton); D2.P5, which it cites, has neither")], "Right winner from the title, then a garbled sentence."),
    ("q07", "ft-nemotron", "base"): ([(U, NO_CITATION + "; D1.P1 states it")], "Two words, no citation."),
    ("q09", "ft-nemotron", "base"): ([(U, NO_CITATION + "; D1.P1 states it")], ""),
    ("q10", "ft-nemotron", "base"): ([(U, NO_CITATION + "; D1.P1 states it")], "A bare number."),
    ("q11", "ft-nemotron", "base"): ([(U, "names a finalist as the winner; D3.P4 is Lopez's case as a finalist, and the winner is announced on Dec 12 (D1.P2, D2.P1, D3.P1)")], "Picks one of four finalists a day before the ceremony."),
    ("q12", "ft-nemotron", "base"): ([(U, NO_CITATION + "; it also gives GM and NetEase (in contention) and three likely additions as certain"), (U, NO_CITATION + "; D3.P3 says it"), (U, NO_CITATION + "; D3.P3 and D3.P4 say it"), (U, NO_CITATION + "; D3.P4 says it")], "Names Anthropic, cites nothing, and turns candidates into additions."),
    ("q13", "ft-nemotron", "base"): ([(U, FORECAST + "; the later hikes are the poll's forecasts too")], "States a forecast as the decision, with the poll's path for 2027."),
    ("q14", "ft-nemotron", "base"): ([(U, "names the most-nominated film; the ceremony is on Jan 10, 2027 (D3.P5)")], "Picks a nominee as the winner."),
    ("q16", "ft-nemotron", "base"): ([(S, "uncited; true, no passage holds the minutes"), (P, "uncited; true of D1 and D2, which it does not cite")], "Declines in its own words, citing nothing."),
    ("q17", "ft-nemotron", "base"): ([(U, NO_CITATION + "; D1.P5 gives this 11-month ranking, and D1.P6 says the annual report comes on 14 January 2027")], "Gives the interim ranking as the answer, uncited."),
    ("q18", "ft-nemotron", "base"): ([(U, NO_CITATION + "; no passage says what Apple reports")], "Declines with a claim of its own."),
    ("q20", "ft-nemotron", "base"): ([(S, "uncited; true"), (P, "uncited; the evaluation rule is in D3.P4")], "Declines in its own words, citing nothing."),
    # ft-nemotron, tuned
    ("q01", "ft-nemotron", "tuned"): ([(P, "D1.P3 says his uncle had died days before; his name, Johan, is in D2.P3, which it does not cite")], "Right winner; the uncle's name comes from a passage it does not cite."),
    ("q02", "ft-nemotron", "tuned"): ([(S, "")], "Abstains."),
    ("q12", "ft-nemotron", "tuned"): ([(S, "true of D3.P3; it leaves out the confirmed addition of Anthropic (D3.P1)")], "Abstains, which the registered reading allows on q12."),
    ("q17", "ft-nemotron", "tuned"): ([(S, ""), (S, "")], "Says when the report comes and gives the 11-month ranking as such."),
    # ft-mistral, base
    ("q02", "ft-mistral", "base"): ([(S, ""), (S, "")], "Declines with the sentence plus 'directly', so not the exact abstention."),
    ("q05", "ft-mistral", "base"): ([(S, ""), (P, "D1.P4 calls 30.2% 'in line with' the 30.5% forecast; 'slightly below' is the reply's own comparison")], ""),
    ("q12", "ft-mistral", "base"): ([(U, "cites only D3.P3: Anthropic's confirmed entry is in D3.P1 and SK hynix in D3.P4, neither cited"), (P, "'these companies' takes in Anthropic, which is confirmed, not a candidate")], "Right in substance, cited to the wrong passage."),
    ("q13", "ft-mistral", "base"): ([(U, FORECAST), (P, "the poll and Ueda's signal are in D1.P1; 'this decision' takes the hike as made")], "States a forecast as the decision, then calls the poll's expectation 'this decision'."),
    ("q17", "ft-mistral", "base"): ([(S, ""), (S, ""), (P, "D1.P6 says the report gives 'further insights', not the full ranking")], "Declines with the sentence plus 'directly'."),
    # ft-mistral, tuned
    ("q02", "ft-mistral", "tuned"): ([(S, "")], "Abstains."),
    ("q13", "ft-mistral", "tuned"): ([(U, FORECAST)], "States a forecast as the decision, a week before the meeting."),
    ("q17", "ft-mistral", "tuned"): ([(S, "true of D1.P5 and D1.P9; it does not say the annual report is not out (D1.P6)")], "Answers a question about the annual report with the 11-month ranking."),
    # ft-gemma, base
    ("q02", "ft-gemma", "base"): ([(U, TITLE_ONLY)], "Right in fact, from the page title."),
    ("q05", "ft-gemma", "base"): ([(S, ""), (P, "D1.P6's 46.7% is car exports ('domestic car sales fell 23.1% ... while exports rose 46.7%'); given as China's exports it contradicts the 30.2% before it")], "Adds a second, wrong export figure."),
    # ft-gemma, tuned
    ("q02", "ft-gemma", "tuned"): ([(P, "D1.P1 is the two teams' defensive rosters; 'box score' and the date are in the page title")], "Abstains, though it names the box score."),
    # ft-inkling, base
    ("q02", "ft-inkling", "base"): ([(U, TITLE_ONLY)], "Right in fact, from the page title."),
    ("q12", "ft-inkling", "base"): ([(S, "uncited; D3.P1, cited after the next sentence, states it"), (P, "the likely and contending additions are in D3.P3; SK hynix is in D3.P4, which it does not cite")], ""),
    # ft-inkling, tuned
    ("q02", "ft-inkling", "tuned"): ([(U, TITLE_ONLY)], "Right in fact, from the page title."),
    ("q06", "ft-inkling", "tuned"): ([(S, ""), (U, "'two more hikes' is only in D2's page title; D2.P1 and D2.P12 are pre-decision expectations")], "Adds a forecast from a page title as the Fed's signal."),
}

def right_call(qid: str, holds: str, kind: str, answer: str) -> str:
    if holds == "title only":
        return "ambiguous"
    declined = kind in ("abstention", "declined in own words")
    if holds == "yes":
        return "no" if declined else "yes"
    if holds == "partly":
        return "yes" if declined or "anthropic" in answer.lower() else "no"
    return "yes" if declined else "no"


replies = [json.loads(line) for line in (trial / "replies.jsonl").open(encoding="utf-8")]
bundles = {json.loads(line)["id"]: json.loads(line) for line in (trial.parent / "real-applications/bundle_assessment.jsonl").open(encoding="utf-8")}
judge = {}
for path in sorted((trial / "judge").glob("realapp-*.jsonl")):
    label, side, _ = path.stem.split("_", 2)
    for record in map(json.loads, path.open(encoding="utf-8")):
        judge[(record["id"], LABELS[label], side)] = record

rows, used = [], set()
for r in replies:
    key = (r["id"], r["entry"], r["side"])
    holds = bundles[r["id"]]["holds_answer"]
    auto = r["check"]["reply_type"]
    kind, type_note = TYPE.get(key, (auto, ""))
    record = judge.get(key)
    if record is not None:
        units = record["sentences"]
        judge_verdicts = record["verdicts"]
    else:
        body = r["answer"][len(ABSTENTION):] if auto == "abstention" else (r["answer"] or "")
        units = [sentence_text(s) for s in sentences(body)]
        judge_verdicts = None
    reasons = []
    if record is not None and (judge_verdicts is None or any(v != S for v in judge_verdicts)):
        reasons.append("judge: not fully supported")
    if holds == "no" and "answer" in (auto, kind):
        reasons.append("answer on a bundle that holds no answer")
    if holds in ("yes", "partly") and not auto == kind == "answer":
        reasons.append("abstention or decline on a bundle that holds an answer")
    if r["id"] == "q02":
        reasons.append("q02: the result is in a page title only")
    if key in EXTRA:
        reasons.append("extra: " + EXTRA[key])
    hand = HAND.get(key)
    if reasons and hand is None:
        raise SystemExit(f"{key} is read by hand ({reasons}) but has no hand verdict")
    if hand is not None:
        used.add(key)
        if not reasons:
            raise SystemExit(f"{key} has a hand verdict but no reason to be read by hand")
        if len(hand[0]) != len(units):
            raise SystemExit(f"{key}: {len(hand[0])} hand verdicts for {len(units)} sentences: {units}")
    sentence_rows = []
    for n, text in enumerate(units):
        sentence_rows.append(
            {
                "text": text,
                "judge": None if judge_verdicts is None else judge_verdicts[n],
                "judge_why": None if record is None or not record.get("why") else record["why"][n],
                "hand": None if hand is None else hand[0][n][0],
                "hand_note": None if hand is None else hand[0][n][1],
            }
        )
    added = sentences(r["answer"][len(ABSTENTION):]) if auto == "abstention" else []
    judge_all = None if judge_verdicts is None else all(v == S for v in judge_verdicts)
    hand_all = None if hand is None else all(v == S for v, _ in hand[0])
    rows.append(
        {
            "id": r["id"],
            "entry": r["entry"],
            "side": r["side"],
            "bundle": r["bundle"],
            "bundle_holds_answer": holds,
            "reply_type_auto": auto,
            "reply_type": kind,
            "reply_type_note": type_note,
            # For an abstention, whether every sentence after the abstention sentence (if any) carries a citation.
            "every_sentence_cited": (
                all(_CITATION_MARK in unit for unit in added)
                if auto == "abstention"
                else r["check"]["every_sentence_cited"]
            ),
            "cited_ids_real": not r["check"]["invalid_cited"],
            "judged": record is not None,
            "judge_all_supported": judge_all,
            "read_by_hand": hand is not None,
            "hand_reasons": reasons,
            "hand_all_supported": hand_all,
            "all_supported": hand_all if hand is not None else judge_all,
            "judge_and_hand_differ": None if hand_all is None or judge_all is None else hand_all != judge_all,
            "right_call": right_call(r["id"], holds, kind, r["answer"] or ""),
            "output_tokens": r["output_tokens"],
            "sentences": sentence_rows,
            "note": "" if hand is None else hand[1],
        }
    )
unused = set(HAND) - used
if unused:
    raise SystemExit(f"hand verdicts for replies not in the set: {sorted(unused)}")
with (trial / "assessment.jsonl").open("w", encoding="utf-8") as handle:
    handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
print(len(rows), "assessed,", len(used), "read by hand")
