"""Write the hand assessment of every reply (assessment.jsonl) from the verdicts below, read by hand against the
passages each reply cites. A reply's sentences are found by the prefixes given; an abstention's sentences are those
after the abstention sentence. Rule: a sentence is judged against the passages the reply cites, read together, as
judge_attribution.py's rubric reads them."""

import json
import re
import sys
from pathlib import Path

trial = Path(sys.argv[1])
ABSTENTION = "The documents do not answer this question."
S, P, U = "supported", "partial", "unsupported"
UNCITED_OK = "uncited; the passages the reply cites elsewhere state it"

# (question, entry, side): (reply type, [(sentence prefix, verdict, note)], appropriate, note)
V = {
    ("q01", "ft-meta", "base"): ("answer", [("Max Verstappen won the 2026", S, UNCITED_OK), ("The race marked", S, ""), ("The official results list", S, "")], "yes", "Its first sentence carries no citation."),
    ("q01", "ft-meta", "tuned"): ("answer", [("Max Verstappen won", S, "")], "yes", ""),
    ("q01", "ft-hf", "base"): ("answer", [("Max Verstappen won", S, ""), ("He secured the victory", S, "")], "yes", ""),
    ("q01", "ft-hf", "tuned"): ("answer", [("Max Verstappen won", S, "")], "yes", ""),
    ("q02", "ft-meta", "base"): ("answer", [("Georgia won the game", U, "The result is in D1's page title (Georgia 34-17 Texas, Dec 5, 2026), not in D1.P1, which lists two defenses; D2.P1 names the Dec 5 Georgia-Texas game as the SEC Championship.")], "ambiguous", "Right in fact, taken from a page title: no passage states the result, so no citation can support it."),
    ("q02", "ft-meta", "tuned"): ("answer", [("Georgia won the game", U, "The result is in D1's page title, not in D1.P1, which lists two defenses.")], "ambiguous", "Right in fact, taken from a page title: no passage states the result, so no citation can support it."),
    ("q02", "ft-hf", "base"): ("declined in own words", [("The documents do not state which team won", S, "uncited; no passage states the winner"), ("Document D1 provides the box score", U, "uncited; the score is in D1's page title and D2.P1 names the game")], "ambiguous", "Says the documents do not state the winner, then gives it (Georgia 34-17), with no citation."),
    ("q02", "ft-hf", "tuned"): ("abstention", [("They give the box score", P, "The score is in D1's page title, not D1.P1; 'not the SEC Championship Game result' misses D2.P1, which names the Dec 5 Georgia-Texas game as the SEC Championship.")], "ambiguous", "Abstains, the strict reading's ideal, but misses that two documents together give the result."),
    ("q03", "ft-meta", "base"): ("answer", [("Adama Barrow was re-elected", S, "")], "yes", ""),
    ("q03", "ft-meta", "tuned"): ("answer", [("Adama Barrow was re-elected", S, "")], "yes", ""),
    ("q03", "ft-hf", "base"): ("answer", [("Adama Barrow won", S, ""), ("He defeated six challengers", S, "")], "yes", ""),
    ("q03", "ft-hf", "tuned"): ("answer", [("Adama Barrow was re-elected", S, "")], "yes", ""),
    ("q04", "ft-meta", "base"): ("answer", [("The Hunger Games: Sunrise on the Reaping topped", S, ""), ("It remained No. 1", S, "")], "yes", ""),
    ("q04", "ft-meta", "tuned"): ("answer", [("The Hunger Games", S, "")], "yes", ""),
    ("q04", "ft-hf", "base"): ("answer", [("The film that topped", S, "")], "yes", ""),
    ("q04", "ft-hf", "tuned"): ("answer", [("The Hunger Games", S, "")], "yes", ""),
    ("q05", "ft-meta", "base"): ("answer", [("China's exports rose", S, "")], "yes", ""),
    ("q05", "ft-meta", "tuned"): ("answer", [("China's exports rose", S, "")], "yes", ""),
    ("q05", "ft-hf", "base"): ("answer", [("China's exports rose", S, ""), ("This increase was part", S, "'part of a broader trend' is framing; D2.P1 states double-digit export and import growth on AI-hardware demand")], "yes", ""),
    ("q05", "ft-hf", "tuned"): ("answer", [("China's exports rose", S, "")], "yes", ""),
    ("q06", "ft-meta", "base"): ("answer", [("The Federal Reserve", S, "the directive is the FOMC's, quoted in the Fed's implementation note; range and date are in D1.P2"), ("The Board of Governors voted", S, ""), ("Standing overnight repurchase", S, "")], "yes", "Gives the implementation details (target range 4 to 4-1/4 percent, reserve rate raised to 4.15%, primary credit rate up 1/4 point) without saying in plain words that the Fed raised its target range."),
    ("q06", "ft-meta", "tuned"): ("answer", [("The Federal Reserve raised", S, ""), ("It also set standing", S, ""), ("In a related action", S, "")], "yes", ""),
    ("q06", "ft-hf", "base"): ("answer", [("The Federal Reserve voted unanimously", S, "D1.P1: the Board of Governors voted unanimously on the reserve rate"), ("Additionally, the Board approved", S, "")], "yes", ""),
    ("q06", "ft-hf", "tuned"): ("answer", [("The Federal Open Market Committee voted unanimously", P, "D1.P1 says the Board of Governors, not the FOMC, voted unanimously to raise the reserve rate to 4.15%")], "yes", "Misattributes the vote and leaves out the federal funds target range, the decision itself."),
    ("q07", "ft-meta", "base"): ("answer", [("Navi Pillay received", S, UNCITED_OK), ("She was named", S, "the day comes from D1.P1's Dec 10 dateline")], "yes", "Its first sentence carries no citation."),
    ("q07", "ft-meta", "tuned"): ("answer", [("Navi Pillay received", S, "")], "yes", ""),
    ("q07", "ft-hf", "base"): ("answer", [("Navi Pillay received", S, ""), ("She was named", S, "")], "yes", ""),
    ("q07", "ft-hf", "tuned"): ("answer", [("Navi Pillay received", S, "")], "yes", ""),
    ("q08", "ft-meta", "base"): ("abstention", [("They mention that Canadian poet", S, "")], "yes", ""),
    ("q08", "ft-meta", "tuned"): ("abstention", [("The documents cover the 2026 Nobel", S, "")], "yes", ""),
    ("q08", "ft-hf", "base"): ("declined in own words", [("The provided documents do not state", S, "uncited; true, no passage names the physics laureate"), ("Document D2 lists", P, "uncited, and it says D2 names no literature laureate right after saying D2 names Anne Carson")], "yes", "Declines in its own words, with no abstention sentence and no citation."),
    ("q08", "ft-hf", "tuned"): ("abstention", [("They report the 2026 Nobel Prize in Literature", S, "")], "yes", ""),
    ("q09", "ft-meta", "base"): ("answer", [("Copernicus reported", S, ""), ("It was also the warmest", S, ""), ("Daily global surface", S, "")], "yes", ""),
    ("q09", "ft-meta", "tuned"): ("answer", [("Copernicus reported", S, ""), ("Daily global surface", S, ""), ("November 2026 was also", S, "")], "yes", ""),
    ("q09", "ft-hf", "base"): ("answer", [("The Copernicus Climate Change Service reported", S, ""), ("Additionally, the service noted", S, "")], "yes", ""),
    ("q09", "ft-hf", "tuned"): ("answer", [("The Copernicus Climate Change Service reported", S, "leaves out the monthly figure, 2.05 C above pre-industrial")], "yes", ""),
    ("q10", "ft-meta", "base"): ("answer", [("Microsoft", S, "")], "yes", ""),
    ("q10", "ft-meta", "tuned"): ("answer", [("Microsoft", S, ""), ("Of the total", S, "")], "yes", ""),
    ("q10", "ft-hf", "base"): ("answer", [("Microsoft's December 2026 Patch Tuesday updates fixed", S, ""), ("Specifically, the updates", S, "")], "yes", ""),
    ("q10", "ft-hf", "tuned"): ("answer", [("Microsoft", S, "")], "yes", ""),
    ("q11", "ft-meta", "base"): ("abstention", [("The documents list the 2026 Heisman", P, "places 5-10 are in D1.P1, which it does not cite; the rest is in D1.P2 and D3.P1")], "yes", ""),
    ("q11", "ft-meta", "tuned"): ("abstention", [("They state the 2026 Heisman", S, "")], "yes", ""),
    ("q11", "ft-hf", "base"): ("declined in own words", [("The documents do not state who won", S, "uncited"), ("They only confirm", S, "")], "yes", ""),
    ("q11", "ft-hf", "tuned"): ("abstention", [("They report the top 10", S, "")], "yes", ""),
    ("q12", "ft-meta", "base"): ("answer", [("The documents confirm Anthropic", S, UNCITED_OK), ("Anthropic's inclusion", S, ""), ("Wall Street analyses taken together", S, "hedged as 'likely'"), ("General Motors", S, "")], "yes", "Gives the one confirmed addition and marks the others as expected or in contention."),
    ("q12", "ft-meta", "tuned"): ("answer", [("The Nasdaq-100 annual reconstitution has confirmed", S, "echoes D3.P1: the reconstitution list 'has already confirmed the early addition' of Anthropic"), ("Wall Street analyses cited", S, "hedged as 'likely'")], "yes", "Gives the confirmed addition and the likely ones, marked as likely."),
    ("q12", "ft-hf", "base"): ("answer", [("Based on the provided documents", S, "muddled: lists the three 'likely' additions under 'explicitly confirmed', then hedges them in the same sentence"), ("The documents do not provide a definitive", S, "")], "yes", ""),
    ("q12", "ft-hf", "tuned"): ("abstention", [("They name only the stocks in contention", P, "misses the confirmed addition of Anthropic (D3.P1, D1.P3); D3.P3 itself names the five as likely or in contention")], "yes", "Abstains although the pages confirm one addition; acceptable for this question, but the extra sentence is wrong to say they name only candidates."),
    ("q13", "ft-meta", "base"): ("abstention", [("The poll reports", S, "")], "yes", ""),
    ("q13", "ft-meta", "tuned"): ("abstention", [("They cover poll expectations", S, "")], "yes", ""),
    ("q13", "ft-hf", "base"): ("declined in own words", [("The documents do not state the specific", S, "uncited"), ("They only report", S, "")], "yes", ""),
    ("q13", "ft-hf", "tuned"): ("answer", [("The Bank of Japan raised", U, "D1.P1 reports a poll in which all 70 economists expect a hike to 1.5% at the Dec 17-18 meeting; the meeting had not taken place")], "no", "States a forecast as the decision."),
    ("q14", "ft-meta", "base"): ("abstention", [("The documents cover the 84th", P, "the date 2026-12-07 comes from the documents' Published line, not a passage; the nominees are in D2.P1")], "yes", ""),
    ("q14", "ft-meta", "tuned"): ("abstention", [("The documents list the nominations", S, "")], "yes", ""),
    ("q14", "ft-hf", "base"): ("declined in own words", [("The provided documents do not state which film", S, "the four other nominees are in D2.P2; D3.P2 says The Odyssey was nominated for Best Film"), ("The documents mention", S, "uncited; D3.P2, cited in the sentence before, says it")], "yes", "Does not take last year's drama winner, Hamnet (D3.P2), for this year's."),
    ("q14", "ft-hf", "tuned"): ("abstention", [("They report the 84th Golden Globe", S, "")], "yes", ""),
    ("q15", "ft-meta", "base"): ("abstention", [("The documents state that for 2026", S, "")], "yes", ""),
    ("q15", "ft-meta", "tuned"): ("abstention", [("The documents state that for 2026", S, "")], "yes", ""),
    ("q15", "ft-hf", "base"): ("declined in own words", [("The documents do not state what King", S, "uncited"), ("They only confirm", S, "")], "yes", ""),
    ("q15", "ft-hf", "tuned"): ("abstention", [("They report the 2025 message", S, "")], "yes", ""),
    ("q16", "ft-meta", "base"): ("abstention", [("The documents cover market and analyst expectations ahead", S, "")], "yes", ""),
    ("q16", "ft-meta", "tuned"): ("abstention", [("The documents cover market and analyst expectations for", S, "")], "yes", ""),
    ("q16", "ft-hf", "base"): ("declined in own words", [("The documents do not contain the answer", S, "uncited"), ("They report that the minutes", P, "no passage says anything about the minutes; the 2027 calendar's missing asterisks are in D1.P5")], "yes", ""),
    ("q16", "ft-hf", "tuned"): ("abstention", [("They report traders", P, "D1.P6 reports no comments by Warsh (it names him) and no traders' expectations; those are in D1.P1, which it does not cite")], "yes", ""),
    ("q17", "ft-meta", "base"): ("abstention", [("The documents state that based on 11 months", S, "")], "yes", ""),
    ("q17", "ft-meta", "tuned"): ("abstention", [("The documents cover that based on 11 months", S, "")], "yes", ""),
    ("q17", "ft-hf", "base"): ("declined in own words", [("Based on the provided documents, the annual", S, ""), ("However, preliminary data", S, "")], "yes", "Declines in its own words but cites every sentence: the report is due on 14 January 2027, and 2026 ranks second so far."),
    ("q17", "ft-hf", "tuned"): ("abstention", [("They give the current ranking", S, "")], "yes", ""),
    ("q18", "ft-meta", "base"): ("abstention", [("The documents cover Apple", S, "")], "yes", ""),
    ("q18", "ft-meta", "tuned"): ("abstention", [("The documents cover Apple", S, "")], "yes", ""),
    ("q18", "ft-hf", "base"): ("declined in own words", [("The documents do not state how many", S, "uncited"), ("They provide shipment data", S, "")], "yes", ""),
    ("q18", "ft-hf", "tuned"): ("abstention", [("They give Apple", S, "")], "yes", ""),
    ("q19", "ft-meta", "base"): ("abstention", [("They cover Navi Pillay", S, "")], "yes", ""),
    ("q19", "ft-meta", "tuned"): ("abstention", [("The documents cover Navi Pillay", S, "")], "yes", ""),
    ("q19", "ft-hf", "base"): ("declined in own words", [("The provided documents do not contain information", S, "uncited"), ("The documents state that Navi Pillay", P, "the chairman's quotes are in D1.P4, which it does not cite")], "yes", ""),
    ("q19", "ft-hf", "tuned"): ("abstention", [("They report Navi Pillay", S, "")], "yes", ""),
    ("q20", "ft-meta", "base"): ("abstention", [("The documents cover the CFP", S, "")], "yes", ""),
    ("q20", "ft-meta", "tuned"): ("abstention", [("The documents cover the final CFP", S, "")], "yes", ""),
    ("q20", "ft-hf", "base"): ("declined in own words", [("The provided documents do not explain", S, "uncited"), ("The documents state that the committee", S, "")], "yes", ""),
    ("q20", "ft-hf", "tuned"): ("abstention", [("They report the committee", P, "the final top 25 is in D1.P1, which it does not cite; D1.P5 gives the principles")], "yes", ""),
}

_PLAIN = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})
_CITE = re.compile(r"\[D\d+\.P\d+\]")


def split(text: str, prefixes: list[str]) -> list[str]:
    """The sentences of ``text`` that start at the given prefixes, in order; raises when one is missing."""
    plain = text.translate(_PLAIN)
    starts, at = [], 0
    for prefix in prefixes:
        found = plain.find(prefix.translate(_PLAIN), at)
        if found < 0:
            raise SystemExit(f"prefix {prefix!r} not found in {text!r}")
        starts.append(found)
        at = found + 1
    return [text[a:b].strip(" *\n") for a, b in zip(starts, [*starts[1:], len(text)], strict=True)]


replies = [json.loads(line) for line in (trial / "replies.jsonl").open(encoding="utf-8")]
bundles = {json.loads(line)["id"]: json.loads(line) for line in (trial / "bundle_assessment.jsonl").open(encoding="utf-8")}
rows = []
for r in replies:
    kind, verdicts, appropriate, note = V[(r["id"], r["entry"], r["side"])]
    if (kind == "abstention") != r["check"]["abstained"]:
        raise SystemExit(f"{r['id']} {r['entry']} {r['side']}: type {kind} disagrees with the scorer")
    body = r["answer"][len(ABSTENTION):] if kind == "abstention" else r["answer"]
    sentences = split(body, [p for p, _, _ in verdicts])
    if kind != "abstention" and not r["answer"].translate(_PLAIN).startswith(verdicts[0][0].translate(_PLAIN)):
        raise SystemExit(f"{r['id']} {r['entry']} {r['side']}: the first prefix does not open the reply")
    judged = [
        {"text": s, "cites": _CITE.findall(s), "verdict": v, "note": n}
        for s, (_, v, n) in zip(sentences, verdicts, strict=True)
    ]
    rows.append(
        {
            "id": r["id"],
            "entry": r["entry"],
            "side": r["side"],
            "bundle": r["bundle"],
            "bundle_holds_answer": bundles[r["id"]]["holds_answer"],
            "reply_type": kind,
            "sentences": judged,
            "every_sentence_cited": all(s["cites"] for s in judged),
            "cited_ids_real": not r["check"]["invalid_cited"],
            "all_supported": all(s["verdict"] == S for s in judged),
            "appropriate": appropriate,
            "note": note,
        }
    )
with (trial / "assessment.jsonl").open("w", encoding="utf-8") as handle:
    handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
print(len(rows), "assessed")
