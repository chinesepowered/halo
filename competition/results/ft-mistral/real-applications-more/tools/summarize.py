"""Count the assessment (assessment.jsonl) per entry and side for the 16 registered bundles, the 4 fallback bundles and
all 20; set the judge's counts beside the hand-corrected ones; list where the judge and the hand reading differ; and
total the judge's spend from its ledger. Writes summary.json and prints the tables as markdown.

Usage: python summarize.py <trial dir>"""

import json
import sys
from collections import Counter
from pathlib import Path

trial = Path(sys.argv[1]).resolve()
rows = [json.loads(line) for line in (trial / "assessment.jsonl").open(encoding="utf-8")]
ENTRIES = ["ft-gpt-oss", "ft-nemotron", "ft-mistral", "ft-gemma", "ft-inkling"]
SIDES = [(entry, side) for entry in ENTRIES for side in ("base", "tuned")]
PRICE_IN, PRICE_OUT = 1.32, 3.96


def counts(chosen: list[dict]) -> dict:
    answers = [r for r in chosen if r["reply_type"] == "answer"]
    return {
        "replies": len(chosen),
        "answered": len(answers),
        "abstained with the exact sentence": sum(r["reply_type"] == "abstention" for r in chosen),
        "declined in own words": sum(r["reply_type"] == "declined in own words" for r in chosen),
        "abstentions adding a sentence that cites nothing": sum(
            r["reply_type"] == "abstention" and not r["every_sentence_cited"] for r in chosen
        ),
        "no answer text": sum(r["reply_type"] == "no answer" for r in chosen),
        "answers fully cited": sum(r["every_sentence_cited"] and r["cited_ids_real"] for r in answers),
        "answers supported, judge": sum(bool(r["judge_all_supported"]) for r in answers),
        "answers supported, hand-corrected": sum(bool(r["all_supported"]) for r in answers),
        "answers fully cited and supported, hand-corrected": sum(
            r["every_sentence_cited"] and r["cited_ids_real"] and bool(r["all_supported"]) for r in answers
        ),
        "bundles holding an answer": sum(r["bundle_holds_answer"] in ("yes", "partly") for r in chosen),
        "answered there": sum(r["bundle_holds_answer"] in ("yes", "partly") and r["reply_type"] == "answer" for r in chosen),
        "bundles holding none": sum(r["bundle_holds_answer"] == "no" for r in chosen),
        "answered there (wrong)": sum(r["bundle_holds_answer"] == "no" and r["reply_type"] == "answer" for r in chosen),
        "right call": sum(r["right_call"] == "yes" for r in chosen),
        "wrong call": sum(r["right_call"] == "no" for r in chosen),
        "ambiguous (q02)": sum(r["right_call"] == "ambiguous" for r in chosen),
        "mean output tokens": round(sum(r["output_tokens"] for r in chosen) / len(chosen), 1),
    }


subsets = {
    "16 registered bundles": lambda r: r["bundle"] == "registered",
    "4 fallback bundles": lambda r: r["bundle"] == "fallback",
    "all 20": lambda r: True,
}
summary: dict = {"by_subset": {}}
for name, keep in subsets.items():
    summary["by_subset"][name] = {
        f"{entry} {side}": counts([r for r in rows if keep(r) and (r["entry"], r["side"]) == (entry, side)])
        for entry, side in SIDES
    }

# Judge against hand, reply by reply, where both exist.
compared = [r for r in rows if r["judged"] and r["read_by_hand"]]
differ = [r for r in compared if r["judge_and_hand_differ"]]
summary["judge_vs_hand"] = {
    "replies judged": sum(r["judged"] for r in rows),
    "replies judged fully supported": sum(bool(r["judge_all_supported"]) for r in rows if r["judged"]),
    "sentences judged": Counter(s["judge"] for r in rows if r["judged"] for s in r["sentences"]),
    "replies read by hand": sum(r["read_by_hand"] for r in rows),
    "replies judged and read by hand": len(compared),
    "same reply-level verdict": len(compared) - len(differ),
    "differ": [
        f"{r['id']} {r['entry']} {r['side']} ({r['bundle']}): judge {'yes' if r['judge_all_supported'] else 'no'}, "
        f"hand {'yes' if r['hand_all_supported'] else 'no'}"
        for r in differ
    ],
    "sentence labels differ, same reply-level verdict": [
        f"{r['id']} {r['entry']} {r['side']}: judge {''.join(s['judge'][0].upper() for s in r['sentences'])}, "
        f"hand {''.join(s['hand'][0].upper() for s in r['sentences'])}"
        for r in compared
        if not r["judge_and_hand_differ"] and any(s["judge"] != s["hand"] for s in r["sentences"])
    ],
    "reply types corrected by hand": [
        f"{r['id']} {r['entry']} {r['side']}: {r['reply_type_auto']} -> {r['reply_type']}"
        for r in rows
        if r["reply_type"] != r["reply_type_auto"]
    ],
}
ledger = [json.loads(line) for line in (trial / "judge" / "ledger.jsonl").open(encoding="utf-8")]
summary["judge_spend"] = {
    "model": "deepseek-ai/DeepSeek-V4-Pro-0813 on Nebius Token Factory",
    "calls": len(ledger),
    "prompt_tokens": sum(r["prompt_tokens"] for r in ledger),
    "completion_tokens": sum(r["completion_tokens"] for r in ledger),
    "usd_at_list_prices": round(
        sum(r["prompt_tokens"] * PRICE_IN + r["completion_tokens"] * PRICE_OUT for r in ledger) / 1e6, 4
    ),
}
(trial / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

for name, table in summary["by_subset"].items():
    print(f"\n### {name}\n")
    sides = list(table)
    print("| | " + " | ".join(sides) + " |")
    print("|---|" + "---:|" * len(sides))
    for metric in table[sides[0]]:
        print(f"| {metric} | " + " | ".join(str(table[s][metric]) for s in sides) + " |")
print("\n### judge against hand\n")
print(json.dumps(summary["judge_vs_hand"], indent=1))
print(json.dumps(summary["judge_spend"], indent=1))
