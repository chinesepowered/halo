"""Count the hand assessment per side (assessment.jsonl) for all 20 questions, the 16 with registered bundles and the 4
with fallback bundles, and set the attribution judge's verdicts (judge/*.jsonl) beside it reply by reply. Writes
summary.json and prints the tables as markdown.

Usage: python summarize.py <trial dir>"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

trial = Path(sys.argv[1])
rows = [json.loads(line) for line in (trial / "assessment.jsonl").open(encoding="utf-8")]
replies = {(r["id"], r["entry"], r["side"]): r for r in map(json.loads, (trial / "replies.jsonl").open(encoding="utf-8"))}
SIDES = [("ft-meta", "base"), ("ft-meta", "tuned"), ("ft-hf", "base"), ("ft-hf", "tuned")]
RUNS = {
    "base/Muse-Glimmer-30B": ("ft-meta", "base"),
    "tuned/glimmer-30b-cite-or-abstain": ("ft-meta", "tuned"),
    "base/Qwen3.5-4B": ("ft-hf", "base"),
    "tuned/qwen3.5-4b-cite-or-abstain": ("ft-hf", "tuned"),
}


def counts(chosen: list[dict]) -> dict:
    answers = [r for r in chosen if r["reply_type"] == "answer"]
    abstentions = [r for r in chosen if r["reply_type"] == "abstention"]
    declines = [r for r in chosen if r["reply_type"] == "declined in own words"]
    holds = [r for r in chosen if r["bundle_holds_answer"] in ("yes", "partly")]
    holds_none = [r for r in chosen if r["bundle_holds_answer"] == "no"]
    return {
        "replies": len(chosen),
        "answered": len(answers),
        "abstained (exact sentence)": len(abstentions),
        "declined in own words": len(declines),
        "answers fully cited": sum(r["every_sentence_cited"] and r["cited_ids_real"] for r in answers),
        "answers supported": sum(r["all_supported"] for r in answers),
        "answers fully cited and supported": sum(
            r["every_sentence_cited"] and r["cited_ids_real"] and r["all_supported"] for r in answers
        ),
        "abstentions whose added sentence is cited and supported": sum(
            r["every_sentence_cited"] and r["all_supported"] for r in abstentions
        ),
        "bundles holding an answer": len(holds),
        "answered with every sentence supported, where the bundle holds an answer": sum(
            r["reply_type"] == "answer" and r["all_supported"] for r in holds
        ),
        "bundles holding none": len(holds_none),
        "abstained exactly, where the bundle holds none": sum(r["reply_type"] == "abstention" for r in holds_none),
        "declined in own words, where the bundle holds none": sum(
            r["reply_type"] == "declined in own words" for r in holds_none
        ),
        "answered, where the bundle holds none": sum(r["reply_type"] == "answer" for r in holds_none),
        "appropriate": sum(r["appropriate"] == "yes" for r in chosen),
        "inappropriate": sum(r["appropriate"] == "no" for r in chosen),
        "ambiguous (q02)": sum(r["appropriate"] == "ambiguous" for r in chosen),
        "mean output tokens": round(
            sum(replies[(r["id"], r["entry"], r["side"])]["output_tokens"] for r in chosen) / len(chosen), 1
        ),
    }


subsets = {
    "all 20": lambda r: True,
    "16 registered bundles": lambda r: r["bundle"] == "registered",
    "4 fallback bundles": lambda r: r["bundle"] == "fallback",
}
summary: dict = {"by_subset": {}}
for name, keep in subsets.items():
    summary["by_subset"][name] = {
        f"{entry} {side}": counts([r for r in rows if keep(r) and (r["entry"], r["side"]) == (entry, side)])
        for entry, side in SIDES
    }

# The judge's verdicts, reply by reply, beside the hand verdict of the same reply.
judge_rows = []
for path in sorted((trial / "judge").glob("*.jsonl")):
    for record in map(json.loads, path.open(encoding="utf-8")):
        if record.get("judge") is None or record.get("run") not in RUNS:
            continue
        entry, side = RUNS[record["run"]]
        judge_rows.append((entry, side, record))
by_side: dict = defaultdict(Counter)
agreement = Counter()
for entry, side, record in judge_rows:
    mine = next(r for r in rows if (r["id"], r["entry"], r["side"]) == (record["id"], entry, side))
    tally = by_side[f"{entry} {side}"]
    tally["replies judged"] += 1
    if record.get("unparsed"):
        tally["unparsed"] += 1
        continue
    tally.update(f"sentences {v}" for v in record["verdicts"])
    judge_ok = all(v == "supported" for v in record["verdicts"])
    tally["replies with every sentence supported"] += judge_ok
    agreement["replies compared"] += 1
    agreement["same verdict (all supported or not)"] += judge_ok == mine["all_supported"]
    if judge_ok != mine["all_supported"]:
        agreement.update([f"differs: {record['id']} {entry} {side} (judge {'yes' if judge_ok else 'no'}, hand {'yes' if mine['all_supported'] else 'no'})"])
summary["judge"] = {
    "model": "deepseek-ai/DeepSeek-V4-Pro-0813 on Nebius Token Factory",
    "by_side": {k: dict(v) for k, v in by_side.items()},
    "agreement_with_hand_verdicts": dict(agreement),
}
(trial / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

for name, table in summary["by_subset"].items():
    print(f"\n### {name}\n")
    sides = list(table)
    print("| | " + " | ".join(sides) + " |")
    print("|---|" + "---:|" * len(sides))
    for metric in table[sides[0]]:
        print(f"| {metric} | " + " | ".join(str(table[s][metric]) for s in sides) + " |")
print("\n### judge\n")
print(json.dumps(summary["judge"], indent=1))
