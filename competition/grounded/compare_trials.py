"""Compare teacher trials run on the same bundles: per trial (a --tag of make_items.py and verify_items.py), the
items the teacher wrote, the share that passed every check per question kind, the drop reasons, the lengths of
questions, gold answers and replies, and the teacher's calls, tokens and seconds per bundle from the usage ledger.
Writes a JSON report and logs one table row per trial.
"""

import argparse
import json
import logging
import statistics
from collections import Counter
from pathlib import Path

from jsonl import read_jsonl

logger = logging.getLogger(__name__)

KINDS = ("single", "multi", "unanswerable")


def summarize_trial(data: Path, split: str, tag: str, ledger: list[dict]) -> dict:
    """Return one trial's counts, keep rates, drop reasons, lengths and teacher usage."""
    raw = read_jsonl(data / f"raw_items_{split}{tag}.jsonl")
    checked = read_jsonl(data / f"items_{split}{tag}.checked.jsonl")
    if not raw or not checked:
        raise SystemExit(f"trial {tag}: raw or checked items are missing under {data}")
    teacher = raw[0]["teacher"]
    items = [item for record in checked for item in record["items"]]
    outcome = [item["check"] or item.get("verdict", "unverified") for item in items]
    kept = [item for item, reason in zip(items, outcome, strict=True) if reason is None]
    generated_by_kind = Counter(item.get("kind") for item in items)
    kept_by_kind = Counter(item["kind"] for item in kept)
    calls = [r for r in ledger if r["model"] == teacher and r["purpose"] == f"generate:{split}"]
    bundles = len({r["bundle_id"] for r in raw})

    def mean_words(values: list[str]) -> float:
        return round(statistics.mean(len(v.split()) for v in values), 1) if values else 0.0

    return {
        "tag": tag,
        "service": raw[0]["service"],
        "teacher": teacher,
        "bundles": bundles,
        "bundles_without_items": sum(1 for r in raw if r.get("error")),
        "items": len(items),
        "kept": len(kept),
        "keep_rate": round(len(kept) / max(len(items), 1), 3),
        "keep_rate_by_kind": {k: round(kept_by_kind[k] / max(generated_by_kind[k], 1), 3) for k in KINDS},
        "drop_reasons": dict(Counter(r for r in outcome if r is not None).most_common()),
        "mean_words": {
            "question": mean_words([i["question"] for i in kept]),
            "gold_answer": mean_words([i["gold_answer"] for i in kept if i["kind"] != "unanswerable"]),
            "reply": mean_words([i["reference_reply"] for i in kept]),
        },
        "teacher_calls_per_bundle": round(len(calls) / max(bundles, 1), 2),
        "prompt_tokens_per_bundle": round(sum(r["prompt_tokens"] for r in calls) / max(bundles, 1)),
        "completion_tokens_per_bundle": round(sum(r["completion_tokens"] for r in calls) / max(bundles, 1)),
        "reasoning_tokens_per_bundle": round(sum(r.get("reasoning_tokens", 0) for r in calls) / max(bundles, 1)),
        "seconds_per_call": round(statistics.mean(r["seconds"] for r in calls), 1) if calls else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--split", default="pilot")
    parser.add_argument("--tags", nargs="+", required=True, help="the trials' tags, such as _trial-A _trial-B")
    parser.add_argument("--ledger", required=True, help="usage ledger the trials wrote to")
    parser.add_argument("--out", required=True, help="comparison report JSON")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ledger = read_jsonl(args.ledger)
    rows = [summarize_trial(Path(args.data_dir), args.split, tag, ledger) for tag in args.tags]
    Path(args.out).write_text(json.dumps(rows, indent=1) + "\n")
    header = (
        f"{'trial':<12}{'teacher':<38}{'kept':>10}{'single':>8}{'multi':>7}{'unans':>7}{'calls/b':>9}{'out tok/b':>10}"
    )
    logger.info(header)
    for row in rows:
        by_kind = row["keep_rate_by_kind"]
        logger.info(
            "%-12s%-38s%5d/%-4d%8.2f%7.2f%7.2f%9.2f%10d",
            row["tag"],
            row["teacher"][:37],
            row["kept"],
            row["items"],
            by_kind["single"],
            by_kind["multi"],
            by_kind["unanswerable"],
            row["teacher_calls_per_bundle"],
            row["completion_tokens_per_bundle"],
        )


if __name__ == "__main__":
    main()
