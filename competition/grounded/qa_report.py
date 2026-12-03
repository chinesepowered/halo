"""Write the final data QA report: items per file and kind, drop rates per check of every verified split, the overlap
audit between train and every held-out file, the RL prompt pool against the SFT rows, the freshness numbers, and
spend per service. Exits non-zero when train overlaps a held-out file or an RL question is an SFT question.
"""

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

from check_overlap import OVERLAP_FAILURES, overlap_report
from jsonl import read_jsonl
from usage_report import summarize

logger = logging.getLogger(__name__)

QUESTION_MARK = "\n\nQuestion: "


def item_counts(path: str) -> dict:
    """Return an items file's size, kinds and unanswerable share."""
    items = read_jsonl(path)
    return {
        "items": len(items),
        "by_kind": dict(Counter(i["kind"] for i in items).most_common()),
        "unanswerable_share": round(sum(not i["answerable"] for i in items) / max(len(items), 1), 3),
    }


def verify_rates(data: Path) -> dict[str, dict]:
    """Return the outcome rates of every verify_items.py report in the data directory, by items file."""
    reports = {
        p.name.removesuffix(".report.json"): json.loads(p.read_text()) for p in data.glob("items_*.report.json")
    }
    return {name: r["outcome_rates"] for name, r in sorted(reports.items()) if "outcome_rates" in r}


def sft_questions(paths: list[str]) -> set[str]:
    """Return the questions of SFT rows, read from the end of each row's user turn."""
    questions = set()
    for path in paths:
        for row in read_jsonl(path):
            user = next(m["content"] for m in row["messages"] if m["role"] == "user")
            questions.add(user.rsplit(QUESTION_MARK, 1)[1].strip().lower())
    return questions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="holds the crawl/ outputs and the <items>.report.json files")
    parser.add_argument("--train", nargs="+", required=True, help="train items files")
    parser.add_argument("--heldout", nargs="+", required=True, help="eval and pilot items files")
    parser.add_argument("--rl", help="RL prompt pool items")
    parser.add_argument("--sft", nargs="*", default=[], help="SFT row files the RL pool must not repeat")
    parser.add_argument("--ledger", required=True, help="token usage ledger")
    parser.add_argument("--firecrawl-credits", type=int, help="Firecrawl credits used, from the account balance")
    parser.add_argument("--out", required=True, help="report JSON")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    data = Path(args.data_dir)
    train = [i for p in args.train for i in read_jsonl(p)]
    held = [i for p in args.heldout for i in read_jsonl(p)]
    overlap = overlap_report(train, held, jaccard=0.2, cosine=0.5)
    report = {
        "items": {Path(p).name: item_counts(p) for p in [*args.train, *args.heldout, *([args.rl] if args.rl else [])]},
        "drop_rates": {name: rates for name, rates in verify_rates(data).items() if "trial" not in name},
        "overlap": {k: len(overlap[k]) for k in OVERLAP_FAILURES}
        | {k: overlap[k] for k in ("train_documents", "heldout_documents", "max_tfidf_cosine")}
        | {"same_story_pairs": len(overlap["same_story_pairs"])},
    }
    if args.rl:
        asked = sft_questions(args.sft)
        repeats = [i["question"] for i in read_jsonl(args.rl) if i["question"].strip().lower() in asked]
        report["rl_vs_sft"] = {
            "sft_questions": len(asked),
            "rl_questions_in_sft": len(repeats),
            "examples": repeats[:5],
        }
    stale = json.loads((data / "stale_documents.json").read_text())
    crawl = {
        p: Counter(o.get("reason", "keep") for o in read_jsonl(data / "crawl" / f"scrapes_{p}.jsonl"))
        for p in ("eval", "train")
    }
    report["freshness"] = {
        "heldout_review": stale["counts"],
        "train_crawl_dropped_stale": crawl["train"]["stale_content"],
        "train_crawl_scraped": sum(crawl["train"].values()),
    }
    report["spend"] = {"firecrawl_credits": args.firecrawl_credits} | summarize(read_jsonl(args.ledger), {})
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    logger.info("overlap %s; rl_vs_sft %s", report["overlap"], report.get("rl_vs_sft", {}).get("rl_questions_in_sft"))
    if any(report["overlap"][k] for k in OVERLAP_FAILURES) or report.get("rl_vs_sft", {}).get("rl_questions_in_sft"):
        sys.exit(1)


if __name__ == "__main__":
    main()
