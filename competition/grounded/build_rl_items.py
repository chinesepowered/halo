"""Write the offline-GRPO prompt pool: train items SFT never trained on. An item qualifies when its question appears in
no row of --sft and its bundle comes after the SFT batches (--min-bundle per split). The pool keeps the SFT rows' mix
of splits (standard and hard), each split its answerable share (grpo_rollouts.select_items); a split that runs short
gives its place to the others. Writes --out and <out>.report.json; re-run it as more items land to fill the pool."""

import argparse
import json
import logging
import random
import re
from collections import Counter
from pathlib import Path

from build_sft import TRAIN_SPLITS
from grpo_rollouts import select_items
from jsonl import read_jsonl, write_jsonl

logger = logging.getLogger(__name__)

QUESTION_MARK = "\n\nQuestion: "
_BUNDLE_NUMBER_RE = re.compile(r"(\d+)$")


def sft_questions(rows: list[dict]) -> Counter:
    """The questions the SFT rows ask: the text after the user message's last question marker."""
    return Counter(
        message["content"].rpartition(QUESTION_MARK)[2]
        for row in rows
        for message in row["messages"]
        if message["role"] == "user"
    )


def bundle_number(item: dict) -> int:
    return int(_BUNDLE_NUMBER_RE.search(item["bundle_id"]).group(1))


def split_targets(count: int, shares: dict[str, float], available: dict[str, int]) -> dict[str, int]:
    """Items per split: ``count`` in the ``shares`` mix, each split capped at what it has, a shortfall moved to the
    splits with room, largest share first."""
    targets = {split: min(available.get(split, 0), round(count * share)) for split, share in shares.items()}
    for split in sorted(shares, key=shares.get, reverse=True):
        targets[split] += min(count - sum(targets.values()), available.get(split, 0) - targets[split])
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", nargs="+", required=True, help="train items JSONL files (standard and hard)")
    parser.add_argument("--sft", required=True, help="the SFT rows the model trained on (messages)")
    parser.add_argument(
        "--min-bundle",
        nargs="*",
        default=[],
        help="split=number: keep only bundles numbered at least this, such as train=163 hard_train=126",
    )
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="prompt pool JSONL to write")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    items = [item for path in args.items for item in read_jsonl(path)]
    splits = Counter(item["split"] for item in items)
    if not items or not set(splits) <= TRAIN_SPLITS:
        raise SystemExit(f"the pool comes from train items only; {args.items} hold {dict(splits)}")
    minimum = {split: int(number) for split, number in (spec.split("=") for spec in args.min_bundle)}
    asked = sft_questions(read_jsonl(args.sft))
    trained = Counter(item["split"] for item in items if item["question"] in asked)
    if not trained:
        raise SystemExit(f"no item's question appears in {args.sft}: nothing tells the SFT mix")
    eligible = [
        item
        for item in items
        if item["question"] not in asked and bundle_number(item) >= minimum.get(item["split"], 0)
    ]
    by_split = {split: [item for item in eligible if item["split"] == split] for split in trained}
    shares = {split: trained[split] / sum(trained.values()) for split in trained}
    targets = split_targets(args.count, shares, {split: len(pool) for split, pool in by_split.items()})
    pool = [item for split, n in targets.items() if n for item in select_items(by_split[split], n, args.seed)]
    random.Random(args.seed).shuffle(pool)
    write_jsonl(args.out, pool)
    report = {
        "items": len(pool),
        "asked": args.count,
        "sft_mix": {split: round(share, 3) for split, share in shares.items()},
        "eligible": {split: len(items_) for split, items_ in by_split.items()},
        "by_split": dict(Counter(item["split"] for item in pool)),
        "by_kind": dict(Counter(item["kind"] for item in pool)),
        "answerable_share": round(sum(item["answerable"] for item in pool) / len(pool), 3) if pool else None,
        "sft_questions_matched": sum(trained.values()),
        "sft_rows": sum(asked.values()),
        "min_bundle": minimum,
    }
    Path(f"{args.out}.report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    logger.info("%s", json.dumps(report, indent=1))
    if len(pool) < args.count:
        logger.warning("%d of %d items: re-run once more train items land", len(pool), args.count)


if __name__ == "__main__":
    main()
