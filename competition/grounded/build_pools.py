"""Split the train items into the SFT pool and the offline-GRPO prompt pool before either stage samples. An item whose
question repeats an earlier one's (lowercased, every run of other characters one space) is dropped, so no question
reaches both pools. --rl-count items go to the RL pool in the splits' mix (build_rl_items.split_targets), each split
keeping its answerable share (grpo_rollouts.select_items); the SFT pool is every other item, in input order. Writes
--sft-out, --rl-out and <rl-out>.report.json."""

import argparse
import json
import logging
import random
import re
from collections import Counter
from pathlib import Path

from build_rl_items import split_targets
from build_sft import TRAIN_SPLITS
from grpo_rollouts import select_items
from jsonl import read_jsonl, write_jsonl

logger = logging.getLogger(__name__)

_NON_WORD_RE = re.compile(r"[\W_]+")


def question_key(question: str) -> str:
    """A question's identity for finding repeats: lowercased, every run of non-word characters one space."""
    return _NON_WORD_RE.sub(" ", question.lower()).strip()


def drop_repeated_questions(items: list[dict]) -> tuple[list[dict], int]:
    """The items in order without any whose question repeats an earlier item's, and how many that dropped."""
    seen: set[str] = set()
    kept = []
    for item in items:
        key = question_key(item["question"])
        if key not in seen:
            seen.add(key)
            kept.append(item)
    return kept, len(items) - len(kept)


def split_pools(items: list[dict], rl_count: int, seed: int) -> tuple[list[dict], list[dict]]:
    """(sft_pool, rl_pool): ``rl_count`` items drawn for RL in the splits' mix of ``items``, each split keeping its
    answerable share, and the rest in input order; raises when ``items`` hold fewer than ``rl_count``."""
    if rl_count > len(items):
        raise ValueError(f"asked for {rl_count} RL items from {len(items)}")
    splits = Counter(item["split"] for item in items)
    shares = {split: n / len(items) for split, n in splits.items()}
    targets = split_targets(rl_count, shares, dict(splits))
    rl_pool = [
        item
        for split, n in targets.items()
        if n
        for item in select_items([item for item in items if item["split"] == split], n, seed)
    ]
    random.Random(seed).shuffle(rl_pool)
    chosen = {str(item["id"]) for item in rl_pool}
    return [item for item in items if str(item["id"]) not in chosen], rl_pool


def mix(pool: list[dict]) -> dict:
    """A pool's size, splits, kinds and answerable share, for the report."""
    return {
        "items": len(pool),
        "by_split": dict(Counter(item["split"] for item in pool)),
        "by_kind": dict(Counter(item["kind"] for item in pool)),
        "answerable_share": round(sum(item["answerable"] for item in pool) / len(pool), 3) if pool else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", nargs="+", required=True, help="train items JSONL files (standard and hard)")
    parser.add_argument("--rl-count", type=int, default=900, help="items held out for offline GRPO")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sft-out", required=True, help="SFT pool JSONL to write")
    parser.add_argument("--rl-out", required=True, help="RL prompt pool JSONL to write")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    items = [item for path in args.items for item in read_jsonl(path)]
    splits = Counter(item["split"] for item in items)
    if not items or not set(splits) <= TRAIN_SPLITS:
        raise SystemExit(f"the pools come from train items only; {args.items} hold {dict(splits)}")
    repeated_ids = [item_id for item_id, n in Counter(str(item["id"]) for item in items).items() if n > 1]
    if repeated_ids:
        raise SystemExit(f"{len(repeated_ids)} item ids repeat in {args.items}, such as {repeated_ids[0]}")
    unique, dropped = drop_repeated_questions(items)
    sft_pool, rl_pool = split_pools(unique, args.rl_count, args.seed)
    write_jsonl(args.sft_out, sft_pool)
    write_jsonl(args.rl_out, rl_pool)
    report = {
        "items": len(items),
        "repeated_questions_dropped": dropped,
        "seed": args.seed,
        "sft": mix(sft_pool),
        "rl": mix(rl_pool),
    }
    Path(f"{args.rl_out}.report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    logger.info("%s", json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
