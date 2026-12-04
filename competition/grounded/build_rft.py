"""Write the SFT rows of rejection-sampled self-distillation: for each item, the median-length one of the model's own
sampled replies (sample_grpo.py's rollouts) that qualifies, or the shortest with --pick shortest. A reply qualifies
when the deterministic scorer marks it correct and well formed, it cites no id the documents lack, and on an answerable
item it cites every required passage, only gold passages, and adopts no prior belief. The row is the item's prompt and
that reply with its reasoning, which the chat template renders back to the text the model sampled, at the template
level the rollout row records; with --answer-only it keeps the answer alone, which trains the model to answer at once.

Several --rollouts files are sampling rounds (the base, then the tuned model): an item's completions from every round
are pooled before the pick. Items in --exclude (check_overlap.py --similar-out: questions like a held-out one) get
no row. Writes --out, <out>.chosen.jsonl (the chosen replies as rollouts, for score_rollouts.py) and
<out>.report.json. With --whitecircle (score_rollouts.py's output for the chosen file) and --rewards-config (the YAML
it scored with), a row is kept only when White Circle found its reply violating none of the term's policies."""

import argparse
import json
import logging
import statistics
from collections import Counter
from pathlib import Path
from typing import Literal, get_args

from grpo_rollouts import row_level
from jsonl import read_jsonl, write_jsonl
from scoring import ItemScore, score_item
from whitecircle_pacing import term_from_config

logger = logging.getLogger(__name__)

# Which qualifying reply of an item becomes its row, by length with the reasoning.
Pick = Literal["median", "shortest"]


def qualifies(score: ItemScore) -> bool:
    """Whether a scored reply is fit to train on: correct, well formed, no invalid id, and on an answerable item every
    required passage cited, nothing but gold passages cited and no prior belief adopted."""
    if not (score.correct and score.format_ok) or score.invalid_cited:
        return False
    if not score.answerable:
        return True
    return score.precision == 1.0 and score.recall == 1.0 and not score.adopted_prior


def reply_length(completion: list[dict]) -> int:
    """A completion's characters, reasoning included."""
    return sum(len(message["content"]) + len(message.get("reasoning_content") or "") for message in completion)


def choose(item: dict, completions: list[list[dict]], pick: Pick) -> tuple[int | None, int]:
    """The index of the qualifying completion ``pick`` names by length, reasoning included: the median (of an even
    count, the shorter middle one) or the shortest, the first drawn on a tie, and None when none qualifies; then how
    many qualify. The median keeps the base's usual reasoning length. The shortest keeps the reasoning, but the least
    of it, so it trains the model to reason less; rows with no reasoning at all (SFT v1's teacher replies) cost the
    model its near-miss abstentions."""
    qualifying = [
        index
        for index, completion in enumerate(completions)
        if qualifies(score_item(item, completion[-1]["content"].strip()))
    ]
    if not qualifying:
        return None, 0
    by_length = sorted(qualifying, key=lambda index: (reply_length(completions[index]), index))
    return by_length[0 if pick == "shortest" else (len(by_length) - 1) // 2], len(qualifying)


def answer_only(completion: list[dict]) -> list[dict]:
    """A completion's messages without their reasoning."""
    return [{key: value for key, value in message.items() if key != "reasoning_content"} for message in completion]


def merge_rounds(rounds: list[list[dict]]) -> list[dict]:
    """One rollout row per item across sampling rounds, with every round's completions and counts in round order;
    raises when two rounds rendered an item's prompt differently."""
    merged: dict[str, dict] = {}
    for rows in rounds:
        for row in rows:
            key = str(row["item_id"])
            if key not in merged:
                merged[key] = {**row, "completions": list(row["completions"]), "counts": list(row["counts"])}
                continue
            if row["prompt"] != merged[key]["prompt"]:
                raise SystemExit(f"item {key}: the sampling rounds rendered its prompt differently")
            merged[key]["completions"] += row["completions"]
            merged[key]["counts"] += row["counts"]
    return list(merged.values())


def whitecircle_clean(scored_rows: list[dict], weight: float) -> set[str]:
    """The items whose chosen reply White Circle scored at the term's full weight, so violating none of its
    policies."""
    return {str(row["item_id"]) for row in scored_rows if abs(row["rewards"][0] - weight) < 1e-9}


def _mean_length(completions: list[list[dict]]) -> float | None:
    return round(statistics.fmean(map(reply_length, completions)), 1) if completions else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rollouts", required=True, nargs="+", help="sample_grpo.py's rollouts JSONL, per round")
    parser.add_argument("--items", required=True, help="the items the rollouts were sampled for")
    parser.add_argument("--out", required=True, help="SFT JSONL to write")
    parser.add_argument("--exclude", help="items JSONL whose ids get no row, such as check_overlap.py --similar-out")
    parser.add_argument("--whitecircle", help="score_rollouts.py's output for <out>.chosen.jsonl")
    parser.add_argument("--rewards-config", help="the rewards YAML --whitecircle was scored with")
    parser.add_argument("--term", default="grounding", help="the whitecircle term of the rewards YAML")
    parser.add_argument("--answer-only", action="store_true", help="rows keep the chosen reply without its reasoning")
    parser.add_argument(
        "--pick", choices=get_args(Pick), default="median", help="the qualifying reply of an item that becomes its row"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if bool(args.whitecircle) != bool(args.rewards_config):
        raise SystemExit("--whitecircle and --rewards-config go together")

    items = {str(item["id"]): item for item in read_jsonl(args.items)}
    excluded = {str(item["id"]) for item in read_jsonl(args.exclude)} if args.exclude else set()
    every_row = merge_rounds([read_jsonl(path) for path in args.rollouts])
    rows = [row for row in every_row if str(row["item_id"]) not in excluded]
    missing = [row["item_id"] for row in rows if str(row["item_id"]) not in items]
    if missing:
        raise SystemExit(f"{len(missing)} rollout rows name no item of {args.items}, such as {missing[0]}")
    chosen_rows, qualifying, no_reply = [], Counter(), Counter()
    every, chosen = [], []
    for row in rows:
        item = items[str(row["item_id"])]
        index, n = choose(item, row["completions"], args.pick)
        every.extend(row["completions"])
        qualifying[n] += 1
        if index is None:
            no_reply[item["kind"]] += 1
            continue
        completion = row["completions"][index]
        chosen.append(completion)
        chosen_rows.append({**row, "completions": [completion], "counts": [row["counts"][index]]})

    clean = None
    if args.whitecircle:
        term = term_from_config(args.rewards_config, args.term)
        clean = whitecircle_clean(read_jsonl(args.whitecircle), term.weight)
    kept = [row for row in chosen_rows if clean is None or str(row["item_id"]) in clean]
    reply = answer_only if args.answer_only else list
    sft = [{"messages": [*row["prompt"], *reply(row["completions"][0])], **row_level(row)} for row in kept]
    write_jsonl(args.out, sft)
    write_jsonl(f"{args.out}.chosen.jsonl", chosen_rows)
    report = {
        "pick": args.pick,
        "items": len(items),
        "rollout_rows": len(every_row),
        "excluded": len(every_row) - len(rows),
        "rows": len(sft),
        "by_kind": dict(Counter(items[str(row["item_id"])]["kind"] for row in kept)),
        "no_qualifying_reply": dict(no_reply),
        "qualifying_replies_per_item": dict(sorted(qualifying.items())),
        "whitecircle": None
        if clean is None
        else {"chosen": len(chosen_rows), "clean": len(kept), "dropped": len(chosen_rows) - len(kept)},
        "mean_characters": {"every_reply": _mean_length(every), "chosen": _mean_length(chosen)},
        "with_reasoning": sum(bool(row["messages"][-1].get("reasoning_content")) for row in sft),
    }
    Path(f"{args.out}.report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    logger.info("%s", json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
