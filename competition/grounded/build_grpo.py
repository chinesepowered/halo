"""Write the offline-GRPO rows from sampled rollouts. A completion's reward is CORRECTNESS_WEIGHT times the
correctness term (grpo_rewards.correctness) plus the White Circle reward `score_offline_grpo.py` wrote for it with
grpo-rewards-whitecircle.yaml; a completion White Circle could not score is left out, as Halo's scorer leaves it out.
Each distinct completion counts as often as it was drawn. A group keeps the --keep completions whose rewards vary
most, is dropped when their spread is under --min-spread, and the --max-groups widest spreads are kept. Several
--rollouts files, runs of one model on the same items, pool each item's samples into one group. --cap ROLE=N keeps N
of the kept groups of a role (group_role), drawn at random, so the groups that push toward abstaining can be bounded
while every group that pushes against it trains.

Without --scored every White Circle reward is 0: a dry run that calls nothing and shows how many groups the
correctness term alone separates, and how many White Circle checks the scoring would send.
Writes --out (prompt, completions, rewards: the rows Halo's offline GRPO reads), <out>.groups.jsonl (every group's
item, rewards and their parts, and why it was dropped) and <out>.report.json."""

import argparse
import json
import logging
import random
import statistics
from collections import Counter
from pathlib import Path

import yaml
from build_sft import TRAIN_SPLITS
from grpo_rewards import CORRECTNESS_WEIGHT, correctness, max_variance_subset, reply_answer
from grpo_rollouts import completion_key, merge_rollouts, row_level
from jsonl import read_jsonl, write_jsonl
from prompts import ABSTENTION

logger = logging.getLogger(__name__)

# The roles group_role names, in the order --cap draws them.
GROUP_ROLES = ("trap", "bridge", "answer", "form", "guard")


def whitecircle_rewards(scored_rows: list[dict]) -> dict[str, dict[str, float]]:
    """Per item id, each scored completion's White Circle reward (the `rewards` the scorer wrote, by completion), over
    every row the scorer wrote for the item."""
    rewards: dict[str, dict[str, float]] = {}
    for row in scored_rows:
        pairs = zip(row["completions"], row["rewards"], strict=True)
        rewards.setdefault(str(row["item_id"]), {}).update(
            {completion_key(completion): reward for completion, reward in pairs}
        )
    return rewards


def build_group(item: dict, rollout: dict, wc_rewards: dict[str, float] | None) -> dict:
    """One group's candidates, each drawn completion as often as it was drawn, with its correctness, White Circle and
    total reward; ``wc_rewards`` None prices every White Circle reward at 0."""
    candidates = []
    unscored = 0
    for completion, count in zip(rollout["completions"], rollout["counts"], strict=True):
        key = completion_key(completion)
        if wc_rewards is not None and key not in wc_rewards:
            unscored += count
            continue
        whitecircle = wc_rewards[key] if wc_rewards is not None else 0.0
        term = correctness(item, reply_answer(completion))
        candidate = {"completion": completion, "correctness": term, "whitecircle": whitecircle}
        candidate["reward"] = round(CORRECTNESS_WEIGHT * term + whitecircle, 6)
        candidates.extend([candidate] * count)
    return {"item": item, "rollout": rollout, "candidates": candidates, "unscored": unscored}


def select_groups(groups: list[dict], keep: int, min_spread: float, max_groups: int | None, seed: int) -> None:
    """Mark each group's kept candidates and its fate in place: ``kept``, or why it was dropped."""
    for group in groups:
        rewards = [candidate["reward"] for candidate in group["candidates"]]
        group["chosen"] = max_variance_subset(rewards, keep)
        chosen = [rewards[index] for index in group["chosen"]]
        # Rewards carry six decimals, so the spread does too: 0.95 - 0.9 is 0.05, not 0.0499999.
        spread = round(max(chosen) - min(chosen), 6) if chosen else 0.0
        group["spread"] = spread
        if len(group["chosen"]) < 2:
            group["fate"] = "fewer_than_two"
        elif spread == 0:
            group["fate"] = "all_alike"
        elif spread < min_spread:
            group["fate"] = "below_min_spread"
        else:
            group["fate"] = "kept"
    if max_groups is None:
        return
    survivors = [group for group in groups if group["fate"] == "kept"]
    random.Random(seed).shuffle(survivors)
    survivors.sort(key=lambda group: group["spread"], reverse=True)
    for group in survivors[max_groups:]:
        group["fate"] = "over_max_groups"


def group_role(group: dict) -> str:
    """What a group's chosen completions teach about abstaining: on an answerable item, "guard" when one of them
    abstains (the only groups that push against abstaining), else "bridge" on a bridge item and "answer" on any other;
    on an unanswerable item, "trap" when one of them answers, else "form" (abstentions that differ in form alone)."""
    abstains = [
        (reply_answer(group["candidates"][index]["completion"]) or "").startswith(ABSTENTION)
        for index in group["chosen"]
    ]
    if group["item"]["answerable"]:
        return "guard" if any(abstains) else "bridge" if group["item"].get("kind") == "bridge" else "answer"
    return "form" if all(abstains) else "trap"


def cap_roles(groups: list[dict], caps: dict[str, int], seed: int) -> None:
    """Keep at most ``caps[role]`` of the kept groups of each capped role, drawn at random with ``seed`` role by role
    in GROUP_ROLES order, and mark the rest ``over_role_cap`` in place; a role without a cap keeps all its groups."""
    rng = random.Random(seed)
    kept = [group for group in groups if group["fate"] == "kept"]
    for role in GROUP_ROLES:
        if role not in caps:
            continue
        pool = [group for group in kept if group_role(group) == role]
        rng.shuffle(pool)
        for group in pool[caps[role] :]:
            group["fate"] = "over_role_cap"


def role_cap(text: str) -> tuple[str, int]:
    """``role=N`` as a --cap entry; raises on a role group_role never names or a negative count."""
    role, _, count = text.partition("=")
    if role not in GROUP_ROLES or not count.isdigit():
        raise argparse.ArgumentTypeError(f"{text!r} is not role=N with a role of {GROUP_ROLES} and N >= 0")
    return role, int(count)


def training_row(group: dict) -> dict:
    """The offline-GRPO row of a kept group: its prompt, chosen completions and their rewards, and the template level
    its prompt rendered at where there is one."""
    chosen = [group["candidates"][index] for index in group["chosen"]]
    return {
        "prompt": group["rollout"]["prompt"],
        "completions": [candidate["completion"] for candidate in chosen],
        "rewards": [candidate["reward"] for candidate in chosen],
        **row_level(group["rollout"]),
    }


def group_record(group: dict) -> dict:
    """What the groups file keeps of a group: no prompt, every candidate's answer and reward parts."""
    item = group["item"]
    return {
        "item_id": item["id"],
        "kind": item.get("kind"),
        "answerable": item["answerable"],
        "fate": group["fate"],
        "role": group_role(group),
        "spread": group["spread"],
        "chosen": group["chosen"],
        "unscored": group["unscored"],
        "candidates": [
            {key: candidate[key] for key in ("correctness", "whitecircle", "reward")}
            | {"answer": reply_answer(candidate["completion"])}
            for candidate in group["candidates"]
        ],
    }


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def summarize(groups: list[dict], rollouts: list[dict], scored: bool, whitecircle_weight: float | None) -> dict:
    """The report: groups by fate and kind, training rows, White Circle checks a scoring sends (one per distinct
    completion), mean correctness by kind, and with scores the mean White Circle score and flagged share."""
    kept = [group for group in groups if group["fate"] == "kept"]
    candidates = [candidate for group in groups for candidate in group["candidates"]]
    report = {
        "whitecircle_scored": scored,
        "rollout_rows": len(rollouts),
        "whitecircle_checks": sum(len(row["completions"]) for row in rollouts),
        "groups": len(groups),
        "fates": dict(Counter(group["fate"] for group in groups)),
        "kept_groups_by_kind": dict(Counter(group["item"].get("kind") for group in kept)),
        "kept_groups_by_role": dict(Counter(group_role(group) for group in kept)),
        "training_rows": sum(len(group["chosen"]) for group in kept),
        "unscored_samples": sum(group["unscored"] for group in groups),
        "correctness_mean_by_kind": {
            kind: _mean([c["correctness"] for g in groups if g["item"].get("kind") == kind for c in g["candidates"]])
            for kind in sorted({str(group["item"].get("kind")) for group in groups})
        },
        "kept_spread": {
            "mean": _mean([g["spread"] for g in kept]),
            "min": min((g["spread"] for g in kept), default=None),
        },
    }
    if scored and whitecircle_weight:
        scores = [candidate["whitecircle"] / whitecircle_weight for candidate in candidates]
        report["whitecircle_score_mean"] = _mean(scores)
        report["whitecircle_flagged_share"] = _mean([float(score < 1.0) for score in scores])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", required=True, help="the items the rollouts answer (gold labels)")
    parser.add_argument(
        "--rollouts", required=True, nargs="+", help="sample_grpo.py's rollouts JSONL, one file per sampling run"
    )
    parser.add_argument(
        "--scored", nargs="+", help="score_offline_grpo.py's output for each --rollouts file; omit for the dry run"
    )
    parser.add_argument(
        "--rewards-config",
        help="the filled rewards YAML --scored was written with, for the report's White Circle score",
    )
    parser.add_argument("--out", required=True, help="offline-GRPO rows JSONL to write")
    parser.add_argument("--keep", type=int, default=4, help="completions per group to train on")
    parser.add_argument("--min-spread", type=float, default=0.05, help="drop a group whose kept rewards span less")
    parser.add_argument("--max-groups", type=int, default=500, help="keep at most this many groups, widest first")
    parser.add_argument(
        "--cap",
        type=role_cap,
        action="append",
        default=[],
        help=f"role=N: keep at most N kept groups of that role, drawn at random (roles: {', '.join(GROUP_ROLES)})",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    items = {str(item["id"]): item for item in read_jsonl(args.items)}
    rollouts = merge_rollouts([read_jsonl(path) for path in args.rollouts])
    if not items or not rollouts:
        raise SystemExit(f"{args.items if not items else ' '.join(args.rollouts)} holds no rows")
    splits = Counter(item.get("split") for item in items.values())
    if not set(splits) <= TRAIN_SPLITS:
        raise SystemExit(f"GRPO rows come from train items only; {args.items} holds {dict(splits)}")
    missing = [row["item_id"] for row in rollouts if str(row["item_id"]) not in items]
    if missing:
        raise SystemExit(f"{len(missing)} rollouts answer items {args.items} lacks, e.g. {missing[:3]}")
    scored = whitecircle_rewards([row for path in args.scored for row in read_jsonl(path)]) if args.scored else None
    if scored == {}:
        raise SystemExit(f"{' '.join(args.scored)} holds no scored rows")
    groups = [
        build_group(items[str(row["item_id"])], row, None if scored is None else scored.get(str(row["item_id"]), {}))
        for row in rollouts
    ]
    select_groups(groups, args.keep, args.min_spread, args.max_groups, args.seed)
    cap_roles(groups, dict(args.cap), args.seed)
    kept = [group for group in groups if group["fate"] == "kept"]
    if not kept:
        raise SystemExit("no group's kept completions differ in reward: nothing to train on")
    random.Random(args.seed).shuffle(kept)
    write_jsonl(args.out, [training_row(group) for group in kept])
    write_jsonl(f"{args.out}.groups.jsonl", [group_record(group) for group in groups])

    weight = None
    if args.rewards_config:
        terms = yaml.safe_load(Path(args.rewards_config).read_text(encoding="utf-8"))["rewards"]
        weight = sum(term.get("weight", 1.0) for term in terms)
    report = summarize(groups, rollouts, scored is not None, weight)
    report["settings"] = {key: getattr(args, key) for key in ("keep", "min_spread", "max_groups", "cap", "seed")}
    report["correctness_weight"] = CORRECTNESS_WEIGHT
    Path(f"{args.out}.report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    logger.info("%s", json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
