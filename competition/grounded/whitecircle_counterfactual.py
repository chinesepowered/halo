"""What White Circle's reward term changed in an offline-GRPO set: build_grpo.py's groups selected again with the
correctness term alone, at the settings its report records, with the advantage Halo's offline trainer gives each kept
reply. `report` counts the flagged replies each set pushes up or down; `pairs` writes, for judge_attribution.py, a
fully correct reply White Circle flagged and one it passed on each answerable item that has both; `verdicts` compares
the judge's verdicts on the two sides."""

import argparse
import json
import logging
import math
from collections import Counter
from pathlib import Path

import yaml
from build_grpo import select_groups
from grpo_rewards import CORRECTNESS_WEIGHT
from jsonl import read_jsonl, write_jsonl

from halo.trainers.grpo.objective.advantages import compute_group_advantages

logger = logging.getLogger(__name__)

# The offline-GRPO recipe's advantage settings (offline-grpo-glimmer-grounded.yaml; emphasis left at its default).
ADVANTAGE_METHOD = "z_norm"
BEST_COMPLETION_EMPHASIS = 0.0
# Correctness terms are sums of credits, so a perfect reply can land a float's width under 1.
FULL_CORRECTNESS = 1 - 1e-9


def whitecircle_weight(rewards_config: Path) -> float:
    """The weight of the White Circle terms in a rewards YAML: a reply every policy passes earns all of it."""
    terms = yaml.safe_load(rewards_config.read_text(encoding="utf-8"))["rewards"]
    return sum(term.get("weight", 1.0) for term in terms if term["source"] == "whitecircle")


def is_flagged(candidate: dict, weight: float) -> bool:
    return candidate["whitecircle"] < weight - 1e-9


def reselect(groups: list[dict], settings: dict, with_whitecircle: bool) -> list[dict]:
    """build_grpo.select_groups over the groups' candidates, rewarded as build_grpo.build_group rewards them, with the
    White Circle term or without it; returns new groups holding `chosen`, `spread` and `fate`."""
    selected = [
        {
            "candidates": [
                {
                    "reward": round(
                        CORRECTNESS_WEIGHT * candidate["correctness"]
                        + (candidate["whitecircle"] if with_whitecircle else 0.0),
                        6,
                    )
                }
                for candidate in group["candidates"]
            ]
        }
        for group in groups
    ]
    select_groups(selected, settings["keep"], settings["min_spread"], settings["max_groups"], settings["seed"])
    return selected


def verify_reselection(groups: list[dict], selected: list[dict]) -> None:
    """Raise unless selecting again with the White Circle term gives every group the fate and replies the run gave
    it: the counterfactual then differs from the run in the reward alone."""
    differing = [
        group["item_id"]
        for group, chosen in zip(groups, selected, strict=True)
        if (group["fate"], group["chosen"]) != (chosen["fate"], chosen["chosen"])
    ]
    if differing:
        raise SystemExit(
            f"{len(differing)} groups select differently from the run (e.g. {differing[:3]}): pass the build report "
            "the groups file was written with"
        )


def tally(groups: list[dict], selected: list[dict], weight: float) -> dict:
    """The kept set's rows and, among the replies White Circle flagged, how many the trainer pushes up (advantage
    above 0) or down, their summed advantages, the fully correct ones pushed up, and those holding their group's top
    advantage."""
    counts: Counter = Counter()
    pushed_up = pushed_down = 0.0
    for group, chosen in zip(groups, selected, strict=True):
        if chosen["fate"] != "kept":
            continue
        counts["groups"] += 1
        rewards = [chosen["candidates"][index]["reward"] for index in chosen["chosen"]]
        advantages = compute_group_advantages(rewards, ADVANTAGE_METHOD, BEST_COMPLETION_EMPHASIS)
        top = max(advantages)
        for index, advantage in zip(chosen["chosen"], advantages, strict=True):
            counts["rows"] += 1
            candidate = group["candidates"][index]
            if not is_flagged(candidate, weight):
                continue
            counts["flagged_rows"] += 1
            if advantage > 0:
                counts["flagged_pushed_up"] += 1
                pushed_up += advantage
                counts["flagged_on_top"] += advantage == top
            elif advantage < 0:
                counts["flagged_pushed_down"] += 1
                pushed_down += advantage
            if candidate["correctness"] >= FULL_CORRECTNESS:
                counts["flagged_fully_correct_rows"] += 1
                counts["flagged_fully_correct_pushed_up"] += advantage > 0
    return dict(counts) | {
        "flagged_advantage_up": round(pushed_up, 4),
        "flagged_advantage_down": round(pushed_down, 4),
        "flagged_advantage_net": round(pushed_up + pushed_down, 4),
        "fates": dict(Counter(chosen["fate"] for chosen in selected)),
    }


def report(groups: list[dict], settings: dict, weight: float) -> dict:
    with_term = reselect(groups, settings, with_whitecircle=True)
    verify_reselection(groups, with_term)
    without_term = reselect(groups, settings, with_whitecircle=False)
    candidates = [candidate for group in groups for candidate in group["candidates"]]
    fully_correct = [c for c in candidates if c["correctness"] >= FULL_CORRECTNESS]
    return {
        "rollouts": len(candidates),
        "flagged": sum(is_flagged(c, weight) for c in candidates),
        "fully_correct": len(fully_correct),
        "fully_correct_flagged": sum(is_flagged(c, weight) for c in fully_correct),
        "settings": settings,
        "whitecircle_weight": weight,
        "advantages": {"method": ADVANTAGE_METHOD, "best_completion_emphasis": BEST_COMPLETION_EMPHASIS},
        "with_whitecircle": tally(groups, with_term, weight),
        "correctness_only": tally(groups, without_term, weight),
        "kept_only_with_whitecircle": sum(
            a["fate"] == "kept" and b["fate"] != "kept" for a, b in zip(with_term, without_term, strict=True)
        ),
        "kept_only_without_whitecircle": sum(
            a["fate"] != "kept" and b["fate"] == "kept" for a, b in zip(with_term, without_term, strict=True)
        ),
    }


def pairs(groups: list[dict], weight: float) -> tuple[list[dict], list[dict]]:
    """On each answerable item with a fully correct reply White Circle flagged and another, with a different answer,
    that it passed: the first of each in rollout order, as eval.py replies (id, seed 0, answer)."""
    flagged, passed = [], []
    for group in groups:
        if not group["answerable"]:
            continue
        full = [c for c in group["candidates"] if c["correctness"] >= FULL_CORRECTNESS and c["answer"]]
        bad = next((c for c in full if is_flagged(c, weight)), None)
        if bad is None:
            continue
        good = next((c for c in full if not is_flagged(c, weight) and c["answer"] != bad["answer"]), None)
        if good is not None:
            flagged.append({"id": group["item_id"], "seed": 0, "answer": bad["answer"]})
            passed.append({"id": group["item_id"], "seed": 0, "answer": good["answer"]})
    return flagged, passed


def compare_verdicts(flagged: list[dict], passing: list[dict]) -> dict:
    """judge_attribution.py's verdicts on the two replies of each pair: how many on each side are not fully
    supported (a sentence rated partial or unsupported), the pairs where only one side is, and the exact two-sided
    sign test on those pairs. Raises on an unparsed verdict or an item judged twice on one side."""

    def short(records: list[dict]) -> dict[str, bool]:
        found: dict[str, bool] = {}
        for record in records:
            if record["verdicts"] is None or record["id"] in found:
                raise ValueError(f"item {record['id']}: an unparsed verdict, or judged twice")
            found[record["id"]] = any(verdict != "supported" for verdict in record["verdicts"])
        return found

    bad, good = short(flagged), short(passing)
    both = sorted(set(bad) & set(good))
    only_flagged = sum(bad[item] and not good[item] for item in both)
    only_passing = sum(good[item] and not bad[item] for item in both)
    discordant = only_flagged + only_passing
    tail = sum(math.comb(discordant, k) for k in range(min(only_flagged, only_passing) + 1))
    return {
        "pairs": len(both),
        "flagged_not_fully_supported": sum(bad[item] for item in both),
        "passing_not_fully_supported": sum(good[item] for item in both),
        "only_flagged_short": only_flagged,
        "only_passing_short": only_passing,
        "sign_test_p": min(1.0, 2 * tail / 2**discordant) if discordant else 1.0,
    }


def build_settings(build_report: Path) -> dict:
    """The selection settings build_grpo.py recorded; refuses role caps, which this does not draw again."""
    settings = json.loads(build_report.read_text(encoding="utf-8"))["settings"]
    if settings.get("cap"):
        raise SystemExit(f"{build_report} capped roles {settings['cap']}; the counterfactual draws no caps")
    return {key: settings[key] for key in ("keep", "min_spread", "max_groups", "seed")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("report", "pairs"):
        command = commands.add_parser(name)
        command.add_argument("groups", help="build_grpo.py's <out>.groups.jsonl")
        command.add_argument(
            "--rewards-config",
            default=str(Path(__file__).with_name("grpo-rewards-whitecircle.yaml")),
            help="the rewards YAML the White Circle term came from, for its weight",
        )
        command.add_argument("--out", required=True, help="report: JSON file; pairs: directory")
    commands.choices["report"].add_argument(
        "--build-report", help="build_grpo.py's <out>.report.json (default: beside the groups file)"
    )
    verdicts = commands.add_parser("verdicts")
    verdicts.add_argument("flagged", help="judge_attribution.py's verdicts on the wc-flagged replies")
    verdicts.add_argument("passing", help="its verdicts on the wc-passing replies")
    verdicts.add_argument("--out", required=True, help="JSON file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "verdicts":
        result = compare_verdicts(read_jsonl(args.flagged), read_jsonl(args.passing))
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        logger.info("%s", json.dumps(result, indent=1))
        return
    groups = read_jsonl(args.groups)
    weight = whitecircle_weight(Path(args.rewards_config))
    if args.command == "report":
        build_report = Path(args.build_report or args.groups.removesuffix(".groups.jsonl") + ".report.json")
        result = report(groups, build_settings(build_report), weight)
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        logger.info("%s", json.dumps(result, indent=1))
    else:
        flagged, passed = pairs(groups, weight)
        for name, replies in (("wc-flagged", flagged), ("wc-passing", passed)):
            (Path(args.out) / name).mkdir(parents=True, exist_ok=True)
            write_jsonl(Path(args.out) / name / "replies_seed0.jsonl", replies)
        logger.info("%d pairs written under %s", len(flagged), args.out)


if __name__ == "__main__":
    main()
