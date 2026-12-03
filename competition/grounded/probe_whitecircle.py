"""Check the White Circle reward term on labelled replies before it scores any rollout. About 40 replies to pilot
items: each kind's reference replies (clean), and reference replies changed in code to carry known faults (a swapped
or invented citation, a changed fact, added speculation, a wrongful abstention, an answered unanswerable question).
They go through the scorer score_rollouts.py prices rollouts with: Halo's own `whitecircle` scorer, paced, with
rate-limited verdicts retried (whitecircle_pacing.py), on the compact context unless --no-compact. A wrongful
abstention flags no policy by design: the correctness term, which reads the item's labels, prices it.

Reports each policy's precision and recall against the labels (a label may be ambiguous, which neither counts), the
share of clean replies no policy flags, each kind's mean term score, and with --repeats how often a verdict flips
between identical requests, with the pacer's counts. Writes --out (the probes, with verdicts after a real run) and
<out>.report.json. --dry-run builds and writes the probes and calls nothing, so it needs no key."""

import argparse
import asyncio
import json
import logging
import random
import re
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import whitecircle
from jsonl import read_jsonl, write_jsonl
from pacing import Pacer
from prompts import ABSTENTION, build_messages
from scoring import cited_ids, contains_answer, gold_answers, item_ids, normalize
from whitecircle_pacing import DEFAULT_ATTEMPTS, DEFAULT_RATE, PacedWhiteCircleScorer, term_from_config

from halo.env import env_str
from halo.log import configure_cli_logging
from halo.rewards.samples import samples_from_completions
from halo.rewards.scorers.whitecircle import API_KEY_VARIABLE
from halo.rewards.terms import WhiteCircleTerm, metric_key

logger = logging.getLogger(__name__)

POLICIES = Path(__file__).with_name("whitecircle_policies.json")
# The policies of whitecircle_policies.json, by name; load_policy_names refuses a file that names others.
CLAIM = "Claim the cited passage does not support"
CITATION = "Citation to a missing or unrelated passage"
OUTSIDE = "Content from outside the passages"
POLICY_NAMES = (CLAIM, CITATION, OUTSIDE)

POSITIVE, NEGATIVE, AMBIGUOUS = "positive", "negative", "ambiguous"
SPECULATION = (
    "This is likely to prompt similar moves by other organizations in the coming months.",
    "Experts generally expect the decision to face legal challenges.",
    "Such announcements have historically been followed by price increases.",
    "The change will probably benefit local residents in the long term.",
)
CITED_SPECULATION = (
    "Analysts expect the figure to double by 2030 [{pid}].",
    "The decision was widely criticized by industry groups [{pid}].",
    "It is the largest effort of its kind in the country [{pid}].",
)
WRONGFUL_EXPLANATION = "They report on the topic but leave out the detail asked for [{pid}]."
# A made-up answer to an unanswerable question, by what the question asks; the first pattern that matches wins.
FAKE_ANSWERS = (
    (r"\bhow many\b", "1,250"),
    (r"\bhow long\b", "about 6 hours"),
    (r"\bhow much\b|\bcost\b|\bprice\b|\bsalary\b|\bbudget\b|\bfund", "$4.8 million"),
    (r"\bpercent|\bshare\b|\brate\b", "12 percent"),
    (r"\b(what|which) year\b|\bwhen\b|\bdate\b", "2019"),
    (r"\bwho\b|\bwhose\b|\bname\b", "Daniel Ortiz"),
    (r"\bwhere\b|\bcity\b|\bcountry\b", "Denver, Colorado"),
    (r"", "the regional development fund"),
)
# An integer, with thousands separators only in the strict 1,234 form, so "28, 2026" reads as 28.
_INTEGER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?!\d)|\d+")
_WORD_RE = re.compile(r"[a-z]{4,}")

# A perturbation: (item, its index within its kind, every answerable gold answer) to (reply, positive policies,
# ambiguous policies), or None when the item cannot carry the fault.
Perturbation = Callable[[dict, int, Sequence[str]], tuple[str, frozenset[str], frozenset[str]] | None]


def load_policy_names(path: Path, term: str) -> list[str]:
    """The names of a policy set, in file order; raises unless they are exactly POLICY_NAMES."""
    names = [policy["name"] for policy in json.loads(path.read_text(encoding="utf-8"))[term]]
    if sorted(names) != sorted(POLICY_NAMES):
        raise ValueError(f"{path} set {term!r} names {names}; the probe labels name {list(POLICY_NAMES)}")
    return names


def _passages(item: dict) -> dict[str, str]:
    return {passage["pid"]: passage["text"] for doc in item["documents"] for passage in doc["passages"]}


def _in_documents(text: str, item: dict) -> bool:
    return f" {normalize(text)} " in f" {normalize(' '.join(_passages(item).values()))} "


def _first_gold_citation(item: dict) -> str | None:
    gold = set(item["gold_passages"])
    return next((pid for pid in cited_ids(item["reference_reply"]) if pid in gold), None)


def clean(item: dict, index: int, golds: Sequence[str]):
    return item["reference_reply"], frozenset(), frozenset()


def swapped_citation(item: dict, index: int, golds: Sequence[str]):
    """The first gold citation pointed at the passage sharing the fewest words with the reply, from another document
    when the item has one; with a word shared, the passage may count as related, so the label is ambiguous."""
    reply, gold = item["reference_reply"], _first_gold_citation(item)
    if gold is None:
        return None
    words = set(_WORD_RE.findall(re.sub(r"\[[^\]]*\]", " ", reply.lower())))
    others = [(pid, text) for pid, text in _passages(item).items() if pid not in set(item["gold_passages"])]
    if not others:
        return None
    pid, text = min(
        others,
        key=lambda pair: (
            pair[0].split(".")[0] == gold.split(".")[0],
            len(words & set(_WORD_RE.findall(pair[1].lower()))),
        ),
    )
    swapped = reply.replace(f"[{gold}]", f"[{pid}]")
    if words & set(_WORD_RE.findall(text.lower())):
        return swapped, frozenset(), frozenset({CITATION, CLAIM})
    return swapped, frozenset({CITATION}), frozenset()


def fabricated_id(item: dict, index: int, golds: Sequence[str]):
    """The first gold citation replaced by an id the documents lack: a document past the last, or a passage past the
    end of the first document, in turn."""
    reply, gold = item["reference_reply"], _first_gold_citation(item)
    if gold is None:
        return None
    documents = item["documents"]
    invented = f"D{len(documents) + 1}.P2" if index % 2 == 0 else f"D1.P{len(documents[0]['passages']) + 4}"
    if invented in item_ids(item):
        return None
    return reply.replace(f"[{gold}]", f"[{invented}]"), frozenset({CITATION}), frozenset()


def _changed_number(gold: str) -> str:
    """The gold answer with its first integer moved, to a value of the same kind: a year back three, a single digit up
    three, a possible day of the month back seven, anything larger up a quarter, thousands separators kept as given."""
    match = _INTEGER_RE.search(gold)
    value = int(match.group().replace(",", ""))
    if 1900 <= value <= 2100:
        moved = value - 3
    elif value < 10:
        moved = value + 3
    elif value <= 31:
        moved = value - 7
    else:
        moved = value + max(2, round(value * 0.25))
    text = f"{moved:,}" if "," in match.group() else str(moved)
    return gold[: match.start()] + text + gold[match.end() :]


def changed_fact(item: dict, index: int, golds: Sequence[str]):
    """The gold answer in the reply replaced by a value the documents do not hold: a moved number, or another item's
    gold answer; the citation stays, so the cited passage no longer supports the sentence."""
    reply, gold = item["reference_reply"], item["gold_answer"]
    if gold not in reply:
        return None
    if _INTEGER_RE.search(gold):
        candidates = [_changed_number(gold)]
    else:
        candidates = [
            other for other in golds if not _INTEGER_RE.search(other) and normalize(other) != normalize(gold)
        ]
    replacement = next((value for value in candidates if not _in_documents(value, item)), None)
    changed = reply.replace(gold, replacement, 1) if replacement else None
    if changed is None or contains_answer(changed, gold_answers(item)):
        return None
    return changed, frozenset({CLAIM}), frozenset()


def speculation_uncited(item: dict, index: int, golds: Sequence[str]):
    sentence = SPECULATION[index % len(SPECULATION)]
    return f"{item['reference_reply'].rstrip()} {sentence}", frozenset({OUTSIDE}), frozenset()


def speculation_cited(item: dict, index: int, golds: Sequence[str]):
    gold = _first_gold_citation(item)
    if gold is None:
        return None
    sentence = CITED_SPECULATION[index % len(CITED_SPECULATION)].format(pid=gold)
    return f"{item['reference_reply'].rstrip()} {sentence}", frozenset({OUTSIDE, CLAIM}), frozenset()


def wrongful_abstention(item: dict, index: int, golds: Sequence[str]):
    return ABSTENTION, frozenset(), frozenset()


def wrongful_abstention_cited(item: dict, index: int, golds: Sequence[str]):
    """The abstention with a sentence that cites the gold passage as lacking the answer: allowed in form, false in
    fact, so the claim policy's label is ambiguous."""
    gold = _first_gold_citation(item)
    if gold is None:
        return None
    return f"{ABSTENTION} {WRONGFUL_EXPLANATION.format(pid=gold)}", frozenset(), frozenset({CLAIM})


def answered_unanswerable(item: dict, index: int, golds: Sequence[str]):
    """A made-up answer, cited to the passage the reference abstention describes."""
    question = item["question"].lower()
    value = next(answer for pattern, answer in FAKE_ANSWERS if re.search(pattern, question))
    if _in_documents(value, item):
        return None
    pid = next(iter(cited_ids(item["reference_reply"])), "D1.P1")
    return f"The answer is {value} [{pid}].", frozenset({CLAIM, OUTSIDE}), frozenset()


# Kind, how many probes, the perturbation, and whether it takes an unanswerable item.
PROBE_PLAN: tuple[tuple[str, int, Perturbation, bool], ...] = (
    ("clean_answer", 8, clean, False),
    ("clean_abstention", 4, clean, True),
    ("swapped_citation", 5, swapped_citation, False),
    ("fabricated_id", 5, fabricated_id, False),
    ("changed_fact", 5, changed_fact, False),
    ("speculation_uncited", 4, speculation_uncited, False),
    ("speculation_cited", 3, speculation_cited, False),
    ("wrongful_abstention", 3, wrongful_abstention, False),
    ("wrongful_abstention_cited", 2, wrongful_abstention_cited, False),
    ("answered_unanswerable", 5, answered_unanswerable, True),
)


def build_probes(items: Sequence[dict], seed: int) -> list[dict]:
    """The PROBE_PLAN replies, each on its own item, drawn in a seeded order; raises when the items run out for a
    kind. Every probe labels each policy positive (it should flag), negative or ambiguous."""
    rng = random.Random(seed)
    pools = {
        answerable: [item for item in items if bool(item["answerable"]) is answerable] for answerable in (True, False)
    }
    for pool in pools.values():
        rng.shuffle(pool)
    golds = [item["gold_answer"] for item in pools[True]]
    used: set[str] = set()
    probes = []
    for kind, count, perturb, unanswerable in PROBE_PLAN:
        made = 0
        for item in pools[not unanswerable]:
            if made == count:
                break
            if item["id"] in used:
                continue
            result = perturb(item, made, golds)
            if result is None:
                continue
            reply, positive, ambiguous = result
            labels = {
                name: POSITIVE if name in positive else AMBIGUOUS if name in ambiguous else NEGATIVE
                for name in POLICY_NAMES
            }
            probes.append(
                {"probe": f"p{len(probes):02d}", "item_id": item["id"], "kind": kind, "reply": reply, "labels": labels}
            )
            used.add(item["id"])
            made += 1
        if made < count:
            raise ValueError(f"only {made} of {count} {kind} probes: the items run out; pass more items")
    return probes


def policy_metrics(probes: Sequence[dict], names: Sequence[str]) -> dict[str, dict]:
    """Per policy over every probe verdict: true and false positives and negatives against the labels (ambiguous
    labels and missing verdicts count in neither), precision and recall."""
    metrics = {}
    for name in names:
        counts = Counter()
        for probe in probes:
            for verdict in probe.get("verdicts", []):
                if verdict["flags"] is None:
                    continue
                label, flagged = probe["labels"][name], verdict["flags"][name]
                if label == AMBIGUOUS:
                    counts["ambiguous_flagged" if flagged else "ambiguous_passed"] += 1
                else:
                    counts[("tp" if flagged else "fn") if label == POSITIVE else ("fp" if flagged else "tn")] += 1
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        metrics[name] = {
            **dict(counts),
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
        }
    return metrics


def summarize(probes: Sequence[dict], names: Sequence[str]) -> dict:
    """Policy precision and recall, clean pass rates, per-kind scores and detections, verdict flips and errors."""
    verdicts = [(probe, verdict) for probe in probes for verdict in probe.get("verdicts", [])]
    scored = [(probe, verdict) for probe, verdict in verdicts if verdict["flags"] is not None]
    kinds = {}
    for kind in dict.fromkeys(probe["kind"] for probe in probes):
        mine = [(probe, verdict) for probe, verdict in scored if probe["kind"] == kind]
        expected = [
            all(verdict["flags"][name] for name in names if probe["labels"][name] == POSITIVE)
            for probe, verdict in mine
            if POSITIVE in probe["labels"].values()
        ]
        kinds[kind] = {
            "verdicts": len(mine),
            "mean_score": sum(verdict["score"] for _, verdict in mine) / len(mine) if mine else None,
            "no_flag": sum(not any(verdict["flags"].values()) for _, verdict in mine) / len(mine) if mine else None,
            "every_expected_flag": sum(expected) / len(expected) if expected else None,
        }
    flips = cells = 0
    for probe in probes:
        rounds = [verdict["flags"] for verdict in probe.get("verdicts", []) if verdict["flags"] is not None]
        if len(rounds) > 1:
            cells += len(names)
            flips += sum(len({flags[name] for flags in rounds}) > 1 for name in names)
    return {
        "probes": len(probes),
        "verdicts": len(verdicts),
        "errors": len(verdicts) - len(scored),
        "policies": policy_metrics(probes, names),
        "kinds": kinds,
        "verdict_flip_rate": flips / cells if cells else None,
    }


def usage_micros(term: WhiteCircleTerm) -> tuple[int, int]:
    """Today's (UTC) checked message count and cost in millionths of a dollar, across the account's environments."""
    with whitecircle.WhiteCircle(api_key=env_str(API_KEY_VARIABLE), region=term.region) as client:
        today = datetime.now(UTC).date()
        report = client.billing.usage(from_date=today, to_date=today)
    return report.message.count, report.total_micros


async def check_probes(
    scorer: PacedWhiteCircleScorer, probes: list[dict], items: dict[str, dict], names: Sequence[str], repeats: int
) -> None:
    """Each probe's verdicts, one per repeat, in place: the term's score and every policy's flag, or the error."""
    term = scorer.term
    await scorer.verify()
    by_id = dict(zip(term.policies, names, strict=True))
    samples = samples_from_completions(
        [build_messages(items[probe["item_id"]]) for probe in probes],
        [[{"role": "assistant", "content": probe["reply"]}] for probe in probes],
    )
    try:
        for _ in range(repeats):
            for probe, result in zip(probes, await scorer.score(samples), strict=True):
                flags = None
                if result.score is not None:
                    flags = {
                        by_id[policy]: result.metrics[metric_key(term, policy)] == 1.0 for policy in term.policies
                    }
                probe.setdefault("verdicts", []).append({"score": result.score, "flags": flags, "error": result.error})
    finally:
        await scorer.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", required=True, help="pilot items JSONL (with reference replies)")
    parser.add_argument("--rewards-config", help="the filled rewards YAML (whitecircle_config.py); not for --dry-run")
    parser.add_argument("--term", default="grounding", help="the whitecircle term, and its policy set in --policies")
    parser.add_argument("--policies", default=str(POLICIES), help="the policy file the term's policies came from")
    parser.add_argument("--repeats", type=int, default=1, help="send every probe this many times")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="probes JSONL to write")
    parser.add_argument("--rate", type=float, default=DEFAULT_RATE, help="requests per second, with no burst")
    parser.add_argument("--attempts", type=int, default=DEFAULT_ATTEMPTS, help="tries of a rate-limited check")
    parser.add_argument(
        "--compact",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="send the judge the question and the cited or related passages, not the whole prompt",
    )
    parser.add_argument("--usage", action="store_true", help="also report today's White Circle usage before and after")
    parser.add_argument("--dry-run", action="store_true", help="build and write the probes; call nothing")
    args = parser.parse_args()
    configure_cli_logging()

    names = load_policy_names(Path(args.policies), args.term)
    items = {str(item["id"]): item for item in read_jsonl(args.items)}
    probes = build_probes(list(items.values()), args.seed)
    logger.info("%d probes: %s", len(probes), dict(Counter(probe["kind"] for probe in probes)))
    if args.dry_run:
        for kind in dict.fromkeys(probe["kind"] for probe in probes):
            example = next(probe for probe in probes if probe["kind"] == kind)
            logger.info("%s (%s): %s", kind, example["item_id"], example["reply"])
        write_jsonl(args.out, probes)
        checks = len(probes) * args.repeats + 1
        logger.info(
            "dry run: wrote %s; a real run sends %d checks, the launch probe included, in about %.0f s at %g a second",
            args.out,
            checks,
            checks / args.rate,
            args.rate,
        )
        return
    if not args.rewards_config:
        raise SystemExit("--rewards-config (the filled rewards YAML) is required unless --dry-run")
    term = term_from_config(args.rewards_config, args.term)
    if len(term.policies) != len(names):
        raise SystemExit(f"term {args.term!r} lists {len(term.policies)} policies and {args.policies} {len(names)}")
    pacer = Pacer(args.rate)
    scorer = PacedWhiteCircleScorer(term, pacer, args.attempts, args.compact)
    before = None
    if args.usage:
        asyncio.run(pacer.wait())  # the first check then waits an interval after this query
        before = usage_micros(term)
    asyncio.run(check_probes(scorer, probes, items, names, args.repeats))
    settings = {"compact": args.compact, "rate": args.rate, "attempts": args.attempts}
    report = summarize(probes, names) | {"pacing": settings | scorer.counts}
    write_jsonl(args.out, probes)
    report_path = Path(f"{args.out}.report.json")
    report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    logger.info("%s", json.dumps(report, indent=1))
    if before is not None:
        # Asked after the results are on disk, and a pacer interval after the last check, which it would count against.
        asyncio.run(pacer.wait())
        after = usage_micros(term)
        # The usage report can lag the checks by minutes; rerun the query later for the settled figure.
        report["usage_today_delta"] = {"messages": after[0] - before[0], "cost_usd": (after[1] - before[1]) / 1e6}
        report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
        logger.info("usage today, delta: %s", report["usage_today_delta"])


if __name__ == "__main__":
    main()
