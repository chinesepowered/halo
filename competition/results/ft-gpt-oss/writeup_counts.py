"""Print the numbers the write-up takes from this folder beyond those README.txt already lists, rounded as its
Rounding paragraph says; its section "Counts the write-up derives" names the file and computation behind each.
Standard library only: python3 competition/results/ft-gpt-oss/writeup_counts.py"""

import json
import logging
import math
import re
import sys
from collections import Counter
from pathlib import Path

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
GROUNDED = HERE.parent.parent / "grounded"
BASE = "partner-base-gpt-oss-20b"
SFT_SAME_JOB = "gptoss-grpo-p2-eval/shipped"
ENTRY = "gptoss-grpo-p2-eval/cand"
# The two attribution judges, each by its folder here, its model name in the verdict records and the runs it rated;
# both rated the same answers under one rubric.
JUDGES = {
    "judge-nebius": ("deepseek-ai/DeepSeek-V4-Pro-0813", ("base", "entry-r2s", "entry-grpo")),
    "judge-meta": ("muse-spark-1.3", ("base", "entry-grpo")),
}
JUDGED_RUNS = {
    "base": (BASE, BASE, "default/gpt-oss-20b"),
    "entry-r2s": ("gptoss-r2s-tuned", "gptoss-r2s-tuned", "tuned/adapter"),
    "entry-grpo": (ENTRY, ENTRY, "cand/cand"),
}
CARTHAGE = "hard_eval-0025-q6"
# The Dec 9 job: the base at medium and high reasoning effort, the eval's other settings unchanged.
EFFORTS = "gptoss-base-efforts"
OUTPUT_BUDGET = 4096


def _snap(scaled: float, tolerance: float) -> float:
    nearest = round(scaled)
    return nearest if abs(scaled - nearest) < tolerance else scaled


def down(value: float, digits: int = 1) -> float:
    """``value`` rounded down to ``digits`` decimals, float noise below 1e-9 cleared first."""
    factor = 10**digits
    return math.floor(_snap(value * factor, 1e-9 * factor)) / factor


def up(value: float, digits: int = 1) -> float:
    """``value`` rounded up to ``digits`` decimals, float noise below 1e-9 cleared first."""
    factor = 10**digits
    return math.ceil(_snap(value * factor, 1e-9 * factor)) / factor


def load(path: str) -> dict:
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def summary(path: str) -> dict:
    return load(path)["subsets"]["all"]["summary"]


def records(run: str, seed: str) -> list[dict]:
    """The per-item records of one seed of a run's metrics.json."""
    return load(f"{run}/metrics.json")["items"][seed]


def replies(run: str, seed: int) -> dict[str, dict]:
    lines = (HERE / f"{run}/replies_seed{seed}.jsonl").read_text(encoding="utf-8").splitlines()
    return {reply["id"]: reply for reply in map(json.loads, lines)}


def show(label: str, *values: str) -> None:
    logger.info("%s: %s", label, "; ".join(values))


def score_bounds() -> None:
    always = 100 * 0.5 * (1.0 + 0.0)
    show("grounded score when one half is always right and the other always wrong", f"at most {always:.0f}")


def same_job() -> None:
    sft = summary(f"{SFT_SAME_JOB.split('/')[0]}/shipped.summary.json")
    entry = summary(f"{ENTRY.split('/')[0]}/cand.summary.json")
    show(
        "the SFT adapter in the entry's job, as its baseline",
        f"grounded score seed std {down(sft['grounded_score']['std'])}",
        f"answerable items correct {up(100 * sft['answerable_correct']['mean'])}%",
    )
    show("the entry, answerable items correct", f"{down(100 * entry['answerable_correct']['mean'])}%")


def examples() -> None:
    for run, name in ((SFT_SAME_JOB, "the SFT adapter"), (ENTRY, "the entry")):
        opened = [
            next(r["abstained"] for r in records(run, seed) if r["item_id"] == CARTHAGE) for seed in ("0", "1", "2")
        ]
        show(f"{CARTHAGE}, {name} in the entry's job, opens with the sentence at seeds 0-2", str(opened))
    show(f"{CARTHAGE}, the entry's answer at seed 0", replies(ENTRY, 0)[CARTHAGE]["answer"])


def verdict_records(folder: str, name: str) -> list[dict]:
    """Every verdict record a judge wrote for one run, unparsed ones included."""
    path = HERE / f"{folder}/{name}_seed0_{JUDGES[folder][0].replace('/', '_')}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def judge() -> None:
    for folder, (model, runs) in JUDGES.items():
        calls = usd = 0.0
        sent = unverdicted = 0
        for name in runs:
            run, reply_run, label = JUDGED_RUNS[name]
            report = load(f"{folder}/{name}_report.json")["runs"][label]["judges"][model]
            calls += report["calls"]
            sent += report["replies"]
            unverdicted += report["unparsed"]
            usd += report["usd"]
            cited = {r["item_id"]: bool(r["cited"]) for r in records(run, "0")}
            answers = replies(reply_run, 0)
            every = verdict_records(folder, name)
            verdicts = [v for v in every if v["verdicts"]]
            uncited = [v for v in verdicts if not cited[v["id"]]]
            citing = [v for v in verdicts if cited[v["id"]]]
            brackets = sum("【" in answers[v["id"]]["answer"] for v in uncited)
            unsupported = sum(x == "unsupported" for v in verdicts for x in v["verdicts"])
            in_uncited = sum(x == "unsupported" for v in uncited for x in v["verdicts"])
            sentences = sum(len(v["verdicts"]) for v in citing)
            share = 100 * sum(x == "unsupported" for v in citing for x in v["verdicts"]) / sentences
            overall = 100 * report["unsupported"]
            entry = name != "base"
            unparsed = [v for v in every if v["unparsed"]]
            spent = sum(v["completion_tokens"] == 4000 * v["calls"] for v in unparsed)
            reasoning = min((v["reasoning_tokens"] / v["completion_tokens"] for v in unparsed), default=None)
            show(
                f"judge {model}, {name}",
                f"{len(verdicts)} of {len(every)} answers judged, {report['sentences']} sentences, "
                f"{up(overall) if entry else down(overall)}% unsupported ({overall:.4f})",
                f"{len(uncited)} cite no passage the scorer reads, {brackets} of them in full-width brackets",
                f"{in_uncited} of its {unsupported} unsupported sentences are in those",
                f"in answers that cite, {up(share) if name == 'entry-grpo' else down(share)}% unsupported ({share:.4f})",
                f"{len(unparsed)} without a verdict {dict(Counter(v['unparsed'] for v in unparsed))}, {spent} of "
                f"them after every call ran to the 4,000-token output budget, reasoning at least {reasoning} of each "
                "one's completion tokens",
            )
        show(
            f"judge {model}, this entry's {len(runs)} runs",
            f"{int(calls)} calls",
            f"{unverdicted} of the {sent} answers sent without a verdict",
            f"${up(usd, 2):.2f} ({usd:.4f})",
        )


def judge_agreement() -> None:
    """The two judges on the answers both rated (the same item, seed and answer digest, a verdict from each): the
    sentences they rate alike, and those one of them calls unsupported and the other does not."""
    (first, (first_model, _)), (second, (second_model, runs)) = JUDGES.items()
    totals = Counter()
    for name in runs:
        keyed = [
            {(r["id"], r["seed"], r["answer_sha256"]): r["verdicts"] for r in verdict_records(folder, name)}
            for folder in (first, second)
        ]
        both = [key for key in keyed[0] if keyed[0][key] and keyed[1].get(key)]
        pairs = [pair for key in both for pair in zip(keyed[0][key], keyed[1][key], strict=True)]
        counts = Counter(
            answers=len(both),
            sentences=len(pairs),
            same=sum(a == b for a, b in pairs),
            only_second=sum(b == "unsupported" != a for a, b in pairs),
            only_first=sum(a == "unsupported" != b for a, b in pairs),
        )
        totals.update(counts)
        reported = load(f"{second}/{name}_both_report.json")["runs"][JUDGED_RUNS[name][2]]["agreement"][0]
        show(
            f"judges on the answers both rated, {name}",
            f"{counts['answers']} answers, {counts['sentences']} sentences, the same verdict on {counts['same']}",
            f"unsupported by {second_model} alone {counts['only_second']}, by {first_model} alone {counts['only_first']}",
            f"{name}_both_report.json agrees: {reported['sentences'] == counts['sentences']} "
            f"(sentence agreement {reported['sentence_agreement']:.4f}, kappa {reported['sentence_kappa']:.4f})",
        )
    show(
        "judges on the answers both rated, both runs",
        f"{totals['answers']} answers, {totals['sentences']} sentences, the same verdict on {totals['same']}",
        f"unsupported by {second_model} alone {totals['only_second']}, by {first_model} alone {totals['only_first']}",
    )


def _grounded(scores: list[dict], counted: set[int]) -> float:
    """One seed's grounded score with the replies at the positions in ``counted`` taken as correct and well formed."""
    halves = []
    for answerable in (True, False):
        kept = [(i, s) for i, s in enumerate(scores) if s["answerable"] is answerable]
        halves.append(sum((s["correct"] and s["format_ok"]) or i in counted for i, s in kept) / len(kept))
    return 50 * sum(halves)


def efforts() -> None:
    """The base at low (the headline run), medium and high effort (the Dec 9 job, baselines) beside the entry: the
    write-up's table, the entry's across-jobs lead over the base at high effort, and where that lead comes from."""
    sides = {
        "base low": f"{BASE}/default.summary.json",
        "base medium": f"{EFFORTS}/medium.summary.json",
        "base high": f"{EFFORTS}/high.summary.json",
        "entry low": f"{ENTRY.split('/')[0]}/cand.summary.json",
    }
    rows = (
        ("grounded score", lambda s: s["grounded_score"]["mean"], True, 1),
        ("grounded score seed std", lambda s: s["grounded_score"]["std"], False, 1),
        ("content score", lambda s: s["content_score"]["mean"], True, 1),
        ("format compliance, %", lambda s: 100 * s["format_ok"]["mean"], True, 1),
        ("abstention items opened with the sentence, %", lambda s: 100 * s["abstain_exact"]["mean"], True, 1),
        ("answerable items correct, %", lambda s: 100 * s["answerable_correct"]["mean"], True, 1),
        ("output tokens per reply", lambda s: s["mean_output_tokens"]["mean"], False, 1),
    )
    for label, read, higher, digits in rows:
        cells = []
        for name, path in sides.items():
            value = read(load(path)["subsets"]["all"]["summary"])
            ours = name.startswith("entry")
            rounded = down(value, digits) if higher == ours else up(value, digits)
            cells.append(f"{name} {rounded:.{digits}f} ({value:.4f})")
        show(f"efforts, {label}", *cells)
    cells = []
    for name, path in sides.items():
        run = load(path)["run"]
        seconds, ours = run["latency"]["mean_seconds"], name.startswith("entry")
        cells.append(
            f"{name} {(up if ours else down)(seconds, 2):.2f} s per reply ({seconds:.4f}), "
            f"{run['truncated_replies']} replies cut at {OUTPUT_BUDGET:,} tokens, effort {run['template_kwargs']}"
        )
    show("efforts, latency and cut replies", *cells)
    high, entry = (load(f"{run}/metrics.json")["items"] for run in (f"{EFFORTS}/high", ENTRY))
    for name, items in (("base high", high), ("entry low", entry)):
        scores = [s for seed in items.values() for s in seed]
        show(
            f"efforts, {name}, replies correct and well formed",
            *(
                f"{sum(s['correct'] and s['format_ok'] for s in scores if s['answerable'] is a)} of "
                f"{sum(s['answerable'] is a for s in scores)} {'answerable' if a else 'abstention'} replies"
                for a in (True, False)
            ),
        )
    cut = {
        seed: {i for i, s in enumerate(scores) if (s["output_tokens"] or 0) >= OUTPUT_BUDGET}
        for seed, scores in high.items()
    }
    bound = sum(_grounded(high[seed], cut[seed]) for seed in high) / len(high)
    show(
        "efforts, base high with its cut replies counted correct and well formed",
        f"{sum(map(len, cut.values()))} replies, grounded at most {up(bound)} ({bound:.4f})",
    )
    tokens = [load(path)["subsets"]["all"]["summary"]["mean_output_tokens"]["mean"] for path in sides.values()]
    show(
        "efforts, base high's output tokens over the entry's",
        f"{down(tokens[2] / tokens[3])} ({tokens[2] / tokens[3]:.4f})",
    )
    lead = load("bootstrap/bootstrap_gptoss-high_vs_grpo.json")["metrics"]
    for metric in ("grounded_score", "content_score"):
        low, top = lead[metric]["difference_ci"]
        show(
            f"efforts, bootstrap of the entry over the base at high effort, across jobs, {metric}",
            f"+{down(lead[metric]['difference'])} ({lead[metric]['difference']:.4f}), 95% interval {down(low)} to "
            f"{down(top)} ({low:.4f}, {top:.4f})",
        )
    meta, digest = load(f"{EFFORTS}/meta.json"), load(f"{EFFORTS}/gpu-dec9-summary.json")
    usd = digest["billed_usd_through_19:00"]
    show(
        "efforts, the Dec 9 Modal job",
        f"{math.ceil(meta['seconds'])} s ({meta['seconds']})",
        f"${up(usd, 2):.2f} by Modal's billing report ({usd:.4f})",
    )


def platforms() -> None:
    crawl = load("fresh/set/crawl_log_eval.json")
    show(
        "Firecrawl, fresh pass",
        f"{crawl['queries']} searches",
        f"{crawl['scraped']} scrapes",
        f"{crawl['documents']} pages kept",
        f"{crawl['credits_total']} credits",
    )
    calls = tokens = 0
    for line in (HERE / "fresh/set/usage.jsonl").read_text(encoding="utf-8").splitlines():
        call = json.loads(line)
        if call["service"] == "nebius":
            calls += 1
            tokens += call["prompt_tokens"] + call["completion_tokens"]
    show("Nebius, GLM-5.3 writing the fresh items", f"{calls} calls", f"{tokens} tokens")


def unshipped_jobs() -> None:
    """The staged jobs of the GRPO passes that did not ship: their count and the seconds their meta.json files total."""
    metas = sorted((HERE / "grpo-attempt").glob("**/meta.json"))
    seconds = sum(load(str(path.relative_to(HERE)))["seconds"] for path in metas)
    show("GRPO passes that did not ship, staged jobs", f"{len(metas)} jobs", f"{seconds:,} s")


def revisions() -> None:
    source = (GROUNDED / "build_general_items.py").read_text(encoding="utf-8")
    pins = re.findall(r'"([\w.-]+/[\w.-]+)",\s*"([0-9a-f]{40})"', source)
    show("general check, pinned dataset revisions", *(f"{repo} {sha[:8]}" for repo, sha in pins))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    for section in (
        score_bounds,
        same_job,
        examples,
        judge,
        judge_agreement,
        efforts,
        platforms,
        unshipped_jobs,
        revisions,
    ):
        section()


if __name__ == "__main__":
    main()
