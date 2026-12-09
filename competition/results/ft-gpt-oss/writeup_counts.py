"""Print the numbers the write-up takes from this folder beyond those README.txt already lists, rounded as its
Rounding paragraph says; its section "Counts the write-up derives" names the file and computation behind each.
Standard library only: python3 competition/results/ft-gpt-oss/writeup_counts.py"""

import json
import logging
import math
import re
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
GROUNDED = HERE.parent.parent / "grounded"
BASE = "partner-base-gpt-oss-20b"
SFT_SAME_JOB = "gptoss-grpo-p2-eval/shipped"
ENTRY = "gptoss-grpo-p2-eval/cand"
JUDGE = "deepseek-ai/DeepSeek-V4-Pro-0813"
JUDGED_RUNS = {
    "base": (BASE, BASE, "default/gpt-oss-20b"),
    "entry-r2s": ("gptoss-r2s-tuned", "gptoss-r2s-tuned", "tuned/adapter"),
    "entry-grpo": (ENTRY, ENTRY, "cand/cand"),
}
CARTHAGE = "hard_eval-0025-q6"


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


def judge() -> None:
    calls = usd = 0.0
    for name, (run, reply_run, label) in JUDGED_RUNS.items():
        report = load(f"judge-nebius/{name}_report.json")["runs"][label]["judges"][JUDGE]
        calls += report["calls"]
        usd += report["usd"]
        cited = {r["item_id"]: bool(r["cited"]) for r in records(run, "0")}
        answers = replies(reply_run, 0)
        lines = (HERE / f"judge-nebius/{name}_seed0_{JUDGE.replace('/', '_')}.jsonl").read_text().splitlines()
        verdicts = [v for v in map(json.loads, lines) if v["verdicts"]]
        uncited = [v for v in verdicts if not cited[v["id"]]]
        citing = [v for v in verdicts if cited[v["id"]]]
        brackets = sum("【" in answers[v["id"]]["answer"] for v in uncited)
        unsupported = sum(x == "unsupported" for v in verdicts for x in v["verdicts"])
        in_uncited = sum(x == "unsupported" for v in uncited for x in v["verdicts"])
        sentences = sum(len(v["verdicts"]) for v in citing)
        share = 100 * sum(x == "unsupported" for v in citing for x in v["verdicts"]) / sentences
        show(
            f"judge, {name}",
            f"{len(verdicts)} answers judged",
            f"{len(uncited)} cite no passage the scorer reads, {brackets} of them in full-width brackets",
            f"{in_uncited} of its {unsupported} unsupported sentences are in those",
            f"in answers that cite, {up(share) if name == 'entry-grpo' else down(share)}% unsupported ({share:.4f})",
        )
    show("DeepSeek-V4-Pro on Nebius, this entry's three runs", f"{int(calls)} calls", f"${usd:.2f} ({usd:.4f})")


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
    for section in (score_bounds, same_job, examples, judge, platforms, unshipped_jobs, revisions):
        section()


if __name__ == "__main__":
    main()
