"""Print the numbers the write-up takes from this folder beyond those README.txt already lists, rounded as its
Rounding paragraph says; its section "Counts the write-up derives" names the file and computation behind each.
Standard library only: python3 competition/results/ft-mistral/writeup_counts.py"""

import json
import logging
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
GROUNDED = HERE.parent.parent / "grounded"
BASE = "ministral-fixed/base"
SFT_SAME_JOB = "mistral-grpo-p1c-eval/shipped"
ENTRY = "mistral-grpo-p1c-eval/cand"
TASKS = ("math", "knowledge", "instruction_following", "tool_use")
JUDGE = "deepseek-ai/DeepSeek-V4-Pro-0813"
# Each judged run by its files' prefix in judge-nebius/: who it is, its run folder and its run in the report. The
# judge ran before GRPO pass 1c, when the SFT adapter was the entry, so its files carry the prefix "entry".
JUDGED_RUNS = {
    "base": ("base", BASE, "base/Ministral-3-8B-Instruct-2512-BF16"),
    "entry": ("SFT adapter", "ministral-tuned-rft", "tuned/adapter"),
}
SHARES = (
    ("content_score", "content score", 1),
    ("answerable_correct", "answerable items correct, %", 100),
    ("abstain_exact", "exact abstention, %", 100),
    ("abstain_anywhere", "the sentence anywhere in the reply, %", 100),
    ("citation_precision", "citation precision, %", 100),
    ("citation_recall", "citation recall, %", 100),
    ("format_ok", "format compliance, %", 100),
)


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


def summary_file(run: str) -> str:
    """The eval_report.py summary beside a run's metrics.json folder."""
    return f"{run}.summary.json"


def records(run: str) -> list[dict]:
    """Every per-item record of a run's metrics.json, all seeds."""
    return [record for seed in load(f"{run}/metrics.json")["items"].values() for record in seed]


def show(label: str, *values: str) -> None:
    logger.info("%s: %s", label, "; ".join(values))


def composition() -> None:
    kinds = load(summary_file(ENTRY))["subsets"]["all"]["kinds"]
    show("eval items by kind", *(f"{kind} {kinds[kind]['items']}" for kind in kinds))
    always = 100 * 0.5 * (1.0 + 0.0)
    show("grounded score when one half is always right and the other always wrong", f"at most {always:.0f}")


def table() -> None:
    """The results table: the base and the SFT adapter round as baselines, the entry against itself."""
    blocks = {run: load(summary_file(run))["subsets"]["all"] for run in (BASE, SFT_SAME_JOB, ENTRY)}
    for metric, label, scale in SHARES:
        show(
            label,
            f"base {up(scale * blocks[BASE]['summary'][metric]['mean'])}",
            f"SFT adapter {up(scale * blocks[SFT_SAME_JOB]['summary'][metric]['mean'])}",
            f"entry {down(scale * blocks[ENTRY]['summary'][metric]['mean'])}",
        )
    show(
        "grounded score seed std",
        f"base {down(blocks[BASE]['summary']['grounded_score']['std'])}",
        f"SFT adapter {down(blocks[SFT_SAME_JOB]['summary']['grounded_score']['std'])}",
        f"entry {up(blocks[ENTRY]['summary']['grounded_score']['std'])}",
    )
    latency = {run: load(summary_file(run))["run"]["latency"] for run in (BASE, ENTRY)}
    show(
        "latency probe, output tokens per second",
        f"base {math.ceil(latency[BASE]['output_tokens_per_second'])}",
        f"entry {math.floor(latency[ENTRY]['output_tokens_per_second'])}",
    )


def abstentions() -> None:
    for run, name in ((BASE, "base"), (SFT_SAME_JOB, "SFT adapter in the entry's job"), (ENTRY, "entry")):
        rows = records(run)
        refusals = [r for r in rows if not r["answerable"]]
        near_miss = [r for r in refusals if r["kind"] == "near_miss"]
        answerable = [r for r in rows if r["answerable"]]
        bridge = [r for r in answerable if r["kind"] == "bridge"]
        show(
            f"{name}, the {len(refusals)} replies to abstention items",
            f"{sum(r['abstained'] for r in refusals)} open with the sentence",
            f"{sum(r['abstained_anywhere'] and not r['abstained'] for r in refusals)} hold it in another form",
            f"{sum(not r['abstained_anywhere'] for r in refusals)} hold no form of it",
        )
        show(
            f"{name}, the {len(near_miss)} replies to near-miss items",
            f"{sum(r['abstained'] for r in near_miss)} open with the sentence",
            f"{sum(r['abstained_anywhere'] for r in near_miss)} hold it in some form",
            f"{sum(r['abstained'] and not r['format_ok'] and not r['cited'] for r in near_miss)} of the openings add"
            " a sentence that cites nothing",
        )
        show(
            f"{name}, answerable replies opening with the abstention sentence",
            f"{sum(r['abstained'] for r in answerable)} of {len(answerable)}",
            f"bridge {sum(r['abstained'] for r in bridge)} of {len(bridge)}",
        )


def lenient() -> None:
    """The content score with the abstention sentence anywhere in a reply counted as a decline, the base rounded as
    the entry's baseline, and the answerable replies behind the entry's lead."""
    replies, scores = {}, {}
    for run in (BASE, ENTRY):
        items = load(f"{run}/metrics.json")["items"]
        per_seed = []
        for rows in items.values():
            answerable = [r for r in rows if r["answerable"]]
            abstention = [r for r in rows if not r["answerable"]]
            per_seed.append(
                100
                * 0.5
                * (
                    sum(bool(r["correct"]) for r in answerable) / len(answerable)
                    + sum(bool(r["abstained_anywhere"]) for r in abstention) / len(abstention)
                )
            )
        scores[run] = statistics.fmean(per_seed)
        replies[run] = {(seed, r["item_id"]): r for seed, rows in items.items() for r in rows if r["answerable"]}
    base, entry = replies[BASE], replies[ENTRY]
    gained = [key for key in base if entry[key]["correct"] and not base[key]["correct"]]
    lost = [key for key in base if base[key]["correct"] and not entry[key]["correct"]]
    show(
        "lenient score: the content score with the sentence anywhere counted as a decline",
        f"base {up(scores[BASE])} ({scores[BASE]:.4f})",
        f"entry {down(scores[ENTRY])} ({scores[ENTRY]:.4f})",
    )
    show(
        f"the {len(base)} answerable replies",
        f"the entry correct where the base is not {len(gained)}",
        f"of them the base holding the abstention sentence {sum(bool(base[k]['abstained_anywhere']) for k in gained)}",
        f"the base correct where the entry is not {len(lost)}",
    )


def judge() -> None:
    calls = usd = 0.0
    for prefix, (name, run, label) in JUDGED_RUNS.items():
        report = load(f"judge-nebius/{prefix}_report.json")["runs"][label]["judges"][JUDGE]
        calls += report["calls"]
        usd += report["usd"]
        cited = {r["item_id"]: bool(r["cited"]) for r in load(f"{run}/metrics.json")["items"]["0"]}
        lines = (HERE / f"judge-nebius/{prefix}_seed0_{JUDGE.replace('/', '_')}.jsonl").read_text().splitlines()
        verdicts = [v for v in map(json.loads, lines) if v["verdicts"]]
        show(
            f"judge, {name}",
            f"{len(verdicts)} answers judged",
            f"{sum(not cited[v['id']] for v in verdicts)} cite no passage",
        )
    show("DeepSeek-V4-Pro on Nebius, the base's and the SFT adapter's runs", f"{int(calls)} calls", f"${usd:.2f}")


def _item_values(run: dict, metric: str) -> dict[str, float]:
    """Each item's value averaged over seeds, as general_check.py compare takes it."""
    values = defaultdict(list)
    for scores in run["items"].values():
        for score in scores:
            if metric in TASKS:
                if score["task"] == metric:
                    values[score["item_id"]].append(float(score["correct"]))
            else:
                values[score["item_id"]].append(float(score["output_tokens"]))
    return {item: statistics.fmean(v) for item, v in values.items()}


def general() -> None:
    """The entry's general check: each change and its paired standard error from metrics.json, as compare.txt gives
    them to the nearest tenth, rounded here against the entry."""
    base, tuned = (load(f"general/mistral-grpo-p1c-general/{side}/metrics.json") for side in ("base", "tuned"))
    cells = []
    for task in TASKS:
        before, after = _item_values(base, task), _item_values(tuned, task)
        differences = [100 * (after[item] - before[item]) for item in before]
        delta = statistics.fmean(differences)
        error = statistics.stdev(differences) / math.sqrt(len(differences))
        change = f"{down(delta):+.1f}" if delta else "0.0"
        cells.append(f"{task} {change} ({up(error) if delta > 0 else down(error)}; {delta:.4f}, {error:.4f})")
    show("the entry's general check, change and paired standard error", *cells)


def recipe() -> None:
    """The SFT recipe's epochs and conversations per optimizer step, which the manifest does not state."""
    text = (GROUNDED / "sft-ministral3-8b-grounded-lora.yaml").read_text(encoding="utf-8")
    keys = ("num_train_epochs", "gradient_accumulation_steps", "per_device_train_batch_size", "learning_rate", "seed")
    show("SFT recipe", *(re.search(rf"^{key}: (\S+)", text, re.MULTILINE).group(0) for key in keys))


def rewards() -> None:
    """The range of grpo_rewards.correctness, from its credit constants."""
    source = (GROUNDED / "grpo_rewards.py").read_text(encoding="utf-8")
    credit = {name: float(value) for name, value in re.findall(r"^([A-Z_]+) = ([\d.]+)$", source, re.MULTILINE)}
    answered = (
        credit["CORRECT_CREDIT"] + credit["FORMAT_CREDIT"] + credit["PRECISION_WEIGHT"] + credit["RECALL_WEIGHT"]
    )
    show(
        "GRPO reward, grpo_rewards.correctness",
        f"a correct, well-formed answer at most {answered:.1f}",
        f"an answer with a citation fault {credit['CITATION_FAILURE_CREDIT']}",
        f"the exact abstention {credit['ABSTENTION_CREDIT']}, or 1.0 when well formed",
        "anything else 0",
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
    pins = []
    for script in ("build_general_items.py", "build_replay_prompts.py"):
        source = (GROUNDED / script).read_text(encoding="utf-8")
        pins += re.findall(r'"([\w.-]+/[\w.-]+)",\s*"([0-9a-f]{40})"', source)
    tulu = re.search(r'TULU_REVISION = "([0-9a-f]{40})"', (GROUNDED / "build_replay_prompts.py").read_text())
    show(
        "pinned dataset revisions",
        *(f"{repo} {sha[:8]}" for repo, sha in pins),
        f"allenai/tulu-3-sft-mixture {tulu.group(1)[:8]}",
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    for section in (
        composition,
        table,
        abstentions,
        lenient,
        judge,
        general,
        recipe,
        rewards,
        platforms,
        unshipped_jobs,
        revisions,
    ):
        section()


if __name__ == "__main__":
    main()
