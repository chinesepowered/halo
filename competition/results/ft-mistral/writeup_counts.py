"""Print the numbers the write-up takes from this folder beyond those README.txt already lists, rounded as its
Rounding paragraph says; its section "Counts the write-up derives" names the file and computation behind each.
Standard library only: python3 competition/results/ft-mistral/writeup_counts.py"""

import json
import logging
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
GROUNDED = HERE.parent.parent / "grounded"
BASE = "ministral-fixed/base"
SFT_SAME_JOB = "mistral-grpo-p1c-eval/shipped"
ENTRY = "mistral-grpo-p1c-eval/cand"
TASKS = ("math", "knowledge", "instruction_following", "tool_use")
JUDGES = {"judge-nebius": "deepseek-ai/DeepSeek-V4-Pro-0813", "judge-meta": "muse-spark-1.3"}
# Each judged run by its files' prefix in both judges' folders: who it is, its run folder and its run in the reports.
# DeepSeek-V4-Pro first ran before GRPO pass 1c, when the SFT adapter was the entry, so the SFT adapter's files carry
# the prefix "entry" and the entry's "entry-p1c".
JUDGED_RUNS = {
    "base": ("base", BASE, "base/Ministral-3-8B-Instruct-2512-BF16"),
    "entry": ("SFT adapter", "ministral-tuned-rft", "tuned/adapter"),
    "entry-p1c": ("entry", ENTRY, "cand/cand"),
}
# The runs Muse Spark judged, and the USD per million prompt and completion tokens its run priced calls at
# (judge_attribution.py --price-in and --price-out).
META_RUNS = ("base", "entry-p1c")
META_PRICES = (1.25, 4.25)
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


def verdict_records(folder: str, prefix: str) -> list[dict]:
    """A judge's verdict records of one run, one per answer sent, those it left without a verdict included."""
    path = HERE / f"{folder}/{prefix}_seed0_{JUDGES[folder].replace('/', '_')}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def judge_report(folder: str, prefix: str) -> dict:
    return load(f"{folder}/{prefix}_report.json")["runs"][JUDGED_RUNS[prefix][2]]["judges"][JUDGES[folder]]


def judge() -> None:
    """Each judge run's answers and shares, the base rounded as a baseline and the trained runs as the entry."""
    for folder, judge_model in JUDGES.items():
        for prefix, (name, run, _) in JUDGED_RUNS.items():
            if folder == "judge-meta" and prefix not in META_RUNS:
                continue
            report = judge_report(folder, prefix)
            cited = {r["item_id"]: bool(r["cited"]) for r in load(f"{run}/metrics.json")["items"]["0"]}
            records = verdict_records(folder, prefix)
            judged = [v for v in records if v["verdicts"] is not None]
            left = Counter((v["calls"], v["completion_tokens"]) for v in records if v["verdicts"] is None)
            no_verdict = (
                f"{n} left without a verdict after {calls} calls, {tokens} output tokens"
                for (calls, tokens), n in left.items()
            )
            sentences = [x for v in judged for x in v["verdicts"]]
            unsupported, fully = 100 * report["unsupported"], 100 * report["fully_supported"]
            trained = prefix != "base"
            show(
                f"judge {judge_model}, {name}",
                f"{len(judged)} of {len(records)} answers judged",
                *no_verdict,
                f"{sum(not cited[v['id']] for v in judged)} cite no passage",
                f"{sentences.count('unsupported')} of {len(sentences)} sentences unsupported",
                f"{up(unsupported) if trained else down(unsupported)}% ({unsupported:.4f})",
                f"fully supported {down(fully) if trained else up(fully)}% ({fully:.4f})",
            )


def judge_agreement() -> None:
    """The two judges on the answers both rated: judge_attribution.py report's sentence agreement and Cohen's kappa,
    rounded down, and the sentences they rate apart, by DeepSeek-V4-Pro's verdict and Muse Spark's."""
    for prefix in META_RUNS:
        pair = load(f"judge-meta/{prefix}_two_judges_report.json")["runs"][JUDGED_RUNS[prefix][2]]["agreement"][0]
        first, second = (
            {(v["id"], v["answer_sha256"]): v["verdicts"] for v in verdict_records(folder, prefix) if v["verdicts"]}
            for folder in JUDGES
        )
        splits = Counter(
            verdicts
            for key in sorted(second.keys() & first.keys())
            for verdicts in zip(first[key], second[key], strict=True)
            if verdicts[0] != verdicts[1]
        )
        agreement = 100 * pair["sentence_agreement"]
        show(
            f"both judges, {JUDGED_RUNS[prefix][0]}, the {pair['replies']} answers and {pair['sentences']} sentences"
            " both rated",
            f"sentences agree {down(agreement)}% ({agreement:.4f})",
            f"kappa {down(pair['sentence_kappa'], 2):.2f} ({pair['sentence_kappa']:.4f})",
            f"{sum(splits.values())} split",
            *(f"{n} {ours} for DeepSeek-V4-Pro and {theirs} for Muse Spark" for (ours, theirs), n in splits.items()),
        )


def judge_costs() -> None:
    """Each judge run's calls and estimated USD, to the cent: DeepSeek-V4-Pro's from its reports, Muse Spark's from
    its ledgers at META_PRICES; and the output tokens a call."""
    nebius = {prefix: judge_report("judge-nebius", prefix) for prefix in JUDGED_RUNS}
    earlier = [nebius[prefix] for prefix in ("base", "entry")]
    show(
        "DeepSeek-V4-Pro on Nebius",
        f"the base's and the SFT adapter's runs {sum(r['calls'] for r in earlier)} calls"
        f" ${sum(r['usd'] for r in earlier):.2f} ({sum(r['usd'] for r in earlier):.4f})",
        f"the entry's run {nebius['entry-p1c']['calls']} calls ${nebius['entry-p1c']['usd']:.2f}"
        f" ({nebius['entry-p1c']['usd']:.4f})",
        f"all three {sum(r['calls'] for r in nebius.values())} calls ${sum(r['usd'] for r in nebius.values()):.2f}",
    )
    price_in, price_out = META_PRICES
    calls = usd = 0
    for prefix in META_RUNS:
        ledger = [json.loads(line) for line in (HERE / f"judge-meta/{prefix}_ledger.jsonl").read_text().splitlines()]
        completion = sum(call["completion_tokens"] for call in ledger)
        reasoning = sum(call["reasoning_tokens"] for call in ledger)
        cost = (sum(call["prompt_tokens"] for call in ledger) * price_in + completion * price_out) / 1e6
        report = judge_report("judge-meta", prefix)
        per_call = completion / len(ledger)
        calls += len(ledger)
        usd += cost
        show(
            f"Muse Spark on Meta's API, {JUDGED_RUNS[prefix][0]}",
            f"{len(ledger)} calls in its ledger, {report['calls']} in its report",
            f"${cost:.2f} ({cost:.4f}; the report's {report['usd']:.4f})",
            f"{per_call:.0f} output tokens a call, {100 * reasoning / completion:.1f}% of them reasoning",
            f"{per_call / (nebius[prefix]['completion_tokens'] / nebius[prefix]['calls']):.1f} times DeepSeek-V4-Pro's",
        )
    show("Muse Spark on Meta's API, both runs", f"{calls} calls", f"${usd:.2f} ({usd:.4f})")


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
        judge_agreement,
        judge_costs,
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
