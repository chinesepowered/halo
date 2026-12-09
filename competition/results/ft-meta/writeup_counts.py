"""Print the numbers the write-up takes from this folder beyond those README.txt already lists, rounded as its
Rounding paragraph says; its section "Counts the write-up derives" names the file and computation behind each.
Standard library only: python3 competition/results/ft-meta/writeup_counts.py"""

import json
import logging
import math
import re
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
GROUNDED = HERE.parent.parent / "grounded"
MUSE_JUDGE = "muse-spark-1.3"
PANEL_RUNS = {
    "low": "low/Muse-Glimmer-30B",
    "high": "high/Muse-Glimmer-30B",
    "sftv1": "low/checkpoint-36",
    "sftv2": "ours/checkpoint-81",
    "v2grpo": "ours/v2-grpo",
}
# SFT v2's train_runtime and the GRPO job's seconds come from the team's run records, as the manifest's notes give them.
UNSTAGED_MODAL_SECONDS = {"SFT v2 training": 3921, "GRPO job": 2228}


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
    return load(path)["subsets"]["all"]


def mean(block: dict, metric: str) -> float:
    return block["summary"][metric]["mean"]


def kind_share(block: dict, kind: str, field: str) -> float:
    return 100 * block["kinds"][kind][field]["mean"]


def latency(path: str) -> float:
    return load(path)["run"]["latency"]["mean_seconds"]


def show(label: str, *values: str) -> None:
    logger.info("%s: %s", label, "; ".join(values))


def composition() -> None:
    subsets = load("v2-grpo-eval/ours.summary.json")["subsets"]
    for name in ("standard", "hard"):
        kinds = subsets[name]["kinds"]
        show(f"eval items, {name} ({subsets[name]['items']})", *(f"{kind} {kinds[kind]['items']}" for kind in kinds))
    kinds = subsets["all"]["kinds"]
    show("items that call for the abstention", f"{kinds['near_miss']['items'] + kinds['unanswerable']['items']}")


def shares() -> None:
    low, high = summary("base-eval/low.v2.summary.json"), summary("base-eval/high.v2.summary.json")
    tuned = summary("v2-grpo-eval/ours.summary.json")
    sft_v1, sft_v2 = summary("sft-v1b-eval2/low.v2.summary.json"), summary("sft-v2-eval/ours.summary.json")
    for metric, label in (
        ("sentence_citation_rate", "answer sentences with a citation, %"),
        ("abstain_exact", "abstention items opened with the sentence, %"),
        ("citation_precision", "citation precision, %"),
        ("citation_recall", "citation recall, %"),
    ):
        show(
            label,
            f"base low {up(100 * mean(low, metric))}",
            f"base high {up(100 * mean(high, metric))}",
            f"tuned {down(100 * mean(tuned, metric))}",
        )
    show("content score, base high", f"{up(mean(high, 'content_score'))}")
    show(
        "grounded score seed std",
        f"base high {down(high['summary']['grounded_score']['std'])}",
        f"SFT v1 {up(sft_v1['summary']['grounded_score']['std'])}",
        f"SFT v2 {up(sft_v2['summary']['grounded_score']['std'])}",
    )
    show(
        "latency, s",
        f"base high {down(latency('base-eval/high.v2.summary.json'), 2):.2f}",
        f"SFT v1 {up(latency('sft-v1b-eval2/low.v2.summary.json'), 2):.2f}",
        f"SFT v2 {up(latency('sft-v2-eval/ours.summary.json'), 2):.2f}",
    )
    show(
        "SFT v1",
        f"content {down(mean(sft_v1, 'content_score'))}",
        f"tokens {up(mean(sft_v1, 'mean_output_tokens'))}",
        f"near-miss abstained {down(kind_share(sft_v1, 'near_miss', 'correct'))}",
    )
    show(
        "SFT v2",
        f"content {down(mean(sft_v2, 'content_score'))}",
        f"tokens {up(mean(sft_v2, 'mean_output_tokens'))}",
        f"near-miss abstained {down(kind_share(sft_v2, 'near_miss', 'correct'))}",
        f"bridge correct and well formed {down(kind_share(sft_v2, 'bridge', 'strict'))}",
        f"conflict {down(kind_share(sft_v2, 'conflict', 'strict'))}",
    )
    show(
        "base low by kind",
        f"bridge correct {up(kind_share(low, 'bridge', 'correct'))}",
        f"conflict correct {up(kind_share(low, 'conflict', 'correct'))}",
        f"bridge correct and well formed {up(kind_share(low, 'bridge', 'strict'))}",
        f"conflict {up(kind_share(low, 'conflict', 'strict'))}",
        f"unanswerable abstained {up(kind_share(low, 'unanswerable', 'correct'))}",
        f"near-miss abstained {up(kind_share(low, 'near_miss', 'correct'))}",
    )
    show(
        "base high by kind, correct and well formed",
        f"bridge {up(kind_share(high, 'bridge', 'strict'))}",
        f"conflict {up(kind_share(high, 'conflict', 'strict'))}",
    )
    show(
        "tuned by kind",
        f"bridge correct and well formed {down(kind_share(tuned, 'bridge', 'strict'))}",
        f"conflict {down(kind_share(tuned, 'conflict', 'strict'))}",
        f"unanswerable abstained {down(kind_share(tuned, 'unanswerable', 'correct'))}",
        f"near-miss abstained {down(kind_share(tuned, 'near_miss', 'correct'))}",
    )
    rise = mean(tuned, "content_score") - mean(low, "content_score")
    show("content score rise, base low to tuned", f"{down(rise)} (from {rise:.4f})")


def fresh() -> None:
    low, high, tuned = (summary(f"fresh/{step}.summary.json") for step in ("low", "high", "ours"))
    show(
        "fresh content score",
        f"base low {up(mean(low, 'content_score'))}",
        f"base high {up(mean(high, 'content_score'))}",
        f"tuned {down(mean(tuned, 'content_score'))}",
    )
    show("fresh output tokens, base low", f"{down(mean(low, 'mean_output_tokens'))}")
    items = sum(low["kinds"][kind]["items"] for kind in ("near_miss", "unanswerable"))
    gap = 3 * items * (mean(low, "abstain_exact") - mean(tuned, "abstain_exact"))
    show(
        "fresh abstention",
        f"{items} items",
        f"base low {up(100 * mean(low, 'abstain_exact'))}",
        f"tuned {down(100 * mean(tuned, 'abstain_exact'))}",
        f"replies apart {gap:.2f} of {3 * items}",
    )
    show(
        "fresh citations",
        f"precision base low {up(100 * mean(low, 'citation_precision'))}",
        f"tuned {down(100 * mean(tuned, 'citation_precision'))}",
        f"recall base low {up(100 * mean(low, 'citation_recall'))}",
        f"tuned {down(100 * mean(tuned, 'citation_recall'))}",
    )
    moves = []
    for side in ("low", "high"):
        kept = load(f"fresh/job/bootstrap_base-{side}_vs_entry_200.json")["metrics"]["grounded_score"]["difference"]
        dropped = load(f"fresh/bootstrap_base-{side}_vs_entry.json")["metrics"]["grounded_score"]["difference"]
        moves.append(f"lead over base {side} moves {abs(kept - dropped):.3f}")
    show("dropped fresh item", *moves)


def general() -> None:
    base = load("general/general-base/metrics.json")["summary"]
    tuned = load("general/general-v2-grpo/metrics.json")["summary"]
    tasks = ("math", "knowledge", "instruction_following", "tool_use")
    show("general check seed std, base", *(f"{task} {down(100 * base[task]['std'])}" for task in tasks))
    show("general check seed std, tuned", *(f"{task} {up(100 * tuned[task]['std'])}" for task in tasks))


def judges() -> None:
    runs = {"low": "low/Muse-Glimmer-30B", "high": "high/Muse-Glimmer-30B", "v2grpo": "ours/v2-grpo"}
    deepseek = "deepseek-ai/DeepSeek-V4-Pro-0813"
    fully = []
    calls = usd = 0.0
    for name, run in runs.items():
        verdicts = load(f"judge-nebius/{name}_report.json")["runs"][run]["judges"][deepseek]
        share = 100 * verdicts["fully_supported"]
        fully.append(f"{name} {down(share) if name == 'v2grpo' else up(share)} of {verdicts['replies']} answers")
        calls += verdicts["calls"]
        usd += verdicts["usd"]
    show("DeepSeek-V4-Pro, answers fully supported", *fully)
    show("DeepSeek-V4-Pro on Nebius, this entry's three runs", f"{int(calls)} calls", f"${usd:.2f}")
    agreements, kappas = [], []
    for name, run in runs.items():
        for pair in load(f"judge-nebius/{name}_with_panel_report.json")["runs"][run]["agreement"]:
            agreements.append(100 * pair["fully_supported_agreement"])
            kappas.append(pair["fully_supported_kappa"])
    show(
        "judge agreement on fully supported answers, all pairs of four judges",
        f"{min(agreements):.1f}% to {max(agreements):.1f}%",
        f"kappa {min(kappas):.2f} to {max(kappas):.2f}",
    )
    unparsed, prices, gaps = [], [], []
    for name, run in runs.items():
        for judge, verdicts in load(f"judge/{name}_panel_report.json")["runs"][run]["judges"].items():
            unparsed.append(verdicts["unparsed"])
            if judge != "muse-spark-1.3":
                prices.append(verdicts["usd"])
            tuned_side = name == "v2grpo"
            fully = (down if tuned_side else up)(100 * verdicts["fully_supported"])
            unsupported = (up if tuned_side else down)(100 * verdicts["unsupported"])
            show(f"panel judge {judge}, {name}", f"fully supported {fully}", f"unsupported {unsupported}")
    for judge, verdicts in load("judge/v2grpo_panel_report.json")["runs"]["ours/v2-grpo"]["judges"].items():
        high = load("judge/high_panel_report.json")["runs"]["high/Muse-Glimmer-30B"]["judges"][judge]
        gaps.append(up(100 * verdicts["unsupported"]) - down(100 * high["unsupported"]))
    show("unsupported share, tuned minus base high, rounded values", f"at most {max(gaps):.1f}")
    show(
        "panel judges",
        f"most unparsed in a run {max(unparsed)}",
        f"OpenRouter cost per run ${min(prices):.2f} to ${max(prices):.2f}",
    )


def judge_costs() -> None:
    openrouter, muse = [], []
    for name, run in PANEL_RUNS.items():
        for judge, verdicts in load(f"judge/{name}_panel_report.json")["runs"][run]["judges"].items():
            (muse if judge == MUSE_JUDGE else openrouter).append(verdicts)
    prices = [verdicts["usd"] for verdicts in openrouter]
    show(
        f"OpenRouter's two judges over the {len(PANEL_RUNS)} panel runs ({', '.join(PANEL_RUNS)})",
        f"${min(prices):.2f} to ${max(prices):.2f} per judge and run",
        f"${sum(prices):.2f} in all",
    )
    show(
        "Muse Spark on Meta's API over the same runs",
        f"{sum(v['calls'] for v in muse)} calls",
        f"{sum(v['prompt_tokens'] + v['completion_tokens'] for v in muse)} tokens",
        f"${sum(v['usd'] for v in muse):.2f}",
    )


def training_rows() -> None:
    sft = load("rows/sft_train_v2.jsonl.report.json")
    grpo = load("rows/grpo_train_v2.jsonl.report.json")
    show(
        "SFT v2 rows",
        f"{sft['items']} pool items",
        f"{sft['items'] - sft['qualifying_replies_per_item']['0']} with a qualifying reply",
        f"{sft['whitecircle']['chosen']} picks checked by White Circle",
        f"mean characters {sft['mean_characters']['chosen']} picked, {sft['mean_characters']['every_reply']} all",
    )
    show(
        "GRPO rows",
        f"{grpo['whitecircle_checks']} White Circle checks",
        f"keep {grpo['settings']['keep']}",
        f"min spread {grpo['settings']['min_spread']}",
    )
    samples = re.search(r'"--samples", type=int, default=(\d+)', (GROUNDED / "sample_grpo.py").read_text())
    show("GRPO samples per item, sample_grpo.py --samples default", samples.group(1))


def platforms() -> None:
    jobs = {
        "base-eval/outcome.json": "function_seconds",
        "base-eval-medium/outcome.json": "function_seconds",
        "sft-v2-eval/outcome.json": "function_seconds",
        "v2-grpo-eval/outcome.json": "function_seconds",
        "general/general-base/outcome.json": "function_seconds",
        "general/general-v2-grpo/outcome.json": "function_seconds",
        "fresh/job/meta.json": "seconds",
        "retrain/eval_meta.json": "seconds",
    }
    show("Modal job seconds, one H200 each", *(f"{path} {load(path)[field]}" for path, field in jobs.items()))
    staged = sum(load(path)[field] for path, field in jobs.items() if not path.startswith("retrain/"))
    recorded = staged + sum(UNSTAGED_MODAL_SECONDS.values())
    retrain = load("retrain/train_meta.json")["seconds"] + load("retrain/eval_meta.json")["seconds"]
    show(
        "Modal recorded times before the retrain check",
        f"staged jobs {staged:.1f} s",
        *(f"{name} {seconds} s" for name, seconds in UNSTAGED_MODAL_SECONDS.items()),
        f"{recorded:.1f} s, {recorded / 3600:.2f} hours",
        f"the retrain check {retrain} s, {retrain / 3600:.2f} hours",
    )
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
    pacing = (GROUNDED / "whitecircle_pacing.py").read_text()
    show(
        "White Circle pacing, whitecircle_pacing.py",
        re.search(r"DEFAULT_RATE = [\d.]+", pacing).group(0),
        re.search(r"at most about [\d.]+ accepted a second", pacing).group(0),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    for section in (composition, shares, fresh, general, judges, judge_costs, training_rows, platforms):
        section()


if __name__ == "__main__":
    main()
