"""Print the numbers the write-up and the labels of manifest points 35 and 36 take from this folder beyond those
README.txt already lists, rounded as its Rounding paragraph says; its section "Counts the write-up derives" and the
label lines under points 35 and 36 name the file and computation behind each. Standard library only:
python3 competition/results/ft-nemotron/writeup_counts.py"""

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
BASE_OFF = "partner-base-nemotron"
BASE_ON = "partner-base-nemotron-think"
TUNED = "nemotron-tuned-replay-2ep"
TASKS = ("math", "knowledge", "instruction_following", "tool_use")
JUDGE = "deepseek-ai/DeepSeek-V4-Pro-0813"
JUDGED_RUNS = {
    "base-think-off": (BASE_OFF, "default/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"),
    "base-think-on": (BASE_ON, "on/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"),
    "entry": (TUNED, "tuned/adapter"),
}
# The keyword check: a reply's first sentence, up to its first . ! or ?, declines when it matches DECLINE.
FIRST_SENTENCE = re.compile(r"^(.*?[.!?])(\s|$)", re.S)
DECLINE = re.compile(
    r"\b(do(es)? not|don't|doesn't|not (explicitly )?(state|specif|mention|provide|include|contain|give|say|list|"
    r"indicate|answer)|no (information|mention|specific|details?|data)|cannot|unable to|not available|isn't|is not)\b",
    re.I,
)
GRPO_LEADS = {
    "pass 1": "grpo/bootstrap/p1b_vs_shipped-samejob.json",
    "pass 2": "grpo/bootstrap/p2_vs_shipped-samejob.json",
    "pass 2, fresh items": "grpo/bootstrap/p2_vs_fresh-shipped-samejob.json",
}
OTHER_MODAL_JOBS = ("fresh/job/meta.json", "retrain/train_meta.json", "retrain/eval_meta.json")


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


def summary(path: str, subset: str = "all") -> dict:
    return load(path)["subsets"][subset]


def mean(block: dict, metric: str) -> float:
    return block["summary"][metric]["mean"]


def records(run: str) -> list[dict]:
    """Every per-item record of a run's metrics.json, all seeds."""
    return [record for seed in load(f"{run}/metrics.json")["items"].values() for record in seed]


def show(label: str, *values: str) -> None:
    logger.info("%s: %s", label, "; ".join(values))


def answerable_misses(run: str) -> Counter:
    """Why each reply to an answerable item misses, in the scorer's order of checks."""
    reasons = Counter()
    for record in records(run):
        if not record["answerable"] or record["correct"]:
            continue
        if record["abstained"]:
            reasons["abstaining"] += 1
        elif not record["contains_gold"]:
            reasons["lacking the gold answer"] += 1
        elif not record["cited"]:
            reasons["holding the gold answer, citing no passage"] += 1
        elif record["invalid_cited"]:
            reasons["holding the gold answer, citing a missing id"] += 1
        else:
            reasons["holding the gold answer, citing no gold passage"] += 1
    return reasons


def abstention_replies(run: str) -> Counter:
    """How each reply to an item that calls for the abstention opens or cites."""
    kinds = Counter()
    for record in records(run):
        if record["answerable"]:
            continue
        if record["abstained"]:
            kinds["opening with the sentence"] += 1
        elif record["abstained_anywhere"]:
            kinds["giving the sentence later"] += 1
        elif record["cited"]:
            kinds["without the sentence, citing a passage"] += 1
        else:
            kinds["without the sentence, citing nothing"] += 1
    return kinds


def composition() -> None:
    subsets = load(f"{TUNED}/tuned.summary.json")["subsets"]
    for name in ("standard", "hard"):
        kinds = subsets[name]["kinds"]
        show(f"eval items, {name} ({subsets[name]['items']})", *(f"{kind} {kinds[kind]['items']}" for kind in kinds))


def eval_counts() -> None:
    off = [r for r in records(BASE_OFF) if r["answerable"]]
    show(
        "thinking-off base, replies to answerable items",
        f"{len(off)} in all",
        f"{sum(not r['cited'] for r in off)} cite no passage",
        f"{sum(bool(r['cited']) for r in off)} cite one",
    )
    for run in (BASE_ON, TUNED):
        misses = answerable_misses(run)
        holding = sum(n for reason, n in misses.items() if reason.startswith("holding"))
        show(
            f"{run}, misses on answerable items ({sum(misses.values())}, {holding} holding the gold answer)",
            *(f"{n} {reason}" for reason, n in misses.most_common()),
        )
        replies = abstention_replies(run)
        show(
            f"{run}, replies to abstention items ({replies['opening with the sentence']} opening with the sentence, "
            f"{sum(replies.values()) - replies['opening with the sentence']} others)",
            *(f"{n} {kind}" for kind, n in replies.items()),
        )
    one_epoch = [r for r in records("nemotron-tuned-replay") if not r["answerable"]]
    wrong = [r for r in one_epoch if not (r["correct"] and r["format_ok"])]
    show(
        "one-epoch replay run, wrong replies to abstention items",
        f"{len(wrong)}",
        f"{sum(not r['abstained'] for r in wrong)} without the sentence",
    )


def eval_shares() -> None:
    off, on, tuned = (
        summary(f"{run}/{step}.summary.json")
        for run, step in ((BASE_OFF, "default"), (BASE_ON, "on"), (TUNED, "tuned"))
    )
    for metric, label in (
        ("gold_containment", "answerable replies holding the gold answer, %"),
        ("sentence_citation_rate", "answer sentences with a citation, %"),
    ):
        show(
            label,
            f"base off {up(100 * mean(off, metric))}",
            f"base on {up(100 * mean(on, metric))}",
            f"tuned {down(100 * mean(tuned, metric))}",
        )
    show(
        "wrong abstentions on answerable items, %",
        f"base off {down(100 * mean(off, 'false_abstain'))}",
        f"base on {down(100 * mean(on, 'false_abstain'))}",
        f"tuned {up(100 * mean(tuned, 'false_abstain'))}",
    )
    show(
        "base with thinking on",
        f"content {up(mean(on, 'content_score'))}",
        f"answerable correct {up(100 * mean(on, 'answerable_correct'))}",
        f"exact abstention {up(100 * mean(on, 'abstain_exact'))}",
        f"precision {up(100 * mean(on, 'citation_precision'))}",
        f"recall {up(100 * mean(on, 'citation_recall'))}",
        f"seed std {down(on['summary']['grounded_score']['std'])}",
    )
    show(
        "near-miss correct and well formed, %",
        f"base off {up(100 * off['kinds']['near_miss']['strict']['mean'])}",
        f"base on {up(100 * on['kinds']['near_miss']['strict']['mean'])}",
        f"tuned {down(100 * tuned['kinds']['near_miss']['strict']['mean'])}",
    )
    for subset in ("hard", "standard"):
        base_on = summary(f"{BASE_ON}/on.summary.json", subset)
        entry = summary(f"{TUNED}/tuned.summary.json", subset)
        show(
            f"grounded score, {subset} items",
            f"base on {up(mean(base_on, 'grounded_score'))}",
            f"tuned {down(mean(entry, 'grounded_score'))}",
        )
    ratio = mean(on, "mean_output_tokens") / mean(tuned, "mean_output_tokens")
    show("thinking-on tokens over tuned tokens", f"{ratio:.2f}, {math.floor(ratio)} rounded down")


def judge() -> None:
    calls = usd = 0.0
    for name, (run, label) in JUDGED_RUNS.items():
        report = load(f"judge-nebius/{name}_report.json")["runs"][label]["judges"][JUDGE]
        calls += report["calls"]
        usd += report["usd"]
        cited = {r["item_id"]: bool(r["cited"]) for r in load(f"{run}/metrics.json")["items"]["0"]}
        verdicts = [
            json.loads(line)
            for line in (HERE / f"judge-nebius/{name}_seed0_{JUDGE.replace('/', '_')}.jsonl").read_text().splitlines()
        ]
        uncited = [v for v in verdicts if not cited[v["id"]]]
        citing = [v for v in verdicts if cited[v["id"]] and v["verdicts"]]
        unsupported = sum(x == "unsupported" for v in verdicts if v["verdicts"] for x in v["verdicts"])
        in_uncited = sum(x == "unsupported" for v in uncited if v["verdicts"] for x in v["verdicts"])
        sentences = sum(len(v["verdicts"]) for v in citing)
        share = 100 * sum(x == "unsupported" for v in citing for x in v["verdicts"]) / sentences
        fully = 100 * report["fully_supported"]
        show(
            f"judge, {name}",
            f"{len(verdicts)} answers judged",
            f"{len(uncited)} cite no passage",
            f"{in_uncited} of its {unsupported} unsupported sentences are in those",
            f"in answers that cite, {up(share) if name == 'entry' else down(share)}% unsupported ({share:.4f})",
            f"fully supported {down(fully) if name == 'entry' else up(fully)}",
        )
    show("DeepSeek-V4-Pro on Nebius, this entry's three runs", f"{int(calls)} calls", f"${usd:.2f}")


def fresh() -> None:
    off, on, tuned = (summary(f"fresh/{step}.summary.json") for step in ("off", "on", "tuned"))
    show(
        "fresh content score",
        f"base off {up(mean(off, 'content_score'))}",
        f"base on {up(mean(on, 'content_score'))}",
        f"tuned {down(mean(tuned, 'content_score'))}",
    )
    items = sum(tuned["kinds"][kind]["items"] for kind in ("near_miss", "unanswerable"))
    show(
        "fresh abstention",
        f"{items} items",
        f"base on {up(100 * mean(on, 'abstain_exact'))}",
        f"tuned {down(100 * mean(tuned, 'abstain_exact'))}",
        f"near-miss opened with the sentence: base on {up(100 * on['kinds']['near_miss']['correct']['mean'])}, "
        f"tuned {down(100 * tuned['kinds']['near_miss']['correct']['mean'])}",
    )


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
    for folder in ("nemotron-general-replay-2ep", "nemotron-general", "nemotron-general-replay"):
        base, tuned = (load(f"{folder}/{side}/metrics.json") for side in ("base", "tuned"))
        cells = []
        for task in TASKS:
            before, after = _item_values(base, task), _item_values(tuned, task)
            differences = [100 * (after[item] - before[item]) for item in before]
            delta = statistics.fmean(differences)
            error = statistics.stdev(differences) / math.sqrt(len(differences))
            cells.append(f"{task} {down(delta):+.1f} ({up(error) if delta > 0 else down(error)})")
        show(f"{folder}, change and paired standard error", *cells)
    first_base, first_tuned = (load(f"nemotron-general/{side}/metrics.json") for side in ("base", "tuned"))
    lengths = [
        statistics.fmean(
            r["output_tokens"] for seed in run["items"].values() for r in seed if r["task"] == "knowledge"
        )
        for run in (first_base, first_tuned)
    ]
    show("first run, MMLU reply tokens", f"base {up(lengths[0])}", f"tuned {down(lengths[1])}")
    for side in ("base", "tuned"):
        tool = [
            r
            for seed in load(f"nemotron-general-replay-2ep/{side}/metrics.json")["items"].values()
            for r in seed
            if r["task"] == "tool_use"
        ]
        show(
            f"entry's general check, {side}, tool replies",
            f"{len(tool)}",
            f"{sum(not r['parsed'] for r in tool)} without a call",
            f"{sum(bool(r['parsed']) and not r['correct'] for r in tool)} calls with wrong arguments",
        )


def platforms() -> None:
    state = load("retrain/shipped_sft_trainer_state.json")
    last = max((entry for entry in state["log_history"] if "train_runtime" in entry), key=lambda e: e["step"])
    show("shipped run, trainer time", f"step {last['step']}: {last['train_runtime']:.0f} s")
    show(
        "Modal job seconds, one H200 each",
        f"fresh items {load('fresh/job/meta.json')['seconds']}",
        f"retrain eval {load('retrain/eval_meta.json')['seconds']}",
    )
    calls = tokens = 0
    for line in (HERE / "fresh/set/usage.jsonl").read_text(encoding="utf-8").splitlines():
        call = json.loads(line)
        if call["service"] == "nebius":
            calls += 1
            tokens += call["prompt_tokens"] + call["completion_tokens"]
    show("Nebius, GLM-5.3 writing the fresh items", f"{calls} calls", f"{tokens} tokens")


def answers(run: str) -> dict[tuple[str, str], str]:
    """Each saved reply's answer in a run's replies_seed<N>.jsonl, by item id and seed."""
    found = {}
    for path in sorted((HERE / run).glob("replies_seed*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            reply = json.loads(line)
            found[(reply["id"], str(reply["seed"]))] = reply["answer"] or ""
    return found


def keyword_check() -> None:
    for run in (BASE_OFF, TUNED):
        replies = answers(run)
        kinds = Counter()
        for seed, scores in load(f"{run}/metrics.json")["items"].items():
            for record in scores:
                if record["answerable"]:
                    continue
                if record["abstained"]:
                    kinds["opening with the sentence"] += 1
                    continue
                answer = replies[(record["item_id"], seed)].strip()
                first = FIRST_SENTENCE.match(answer)
                declines = DECLINE.search(first.group(1) if first else answer)
                kinds["declining in its own words" if declines else "answering"] += 1
        show(
            f"{run}, keyword check on its {sum(kinds.values())} replies to abstention items",
            f"{kinds['opening with the sentence'] + kinds['declining in its own words']} declining in any wording",
            *(f"{n} {kind}" for kind, n in kinds.items()),
        )


def _score(run: str, counted, *, well_formed: bool = True) -> float:
    """A run's grounded score, or its content score without ``well_formed``, with every reply ``counted`` picks scored
    right: each seed's two halves as scoring.summarize takes them, then the mean over seeds."""
    per_seed = []
    for scores in load(f"{run}/metrics.json")["items"].values():
        shares = []
        for answerable in (True, False):
            rows = [r for r in scores if r["answerable"] == answerable]
            right = [counted(r) or (r["correct"] and (r["format_ok"] or not well_formed)) for r in rows]
            shares.append(sum(right) / len(rows))
        per_seed.append(50 * sum(shares))
    return statistics.fmean(per_seed)


def bounds() -> None:
    limit = load(f"{BASE_ON}/on.summary.json")["run"]["sampling"]["max_tokens"]
    as_scored, capped = _score(BASE_ON, lambda r: False), _score(BASE_ON, lambda r: r["output_tokens"] >= limit)
    show(
        f"thinking-on base, its replies cut at {limit} tokens counted correct and well formed",
        f"{sum(r['output_tokens'] >= limit for r in records(BASE_ON))} replies",
        f"grounded {up(as_scored)} ({as_scored:.4f}), at most {up(capped)} ({capped:.4f})",
    )
    content = _score(BASE_ON, lambda r: False, well_formed=False)
    later_or_uncited = _score(
        BASE_ON, lambda r: not r["answerable"] and (r["abstained_anywhere"] or not r["cited"]), well_formed=False
    )
    every = _score(BASE_ON, lambda r: not r["answerable"], well_formed=False)
    show(
        "thinking-on base's content score, its replies to abstention items counted as declines",
        f"none {up(content)} ({content:.4f})",
        f"those giving the sentence later or citing nothing {up(later_or_uncited)} ({later_or_uncited:.4f})",
        f"all {up(every)} ({every:.4f})",
        f"the tuned model's content score {down(mean(summary(f'{TUNED}/tuned.summary.json'), 'content_score'))}",
    )


def earlier_rule() -> None:
    job = mean(summary(f"{BASE_ON}/job/on.summary.json"), "grounded_score")
    entry = mean(summary(f"{TUNED}/tuned.summary.json"), "grounded_score")
    show(
        "grounded score under the scorer before 5713b61, as the jobs' own summaries hold it",
        f"thinking-on base {up(job)} ({job:.4f})",
        f"tuned {down(entry)} ({entry:.4f})",
    )


def grpo_round() -> None:
    for name, path in GRPO_LEADS.items():
        score = load(path)["metrics"]["grounded_score"]
        low, high = score["difference_ci"]
        show(
            f"GRPO {name} minus the entry in one job, rounded up",
            f"{up(score['difference']):+.1f} ({up(low):.1f} to {up(high):.1f})",
            f"{score['ours']:.4f} against {score['base']:.4f}",
        )
    apps = load("grpo/modal_billing.json")["apps"]
    seconds = sum(load(f"grpo/runs/{app['label']}/meta.json")["seconds"] for app in apps)
    other = sum(load(path)["seconds"] for path in OTHER_MODAL_JOBS)
    show(
        "Modal, one H200 a job",
        f"the GRPO round {len(apps)} jobs, {seconds} s, ${sum(float(app['cost']) for app in apps):.2f}",
        f"with the fresh-items job and the retrain check {len(apps) + len(OTHER_MODAL_JOBS)} jobs, {seconds + other} s",
        f"{(seconds + other) / 3600:.2f} hours",
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    for section in (
        composition,
        eval_counts,
        eval_shares,
        keyword_check,
        bounds,
        earlier_rule,
        judge,
        fresh,
        general,
        platforms,
        grpo_round,
    ):
        section()


if __name__ == "__main__":
    main()
