"""Print the numbers the write-up takes from this folder beyond those README.txt already lists, rounded as its
Rounding paragraph says; its section "Counts the write-up derives" names the file and computation behind each.
Standard library only: python3 competition/results/ft-gemma/writeup_counts.py"""

import hashlib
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
BASE = "gemma4-eval-answers/base"
SFT = "gemma4-eval-answers/tuned"
ENTRY = "gemma4-grpo-r3-eval/grpo"
# The job of Dec 9, which ran the base and the entry on the same requests and seeds.
SAMEJOB = "gemma4-samejob-dec9"
SAMEJOB_BASE = f"{SAMEJOB}/base"
SAMEJOB_ENTRY = f"{SAMEJOB}/tuned"
# The results table's columns, each with whether it rounds as a trained run (scores down, tokens and seconds up)
# or as a baseline (the other way).
COLUMNS = {
    "base, thinking on": (BASE, False),
    "entry, same job": (SAMEJOB_ENTRY, True),
    "base, thinking off": ("gemma4-eval-answers/nothink", False),
    "SFT adapter": (SFT, True),
    "SFT adapter, rerun": ("gemma4-grpo-r3-eval/shipped", False),
    "entry, GRPO job": (ENTRY, True),
}
# Every job that scored the shipped adapter on the 581 items.
ENTRY_JOBS = {
    "GRPO pass 3's eval job": ENTRY,
    "the retrain check": "retrain/shipped",
    "the job of Dec 9": SAMEJOB_ENTRY,
}
FRESH_COLUMNS = {
    "base, thinking on": ("fresh/base", False),
    "SFT adapter": ("fresh/tuned", True),
    "SFT adapter, rerun": ("fresh/job-grpo-r3/shipped", False),
    "entry": ("fresh/job-grpo-r3/grpo", True),
}
KINDS = ("single", "multi", "bridge", "conflict", "unanswerable", "near_miss")
ANSWERABLE = ("single", "multi", "bridge", "conflict")
SEEDS = ("0", "1", "2")
THOUGHT_CHANNEL = "<|channel>"
# Near-miss items the write-up quotes: one the base catches and the tuned model misses, and one the other way.
TRAPS = {"Cloudflare's non-human traffic": "hard_eval-0020-q6", "Mandeville Canyon's homes": "hard_eval-0036-q6"}
MODAL_JOBS = {
    "GRPO pass 3's training": "train/gemma4-grpo-r3/meta.json",
    "the SFT adapter and the entry on the eval": "gemma4-grpo-r3-eval/meta.json",
    "the SFT adapter and the entry on the fresh items": "fresh/job-grpo-r3/meta.json",
    "the entry's general check": "general/gemma4-grpo-r3-general/meta.json",
    "the base and the SFT adapter on the fresh items": "fresh/job/meta.json",
    "the retrain": "retrain/train_meta.json",
    "the retrain's eval": "retrain/eval_meta.json",
    "the base and the entry on the eval, Dec 9": f"{SAMEJOB}/meta.json",
}
JUDGE = "deepseek-ai/DeepSeek-V4-Pro-0813"
# Each judge's verdict files: report and verdicts per judged run, and the staged replies whose seed-0 answers it read.
# The base's replies of the SFT adapter's job are not staged; the job of Dec 9 wrote the same files, staged.
JUDGE_FILES = {
    "DeepSeek-V4-Pro on Nebius": {
        "the base": ("judge-nebius/base-think-on", JUDGE, SAMEJOB_BASE),
        "the SFT adapter": ("judge-nebius/entry-answers", JUDGE, SFT),
        "the entry": ("judge-nebius/entry-pass3", JUDGE, ENTRY),
    },
    "Muse Spark 1.3 on Meta's API": {
        "the base": ("judge-meta/base", "muse-spark-1.3", SAMEJOB_BASE),
        "the entry": ("judge-meta/entry", "muse-spark-1.3", ENTRY),
    },
}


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


def subset(run: str, name: str = "all") -> dict:
    return load(f"{run}.summary.json")["subsets"][name]


def records(run: str) -> dict[str, dict[str, dict]]:
    """A run's per-item scores from its metrics.json: seed -> item id -> record."""
    return {seed: {r["item_id"]: r for r in rows} for seed, rows in load(f"{run}/metrics.json")["items"].items()}


def replies(run: str, seed: str) -> dict[str, dict]:
    lines = (HERE / f"{run}/replies_seed{seed}.jsonl").read_text(encoding="utf-8").splitlines()
    return {reply["id"]: reply for reply in map(json.loads, lines)}


def count(value: float) -> int:
    """A mean over seeds times the replies it covers, which is a whole count of replies."""
    whole = round(value)
    if abs(value - whole) > 1e-6:
        raise ValueError(f"{value} is not a whole count of replies")
    return whole


def strict(record: dict) -> bool:
    return record["correct"] and record["format_ok"]


def show(label: str, *values: str) -> None:
    logger.info("%s: %s", label, "; ".join(values))


def _cell(value: float, higher_is_better: bool, trained: bool, digits: int = 1) -> str:
    rounded = down(value, digits) if higher_is_better == trained else up(value, digits)
    return f"{rounded:.{digits}f}"


def composition() -> None:
    for name in ("standard", "hard"):
        block = subset(ENTRY, name)
        kinds = {kind: block["kinds"][kind]["items"] for kind in KINDS if kind in block["kinds"]}
        show(f"{name} items", f"{block['items']}", *(f"{kind} {n}" for kind, n in kinds.items()))
    block = subset(ENTRY)
    answerable = sum(block["kinds"][kind]["items"] for kind in ANSWERABLE)
    show(
        "eval items",
        f"{block['items']}",
        f"{answerable} answerable, {block['items'] - answerable} that call for the abstention",
        f"{len(SEEDS) * answerable} answerable replies over seeds 0-2",
        f"{load('bootstrap/gemma_r3_vs_base-twojobs.json')['bundles']} bundles",
    )


def table() -> None:
    rows = (
        ("single items correct and well formed, %", lambda b: 100 * b["kinds"]["single"]["strict"]["mean"], True),
        ("multi items, %", lambda b: 100 * b["kinds"]["multi"]["strict"]["mean"], True),
        ("bridge items, %", lambda b: 100 * b["kinds"]["bridge"]["strict"]["mean"], True),
        ("conflict items, %", lambda b: 100 * b["kinds"]["conflict"]["strict"]["mean"], True),
        ("unanswerable items, %", lambda b: 100 * b["kinds"]["unanswerable"]["strict"]["mean"], True),
        ("near-miss items, %", lambda b: 100 * b["kinds"]["near_miss"]["strict"]["mean"], True),
        ("abstention items opened with the sentence, %", lambda b: 100 * b["summary"]["abstain_exact"]["mean"], True),
        ("citation precision, %", lambda b: 100 * b["summary"]["citation_precision"]["mean"], True),
        ("citation recall, %", lambda b: 100 * b["summary"]["citation_recall"]["mean"], True),
        ("output tokens per reply", lambda b: b["summary"]["mean_output_tokens"]["mean"], False),
    )
    cells = []
    for name, (run, trained) in COLUMNS.items():
        score = subset(run)["summary"]["grounded_score"]
        spread = up(score["std"]) if trained else down(score["std"])
        cells.append(
            f"{name} {_cell(score['mean'], True, trained)} ± {spread} ({score['mean']:.4f}, {score['std']:.4f})"
        )
    show("grounded score ± seed std", *cells)
    for label, read, higher in rows:
        cells = []
        for name, (run, trained) in COLUMNS.items():
            value = read(subset(run))
            cells.append(f"{name} {_cell(value, higher, trained)} ({value:.4f})")
        show(label, *cells)
    cells = []
    for name, (run, _) in COLUMNS.items():
        block = subset(run)
        answerable = len(SEEDS) * sum(block["kinds"][kind]["items"] for kind in ANSWERABLE)
        cells.append(f"{name} {count(block['summary']['false_abstain']['mean'] * answerable)} of {answerable}")
    show("wrongful abstentions, answerable replies that open with the sentence", *cells)
    cells = []
    for name, (run, trained) in COLUMNS.items():
        seconds = load(f"{run}/metrics.json")["run"]["latency"]["mean_seconds"]
        cells.append(f"{name} {_cell(seconds, False, trained, 2)} ({seconds:.4f})")
    show("seconds per reply", *cells)
    for label, field in (("grounded score", "grounded_score"), ("output tokens per reply", "mean_output_tokens")):
        cells = []
        for name, (run, trained) in FRESH_COLUMNS.items():
            value = subset(run)["summary"][field]["mean"]
            cells.append(f"{name} {_cell(value, field == 'grounded_score', trained)} ({value:.4f})")
        show(f"fresh items, {label}", *cells)


def entry_replies() -> None:
    for name, run in (("GRPO pass 3's eval job", ENTRY), ("the job of Dec 9", SAMEJOB_ENTRY)):
        by_seed = {seed: replies(run, seed) for seed in SEEDS}
        scored = records(run)
        every = [reply for seed in SEEDS for reply in by_seed[seed].values()]
        if any(
            scored[seed][item]["output_tokens"] != r["output_tokens"]
            for seed in SEEDS
            for item, r in by_seed[seed].items()
        ):
            raise ValueError(f"{run}'s replies and metrics.json disagree on output tokens")
        show(
            f"the entry's replies at seeds 0-2, {name}",
            f"{len(every)} replies",
            f"{sum(THOUGHT_CHANNEL in r['generated'] for r in every)} hold the thought channel",
            f"{sum(bool(r['reasoning']) for r in every)} carry reasoning",
            f"the longest {max(r['output_tokens'] for r in every)} output tokens",
            f"finish reasons {dict(Counter(r['finish_reason'] for r in every))}",
        )
    sft = [reply for seed in SEEDS for reply in replies(SFT, seed).values()]
    show(
        "the SFT adapter's replies at seeds 0-2",
        f"{len(sft)} replies",
        f"{sum(THOUGHT_CHANNEL in r['generated'] for r in sft)} hold the thought channel",
        f"the longest {max(r['output_tokens'] for r in sft)} output tokens",
    )


def traps() -> None:
    base, sft, entry = records(BASE), records(SFT), records(ENTRY)
    sft_seed0, entry_seed0 = replies(SFT, "0"), replies(ENTRY, "0")
    for label, item in TRAPS.items():
        for name, scored in (("base", base), ("SFT adapter", sft), ("entry", entry)):
            rows = [scored[seed][item] for seed in SEEDS]
            show(
                f"{label} ({item}), {name} at seeds 0-2",
                f"abstains {[r['abstained'] for r in rows]}",
                f"correct and well formed {[strict(r) for r in rows]}",
                f"output tokens {[r['output_tokens'] for r in rows]}",
            )
        show(
            f"{label}, seed 0 answers",
            f"SFT adapter {sft_seed0[item]['answer']!r}",
            f"entry {entry_seed0[item]['answer']!r}",
            f"the same text: {sft_seed0[item]['answer'] == entry_seed0[item]['answer']}",
        )


def seed0_outcomes() -> None:
    base, entry = records(BASE)["0"], records(ENTRY)["0"]
    fixed = [item for item, r in entry.items() if strict(r) and not strict(base[item])]
    missed = [item for item, r in entry.items() if not strict(r)]
    show(
        "seed 0, the entry against the base with thinking on",
        f"{len(fixed)} items the entry gets right and the base wrong {dict(Counter(entry[i]['kind'] for i in fixed))}",
        f"{len(missed)} the entry gets wrong {dict(Counter(entry[i]['kind'] for i in missed))}",
        f"{sum(strict(base[i]) for i in missed)} of those the base gets right",
    )


def serving() -> None:
    for name, pair in (("the job of Dec 9", (SAMEJOB_BASE, SAMEJOB_ENTRY)), ("across two jobs", (BASE, ENTRY))):
        base, entry = (load(f"{run}/metrics.json")["run"]["latency"]["mean_seconds"] for run in pair)
        show(
            f"latency, base over entry, one request at a time, {name}",
            f"{down(base / entry)} ({base:.4f} / {entry:.4f})",
        )
    base, entry = (subset(run)["summary"]["mean_output_tokens"]["mean"] for run in (BASE, ENTRY))
    show("output tokens, base over entry", f"{down(base / entry)} ({base:.4f} / {entry:.4f})")


def samejob() -> None:
    """The job of Dec 9 against the earlier jobs: the base's replies, and the entry's score in every job."""
    earlier, again = records(BASE), records(SAMEJOB_BASE)
    same = sum(again[seed][item] == record for seed in SEEDS for item, record in earlier[seed].items())
    digests = [
        hashlib.sha256((HERE / f"{SAMEJOB_BASE}/replies_seed{seed}.jsonl").read_bytes()).hexdigest() for seed in SEEDS
    ]
    show(
        "the base, Dec 9 against the SFT adapter's job",
        f"{same} of {sum(len(earlier[seed]) for seed in SEEDS)} per-item records equal",
        f"replies_seed0-2.jsonl sha256 {', '.join(digest[:16] for digest in digests)}",
    )
    scores = {name: subset(run)["summary"]["grounded_score"]["mean"] for name, run in ENTRY_JOBS.items()}
    show(
        "the entry's grounded score in each job, rounded down",
        *(f"{name} {down(score)} ({score:.4f})" for name, score in scores.items()),
        f"spread {up(max(scores.values()) - min(scores.values()))} ({max(scores.values()) - min(scores.values()):.4f})",
    )


def grpo() -> None:
    report = load("rows/gemma_r3.jsonl.report.json")
    show("GRPO pass 3's rows", f"{report['groups']} groups", f"{report['fates']['kept']} kept")
    near_miss = 100 * subset("grpo-attempt/r2-eval-grpo")["kinds"]["near_miss"]["strict"]["mean"]
    show("GRPO pass 2, near-miss items correct and well formed, %", f"{down(near_miss)} ({near_miss:.4f})")


def fresh() -> None:
    overlap = load("fresh/overlap_check.json")
    empty = [key for key, value in overlap.items() if isinstance(value, list) and not value]
    show(
        "fresh items against every training and eval file",
        f"{overlap['train_items']} items on {overlap['train_documents']} documents",
        f"empty: {', '.join(empty)}",
    )
    crawl = load("fresh/set/crawl_log_eval.json")
    show(
        "Firecrawl, fresh pass",
        f"{crawl['queries']} searches",
        f"{crawl['scraped']} scrapes",
        f"{crawl['documents']} pages kept",
        f"{crawl['credits_total']} credits",
    )


def platforms() -> None:
    total = 0
    for label, path in MODAL_JOBS.items():
        meta = load(path)
        total += meta["seconds"]
        steps = ", ".join(f"{step['name']} {step['seconds']}" for step in meta["steps"] if step["seconds"])
        show(f"Modal, {label}", f"{meta['seconds']} s ({steps}) on {meta['gpu'].split(' (')[0]}")
    show("Modal, those jobs together", f"{round(total):,} s ({total:.1f})")
    for judge, runs in JUDGE_FILES.items():
        spent = [judge_report(prefix, model)["usd"] for prefix, model, _ in runs.values()]
        show(
            f"attribution judge, {judge}, estimated at the run's prices",
            *(f"{name} ${usd:.2f} ({usd:.4f})" for name, usd in zip(runs, spent, strict=True)),
            f"together ${sum(spent):.2f} ({sum(spent):.4f})",
        )


def judge_report(prefix: str, model: str) -> dict:
    """One judge's stats in a report that holds one judged run."""
    (run,) = load(f"{prefix}_report.json")["runs"].values()
    return run["judges"][model]


def judge_keys(prefix: str, model: str) -> set[tuple[str, int, str]]:
    """The (item, seed, answer_sha256) of every reply a judge's verdict file holds."""
    lines = (HERE / f"{prefix}_seed0_{model.replace('/', '_')}.jsonl").read_text(encoding="utf-8").splitlines()
    return {(v["id"], v["seed"], v["answer_sha256"]) for v in map(json.loads, lines)}


def judges() -> None:
    """Each judge's unsupported sentences, its share rounded down for the base and up for a tuned run, and the answers
    it read: their hashes against the staged replies at seed 0 and against the other judge's."""
    keys = {}
    for judge, runs in JUDGE_FILES.items():
        for name, (prefix, model, run) in runs.items():
            stats = judge_report(prefix, model)
            share = 100 * stats["unsupported"]
            unsupported = count(stats["unsupported"] * stats["sentences"])
            answers = {
                item: hashlib.sha256(reply["answer"].encode()).hexdigest()
                for item, reply in replies(run, "0").items()
                if reply["answer"] is not None
            }
            keys[judge, name] = judge_keys(prefix, model)
            matched = sum(answers.get(item) == digest for item, _, digest in keys[judge, name])
            show(
                f"{judge}, {name}",
                f"{unsupported} of {stats['sentences']} judged sentences unsupported",
                f"{down(share) if name == 'the base' else up(share)}% ({share:.4f})",
                f"{stats['judged']} of {stats['replies']} answers judged, {stats['unparsed']} unparsed",
                f"{matched} of {len(keys[judge, name])} answers hash to {run}/replies_seed0.jsonl",
            )
    for name in ("the base", "the entry"):
        first, second = (keys[judge, name] for judge in JUDGE_FILES)
        show(f"both judges, {name}", f"the same {len(first)} answers: {first == second}")


def revisions() -> None:
    show("base model revision", load(f"{BASE}/metrics.json")["run"]["revision"][:8])
    source = (GROUNDED / "build_general_items.py").read_text(encoding="utf-8")
    pins = re.findall(r'"([\w.-]+/[\w.-]+)",\s*"([0-9a-f]{40})"', source)
    show("general check, pinned dataset revisions", *(f"{repo} {sha[:8]}" for repo, sha in pins))
    recipe = (GROUNDED / "sft-gemma4-26b-a4b-grounded-lora.yaml").read_text(encoding="utf-8")
    show("the SFT recipe's model size", re.search(r"[\d.]+ GB bf16", recipe).group(0))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    for section in (
        composition,
        table,
        entry_replies,
        traps,
        seed0_outcomes,
        serving,
        samejob,
        grpo,
        fresh,
        judges,
        platforms,
        revisions,
    ):
        section()


if __name__ == "__main__":
    main()
