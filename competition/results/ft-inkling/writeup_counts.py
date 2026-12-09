"""Print the numbers the write-up takes from this folder beyond those README.txt already lists, rounded as its
Rounding paragraph says; its section "Counts the write-up derives" names the file and computation behind each.
Standard library and competition/grounded's scorer only: python3 competition/results/ft-inkling/writeup_counts.py"""

import hashlib
import json
import logging
import math
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUNDED = HERE.parent.parent / "grounded"
sys.path.insert(0, str(GROUNDED))

import scoring  # noqa: E402  (competition/grounded's scorer, standard library only)
from prompts import ABSTENTION  # noqa: E402

logger = logging.getLogger(__name__)

BASE_LOW = "inkling-base/low"
ENTRY = "inkling2-tuned-r3p2"
# The job of Dec 9, which ran the base at both efforts and the entry on the same requests and seeds.
SAMEJOB = "inkling-samejob-dec9"
SAMEJOB_RUNS = {
    "the base at low effort": (f"{SAMEJOB}/low", False),
    "the base at default effort": (f"{SAMEJOB}/default", False),
    "the entry": (f"{SAMEJOB}/tuned", True),
}
# Every run of the same model or adapter on the 581 items, job by job, by its summary.json.
JOBS = {
    "the base at low effort": {
        "its own job": "inkling-base/low.summary.json",
        "the job of Dec 9": f"{SAMEJOB}/low.summary.json",
    },
    "the base at default effort": {
        "its own job": "inkling-base/default.summary.json",
        "the job of Dec 9": f"{SAMEJOB}/default.summary.json",
    },
    "the entry": {
        "its own job": f"{ENTRY}/tuned.summary.json",
        "the retrain check": "retrain/shipped.summary.json",
        "the job of Dec 9": f"{SAMEJOB}/tuned.summary.json",
    },
}
JUDGE = "deepseek-ai/DeepSeek-V4-Pro-0813"
JUDGED_RUNS = {
    "base-low": (BASE_LOW, "low/Inkling-2-Mini"),
    "entry-r2": ("inkling2-tuned-r2", "tuned/adapter"),
    "entry-r3": (ENTRY, "tuned/adapter"),
}
# The second judge's verdict files, each with the staged run whose seed-0 answers it read and the first judge's files
# for the same run.
MUSE = "muse-spark-1.3"
MUSE_RUNS = {"base": (BASE_LOW, "base-low"), "entry": (ENTRY, "entry-r3")}
AIRWAVE = "hard_eval-0014-q6"
SEEDS = ("0", "1", "2")
# The runs whose replies are staged, each with its replies_seed<N>.jsonl and metrics.json.
REPLY_RUNS = {
    "the base at low effort": BASE_LOW,
    "the base at default effort": "inkling-base/default",
    "round 2": "inkling2-tuned-r2",
    "pass 1": "inkling2-tuned-r3",
    "the entry": ENTRY,
    "the base at low effort, Dec 9": f"{SAMEJOB}/low",
    "the base at default effort, Dec 9": f"{SAMEJOB}/default",
    "the entry, Dec 9": f"{SAMEJOB}/tuned",
}
# The keyword check: a reply to an abstention item that does not open with the sentence declines in its own words
# when its first sentence holds one of these, and answers otherwise.
NEGATIONS = (
    "do not",
    "does not",
    "don't",
    "doesn't",
    "did not",
    "not state",
    "not provide",
    "not specify",
    "not mention",
    "not say",
    "not give",
    "not include",
    "no information",
    "cannot",
    "can't",
    "not available",
    "unclear",
)
# The marker scoring.sentences puts in place of each citation.
CITATION_MARK = "\x00"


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


def grounded(path: str) -> dict:
    """The grounded score's mean and seed standard deviation in a summary.json."""
    return load(path)["subsets"]["all"]["summary"]["grounded_score"]


def records(run: str, seed: str) -> list[dict]:
    """The per-item records of one seed of a run's metrics.json."""
    return load(f"{run}/metrics.json")["items"][seed]


def replies(run: str, seed: str) -> dict[str, dict]:
    lines = (HERE / f"{run}/replies_seed{seed}.jsonl").read_text(encoding="utf-8").splitlines()
    return {reply["id"]: reply for reply in map(json.loads, lines)}


def show(label: str, *values: str) -> None:
    logger.info("%s: %s", label, "; ".join(values))


def score_bounds() -> None:
    always = 100 * 0.5 * (1.0 + 0.0)
    show("grounded score when one half is always right and the other always wrong", f"at most {always:.0f}")
    entry = grounded("fresh/job-r2r3/r3.summary.json")["mean"]
    round_2 = grounded("fresh/job-r2r3/r2.summary.json")["mean"]
    lead = load("fresh/bootstrap_r2-job2_vs_r3p2.json")["metrics"]["grounded_score"]["difference"]
    show(
        "fresh items, a lead beside the gap of its rounded scores",
        f"entry {down(entry)} minus round 2 {up(round_2)} is {down(entry) - up(round_2):.1f}",
        f"the lead, from unrounded scores, is {down(lead)} ({lead:.4f})",
    )


def headline() -> None:
    for name, path in (
        ("in separate jobs", "bootstrap/bootstrap_inkling-base-default_vs_r3p2.json"),
        ("in the job of Dec 9", f"{SAMEJOB}/bootstrap_default_vs_tuned.json"),
    ):
        saved = -load(path)["metrics"]["mean_output_tokens"]["difference"]
        show(
            f"the entry against the base at default effort {name}, output tokens per reply saved",
            f"{math.floor(saved)} in whole tokens, rounded toward fewer saved ({saved:.4f})",
        )


def _cell(value: float, higher_is_better: bool, trained: bool, digits: int = 1) -> str:
    rounded = down(value, digits) if higher_is_better == trained else up(value, digits)
    return f"{rounded:.{digits}f} ({value:.4f})"


def samejob() -> None:
    """The job of Dec 9: its table's cells, each rounded as a trained run or a baseline, and how far each model's
    grounded score moves from job to job."""
    rows = (
        ("grounded score", lambda b: b["summary"]["grounded_score"]["mean"], True),
        ("content score", lambda b: b["summary"]["content_score"]["mean"], True),
        ("abstention items opened with the sentence, %", lambda b: 100 * b["summary"]["abstain_exact"]["mean"], True),
        (
            "near-miss items correct and well formed, %",
            lambda b: 100 * b["kinds"]["near_miss"]["strict"]["mean"],
            True,
        ),
        ("output tokens per reply", lambda b: b["summary"]["mean_output_tokens"]["mean"], False),
    )
    blocks = {name: load(f"{run}.summary.json")["subsets"]["all"] for name, (run, _) in SAMEJOB_RUNS.items()}
    show(
        "the job of Dec 9, grounded score seed std",
        *(
            f"{name} {up(spread) if trained else down(spread)} ({spread:.4f})"
            for name, (_, trained) in SAMEJOB_RUNS.items()
            for spread in [blocks[name]["summary"]["grounded_score"]["std"]]
        ),
    )
    for label, read, higher in rows:
        show(
            f"the job of Dec 9, {label}",
            *(f"{name} {_cell(read(blocks[name]), higher, trained)}" for name, (_, trained) in SAMEJOB_RUNS.items()),
        )
    for name, (run, trained) in SAMEJOB_RUNS.items():
        latency = load(f"{run}/metrics.json")["run"]["latency"]
        answerable = [r for seed in SEEDS for r in records(run, seed) if r["answerable"]]
        show(
            f"the job of Dec 9, {name}",
            f"{sum(r['correct'] for r in answerable):,} of {len(answerable):,} answerable replies correct",
            f"{sum(r['correct'] and r['format_ok'] for r in answerable):,} correct and well formed",
            f"seconds per reply {_cell(latency['mean_seconds'], False, trained, 2)}",
            f"probe output tokens per request {latency['mean_output_tokens']}",
            f"probe output tokens per second {_cell(latency['output_tokens_per_second'], True, trained, 0)}",
        )
    for name, jobs in JOBS.items():
        scores = {job: grounded(path)["mean"] for job, path in jobs.items()}
        spread = max(scores.values()) - min(scores.values())
        show(
            f"{name}, grounded score in each job",
            *(f"{job} {score:.4f}" for job, score in scores.items()),
            f"spread {up(spread)} ({spread:.4f})",
        )


def seed_spread() -> None:
    default = grounded("inkling-base/default.summary.json")["std"]
    round_2 = grounded("inkling2-tuned-r2/tuned.summary.json")["std"]
    show(
        "grounded score seed std of the entry's baselines, rounded down",
        f"base at default effort {down(default)} ({default:.4f})",
        f"round 2 {down(round_2)} ({round_2:.4f})",
    )


def example() -> None:
    for run, name in (
        (BASE_LOW, "the base at low effort"),
        (ENTRY, "the entry"),
        (f"{SAMEJOB}/low", "the base at low effort, Dec 9"),
        (f"{SAMEJOB}/tuned", "the entry, Dec 9"),
    ):
        rows = [next(r for r in records(run, seed) if r["item_id"] == AIRWAVE) for seed in SEEDS]
        show(
            f"{AIRWAVE} ({rows[0]['kind']}), {name}, seeds 0-2",
            f"opens with the abstention sentence {[row['abstained'] for row in rows]}",
            f"cites {[row['cited'] for row in rows]}",
        )
    for seed in SEEDS:
        answer = replies(BASE_LOW, seed)[AIRWAVE]["answer"]
        show(f"{AIRWAVE}, the base's first sentence at seed {seed}", answer.split(". ")[0])


def declines() -> None:
    for name, run in REPLY_RUNS.items():
        ways = Counter()
        for seed in SEEDS:
            answerable = {r["item_id"]: r["answerable"] for r in records(run, seed)}
            for item, reply in replies(run, seed).items():
                if answerable[item]:
                    continue
                turn = reply.get("turn_prefix", "") + reply["generated"]
                answer = scoring.split_reply(turn, reply["reply_format"])[1] or ""
                ways["replies"] += 1
                if answer.startswith(ABSTENTION):
                    ways["open with the sentence"] += 1
                    continue
                first = (scoring.sentences(answer) or [answer])[0].replace(CITATION_MARK, "").lower()
                ways["decline in own words" if any(word in first for word in NEGATIONS) else "answer"] += 1
        show(
            f"the keyword check, {name}, on its {ways['replies']} replies to abstention items",
            f"{ways['open with the sentence']} open with the sentence",
            f"{ways['decline in own words']} decline in own words",
            f"{ways['answer']} answer",
            f"declining in any wording {ways['open with the sentence'] + ways['decline in own words']}",
        )


def answerable_replies() -> None:
    for name in ("the base at low effort", "the entry", "the base at low effort, Dec 9", "the entry, Dec 9"):
        rows = [r for seed in SEEDS for r in records(REPLY_RUNS[name], seed) if r["answerable"]]
        show(
            f"answerable replies, {name}",
            f"{sum(r['correct'] for r in rows):,} of {len(rows):,} correct",
            f"{sum(r['correct'] and r['format_ok'] for r in rows):,} correct and well formed",
        )


def grpo_groups() -> None:
    fates = load("rows/grpo_inkling2_r3p2.jsonl.report.json")["fates"]
    show(
        "pass 2, one draw of pass 1's model alone",
        f"{fates['all_alike']} groups whose 8 rewards are equal",
        f"{fates['kept']} kept",
    )


def _verdict_keys(path: str) -> set[tuple[str, int, str]]:
    """The (item, seed, answer_sha256) of every reply a verdict file holds."""
    lines = (HERE / path).read_text(encoding="utf-8").splitlines()
    return {(v["id"], v["seed"], v["answer_sha256"]) for v in map(json.loads, lines)}


def judge() -> None:
    calls = usd = 0.0
    for name, (run, label) in JUDGED_RUNS.items():
        report = load(f"judge-nebius/{name}_report.json")["runs"][label]["judges"][JUDGE]
        calls += report["calls"]
        usd += report["usd"]
        cited = {r["item_id"]: bool(r["cited"]) for r in records(run, "0")}
        lines = (HERE / f"judge-nebius/{name}_seed0_{JUDGE.replace('/', '_')}.jsonl").read_text().splitlines()
        verdicts = [v for v in map(json.loads, lines) if v["verdicts"]]
        unsupported = round(report["unsupported"] * report["sentences"])
        show(
            f"judge, {name}",
            f"{len(verdicts)} answers judged",
            f"{sum(not cited[v['id']] for v in verdicts)} cite no passage",
            f"{unsupported} of {report['sentences']} judged sentences unsupported",
        )
    show("DeepSeek-V4-Pro on Nebius, this entry's three runs", f"{int(calls)} calls", f"${usd:.2f} ({usd:.4f})")
    spent = 0.0
    for side, (run, first) in MUSE_RUNS.items():
        (stats,) = (run_stats["judges"][MUSE] for run_stats in load(f"judge-meta/{side}_report.json")["runs"].values())
        spent += stats["usd"]
        share = 100 * stats["unsupported"]
        keys = _verdict_keys(f"judge-meta/{side}_seed0_{MUSE}.jsonl")
        first_keys = _verdict_keys(f"judge-nebius/{first}_seed0_{JUDGE.replace('/', '_')}.jsonl")
        answers = {
            item: hashlib.sha256(reply["answer"].encode()).hexdigest()
            for item, reply in replies(run, "0").items()
            if reply["answer"] is not None
        }
        show(
            f"Muse Spark 1.3 on Meta's API, the {side}",
            f"{round(stats['unsupported'] * stats['sentences'])} of {stats['sentences']} judged sentences unsupported",
            f"{down(share) if side == 'base' else up(share)}% ({share:.4f})",
            f"{stats['judged']} of {stats['replies']} answers judged, {stats['unparsed']} unparsed",
            f"{sum(answers.get(item) == digest for item, _, digest in keys)} of {len(keys)} answers hash to "
            f"{run}/replies_seed0.jsonl",
            f"the same answers as judge-nebius/{first}: {keys == first_keys}",
        )
    show("Muse Spark 1.3 on Meta's API, both runs, estimated at the run's prices", f"${spent:.2f} ({spent:.4f})")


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
    show(
        "Modal job seconds, one H200 each",
        f"fresh items, the base and round 2 {load('fresh/job-base-r2/meta.json')['seconds']}",
        f"fresh items, round 2 and the entry {load('fresh/job-r2r3/meta.json')['seconds']}",
        f"retrain eval {load('retrain/eval_meta.json')['seconds']}",
        f"the base at both efforts and the entry, Dec 9 {round(load(f'{SAMEJOB}/meta.json')['seconds'])}",
    )


def revisions() -> None:
    source = (GROUNDED / "build_general_items.py").read_text(encoding="utf-8")
    pins = re.findall(r'"([\w.-]+/[\w.-]+)",\s*"([0-9a-f]{40})"', source)
    show("general check, pinned dataset revisions", *(f"{repo} {sha[:8]}" for repo, sha in pins))


def overlap() -> None:
    report = load("heldout/overlap_final.json")
    similar = {pair["train"] for pair in report["similar_questions"]}
    show(
        "check_overlap.py, training items against held-out items",
        f"{report['train_items']:,} training items on {report['train_documents']} pages",
        f"{report['heldout_items']} held-out items on {report['heldout_documents']} pages",
        *(f"{len(report[key])} {key}" for key in ("shared_doc_ids", "shared_urls", "near_duplicates")),
        f"{len(report['same_story_pairs'])} same_story_pairs",
        f"highest TF-IDF cosine {report['max_tfidf_cosine']}",
        f"{len(report['repeated_questions'])} repeated_questions",
        f"{len(report['similar_questions'])} similar question pairs from {len(similar)} training items",
    )


def page_dates() -> None:
    for name, path in (("eval", "heldout/crawl_log_eval.json"), ("fresh items", "fresh/set/crawl_log_eval.json")):
        crawl = load(path)
        show(
            f"crawl of the {name} pages",
            f"search window {crawl['search_window'][0]} to {crawl['search_window'][1]}",
            f"pages dated before {crawl['accept_from']} dropped",
            f"{crawl['documents']} pages kept",
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    for section in (
        score_bounds,
        headline,
        samejob,
        seed_spread,
        declines,
        answerable_replies,
        example,
        grpo_groups,
        judge,
        platforms,
        revisions,
        overlap,
        page_dates,
    ):
        section()


if __name__ == "__main__":
    main()
