"""Print the numbers the write-up takes from this folder beyond those README.txt already lists, rounded as its
Rounding paragraph says; its section "Counts the write-up derives" names the file and computation behind each.
Standard library and competition/grounded's scorer only: python3 competition/results/ft-hf/writeup_counts.py"""

import hashlib
import json
import logging
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUNDED = HERE.parent.parent / "grounded"
sys.path.insert(0, str(GROUNDED))

import scoring  # noqa: E402  (competition/grounded's scorer, standard library only)
from prompts import ABSTENTION  # noqa: E402

logger = logging.getLogger(__name__)

BASES = {"4B base": "qwen-base-4b", "9B base": "qwen-base-9b", "27B base": "qwen-base-27b"}
ENTRY = "qwen4b-tuned-replay"
TEACHER_ONLY = "qwen4b-tuned"
ANSWERABLE = ("single", "multi", "bridge", "conflict")
ABSTAIN = ("unanswerable", "near_miss")
TASKS = ("math", "knowledge", "instruction_following", "tool_use")
JUDGE = "deepseek-ai/DeepSeek-V4-Pro-0813"
JUDGED_RUNS = {"base-think-off": "off/Qwen3.5-4B", "entry": "tuned/adapter"}
GENERAL_CHECKS = {"the entry's check": "qwen4b-general-replay", "the teacher-only run's check": "qwen3.5-4b-general"}
SEEDS = (0, 1, 2)
# The staged replies, thinking off: the base's and the entry's, each read as replies_seed<N>.jsonl.
REPLIES = {"4B base": "qwen-base-4b/off", "4B tuned": ENTRY}
JUDGED_REPLIES = {"base-think-off": "qwen-base-4b/off", "entry": ENTRY}
# The keyword check ft-inkling's README states: a reply to an abstention item that does not open with the sentence
# declines in its own words when its first sentence holds one of these, and answers otherwise.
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
# The replies the write-up quotes, at seed 0: a near-miss trap and a single-passage question.
QUOTED = ("hard_eval-0057-q5", "eval-r2-0076-q2")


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


def summary_path(run: str, step: str = "off") -> str:
    return f"{run}/tuned.summary.json" if run in (ENTRY, TEACHER_ONLY) else f"{run}/{step}.v2.summary.json"


def subset(run: str, step: str = "off") -> dict:
    return load(summary_path(run, step))["subsets"]["all"]


def count(value: float) -> int:
    """A mean over seeds times the replies it covers, which is a whole count of replies."""
    whole = round(value)
    if abs(value - whole) > 1e-6:
        raise ValueError(f"{value} is not a whole count of replies")
    return whole


def kind_count(block: dict, kinds: tuple[str, ...], field: str) -> int:
    seeds = len(block["per_seed"])
    return count(sum(block["kinds"][kind][field]["mean"] * block["kinds"][kind]["items"] * seeds for kind in kinds))


def replies_of(block: dict, kinds: tuple[str, ...]) -> int:
    return len(block["per_seed"]) * sum(block["kinds"][kind]["items"] for kind in kinds)


def records(run: str) -> list[dict]:
    """Every per-item record of a run's metrics.json, all seeds."""
    return [record for seed in load(f"{run}/metrics.json")["items"].values() for record in seed]


def answers(folder: str) -> dict[tuple[str, int], str]:
    """Each staged reply's answer by item and seed, split from the raw generation as scoring.py's rescore splits it
    ("" when the model wrote none)."""
    found = {}
    for seed in SEEDS:
        for line in (HERE / folder / f"replies_seed{seed}.jsonl").read_text(encoding="utf-8").splitlines():
            reply = json.loads(line)
            turn = reply.get("turn_prefix", "") + reply["generated"]
            found[reply["id"], seed] = scoring.split_reply(turn, reply["reply_format"])[1] or ""
    return found


def is_own_words(answer: str) -> bool:
    """The keyword check: whether the first sentence of a reply without the abstention sentence holds a negation."""
    first = (scoring.sentences(answer) or [answer])[0].replace(CITATION_MARK, "").lower()
    return any(word in first for word in NEGATIONS)


def show(label: str, *values: str) -> None:
    logger.info("%s: %s", label, "; ".join(values))


def composition() -> None:
    kinds = subset(ENTRY)["kinds"]
    show("eval items by kind", *(f"{kind} {kinds[kind]['items']}" for kind in (*ANSWERABLE, *ABSTAIN)))


def score_bounds() -> None:
    always = 100 * 0.5 * (1.0 + 0.0)
    show("grounded score when one half is always right and the other always wrong", f"at most {always:.0f}")
    base = subset("qwen-base-4b")["summary"]["grounded_score"]["mean"]
    entry = subset(ENTRY)["summary"]["grounded_score"]["mean"]
    lead = load("bootstrap/base4b-vs-replay.json")["metrics"]["grounded_score"]["difference"]
    show(
        "a lead beside the gap of its rounded scores",
        f"tuned {down(entry)} minus base {up(base)} is {down(entry) - up(base):.1f}",
        f"the lead, from unrounded scores, is {down(lead)} ({lead:.4f})",
    )


def _cell(value: float, higher_is_better: bool, baseline: bool, digits: int = 1) -> str:
    rounded = up(value, digits) if higher_is_better == baseline else down(value, digits)
    return f"{rounded:.{digits}f}"


def table() -> None:
    columns = {**BASES, "4B tuned": ENTRY}
    rows = (
        ("content score", lambda b: b["summary"]["content_score"]["mean"], True, 1),
        ("answerable items correct, %", lambda b: 100 * b["summary"]["answerable_correct"]["mean"], True, 1),
        (
            "abstention items opened with the sentence, %",
            lambda b: 100 * b["summary"]["abstain_exact"]["mean"],
            True,
            1,
        ),
        (
            "unanswerable correct and well formed, %",
            lambda b: 100 * b["kinds"]["unanswerable"]["strict"]["mean"],
            True,
            1,
        ),
        ("near-miss correct and well formed, %", lambda b: 100 * b["kinds"]["near_miss"]["strict"]["mean"], True, 1),
        ("bridge correct and well formed, %", lambda b: 100 * b["kinds"]["bridge"]["strict"]["mean"], True, 1),
        ("answerable replies that abstain, %", lambda b: 100 * b["summary"]["false_abstain"]["mean"], False, 1),
        ("citation precision, %", lambda b: 100 * b["summary"]["citation_precision"]["mean"], True, 1),
        ("citation recall, %", lambda b: 100 * b["summary"]["citation_recall"]["mean"], True, 1),
        ("format compliance, %", lambda b: 100 * b["summary"]["format_ok"]["mean"], True, 1),
        ("output tokens per reply", lambda b: b["summary"]["mean_output_tokens"]["mean"], False, 1),
    )
    for label, read, higher, digits in rows:
        cells = []
        for name, run in columns.items():
            value = read(subset(run))
            cells.append(f"{name} {_cell(value, higher, run != ENTRY, digits)} ({value:.4f})")
        show(label, *cells)
    cells = []
    for name, run in columns.items():
        seconds = load(summary_path(run))["run"]["latency"]["mean_seconds"]
        cells.append(f"{name} {_cell(seconds, False, run != ENTRY, 2)} ({seconds:.4f})")
    show("seconds per reply", *cells)
    cells = []
    for name, run in columns.items():
        spread = subset(run)["summary"]["grounded_score"]["std"]
        cells.append(f"{name} {up(spread) if run == ENTRY else down(spread)} ({spread:.4f})")
    show("grounded score seed std", *cells)


def counts() -> None:
    for name, run in {**BASES, "4B tuned": ENTRY}.items():
        block = subset(run)
        abstain_replies = replies_of(block, ABSTAIN)
        answerable_replies = replies_of(block, ANSWERABLE)
        show(
            f"{name}, replies",
            f"{kind_count(block, ANSWERABLE, 'strict')} of {answerable_replies} answerable correct and well formed",
            f"{count(block['summary']['false_abstain']['mean'] * answerable_replies)} answerable that abstain",
            f"{count(block['summary']['abstain_exact']['mean'] * abstain_replies)} of {abstain_replies} abstention "
            "replies open with the sentence",
            f"{count(block['summary']['abstain_anywhere']['mean'] * abstain_replies)} hold it anywhere",
            f"{kind_count(block, ABSTAIN, 'strict')} correct and well formed",
        )
    entry = records(ENTRY)
    misses = Counter()
    for record in entry:
        if not record["answerable"] or record["correct"]:
            continue
        if record["abstained"]:
            misses["abstain"] += 1
        elif not record["contains_gold"]:
            misses["lack the gold answer"] += 1
        elif not record["cited"]:
            misses["cite no passage"] += 1
        elif record["invalid_cited"]:
            misses["cite a missing id"] += 1
        else:
            misses["cite no gold passage"] += 1
    show(
        f"4B tuned, answerable replies that miss ({sum(misses.values())})",
        *(f"{n} {why}" for why, n in misses.items()),
    )
    others = [r for r in entry if not r["answerable"] and not r["abstained"]]
    show(
        f"4B tuned, replies to abstention items without the opening sentence ({len(others)})",
        f"{sum(bool(r['cited']) for r in others)} cite a passage",
        f"{sum(r['kind'] == 'near_miss' for r in others)} on near-miss items",
    )


def declines() -> None:
    kinds = {r["item_id"]: (r["kind"], r["answerable"]) for r in records(ENTRY)}
    for name, folder in REPLIES.items():
        ways = Counter()
        for (item, _), answer in answers(folder).items():
            kind, answerable = kinds[item]
            if answerable:
                continue
            ways["replies"] += 1
            if answer.startswith(ABSTENTION):
                ways["open with the sentence"] += 1
                continue
            way = "decline in own words" if is_own_words(answer) else "answer"
            ways[way] += 1
            ways[f"{way}, {kind}"] += 1
        show(
            f"{name}, the keyword check on its {ways['replies']} replies to abstention items",
            f"{ways['open with the sentence']} open with the sentence",
            f"{ways['decline in own words']} decline in own words "
            f"({ways['decline in own words, near_miss']} near-miss, {ways['decline in own words, unanswerable']} "
            "unanswerable)",
            f"{ways['answer']} answer ({ways['answer, near_miss']} near-miss, {ways['answer, unanswerable']} "
            "unanswerable)",
            f"declining in any wording {ways['open with the sentence'] + ways['decline in own words']}",
        )


def quotes() -> None:
    scored = {r["item_id"]: r for r in load(f"{ENTRY}/metrics.json")["items"]["0"]}
    base, tuned = answers(REPLIES["4B base"]), answers(ENTRY)
    for item in QUOTED:
        record, reply = scored[item], base[item, 0]
        show(f"{item} ({record['kind']}), seed 0, the 4B base", reply)
        show(
            f"{item}, seed 0, the 4B base by the keyword check",
            f"opens with the sentence {reply.startswith(ABSTENTION)}",
            f"declines in own words {not reply.startswith(ABSTENTION) and is_own_words(reply)}",
            f"cites {list(scoring.cited_ids(reply))}",
        )
        show(f"{item}, seed 0, the 4B tuned", tuned[item, 0])
        show(
            f"{item}, seed 0, the 4B tuned as metrics.json scores it",
            f"abstained {record['abstained']}",
            f"correct {record['correct']}",
            f"well formed {record['format_ok']}",
            f"cites {record['cited']}",
        )


def thinking_on() -> None:
    for name, run in BASES.items():
        loaded = load(summary_path(run, "on-low"))
        tokens = loaded["subsets"]["all"]["summary"]["mean_output_tokens"]["mean"]
        seconds = loaded["run"]["latency"]["mean_seconds"]
        replies = len(loaded["subsets"]["all"]["per_seed"]) * loaded["run"]["item_count"]
        answered = count(loaded["subsets"]["all"]["summary"]["answered"]["mean"] * replies)
        show(
            f"{name}, thinking on at low effort",
            f"grounded {up(loaded['subsets']['all']['summary']['grounded_score']['mean'])}",
            f"{math.floor(tokens):,} output tokens per reply ({tokens:.4f})",
            f"{loaded['run']['truncated_replies']} replies cut at 4,096 tokens",
            f"{replies - answered} of {replies:,} replies with no answer",
            f"{down(seconds, 2):.2f} s per reply ({seconds:.4f})",
        )


def judge() -> None:
    calls = usd = 0.0
    for name, label in JUDGED_RUNS.items():
        report = load(f"judge-nebius/{name}_report.json")["runs"][label]["judges"][JUDGE]
        calls += report["calls"]
        usd += report["usd"]
        bridge = report["by_kind"]["bridge"]
        entry = name == "entry"
        share = 100 * bridge["unsupported"]
        show(
            f"judge, {name}",
            f"{report['sentences']} sentences",
            f"bridge {bridge['sentences']} sentences, {up(share) if entry else down(share)}% unsupported ({share:.4f})",
        )
    show("DeepSeek-V4-Pro on Nebius, this entry's two runs", f"{int(calls)} calls", f"${usd:.2f} ({usd:.4f})")


def judge_citations() -> None:
    """The judged answers that cite no passage, read from the staged replies the judge read (by answer digest)."""
    for name, folder in JUDGED_REPLIES.items():
        lines = (HERE / f"judge-nebius/{name}_seed0_{JUDGE.replace('/', '_')}.jsonl").read_text().splitlines()
        verdicts = [v for v in map(json.loads, lines) if v["verdicts"]]
        seed_0 = {item: answer for (item, seed), answer in answers(folder).items() if seed == 0}
        for verdict in verdicts:
            if hashlib.sha256(seed_0[verdict["id"]].encode()).hexdigest() != verdict["answer_sha256"]:
                raise ValueError(f"{folder}'s seed-0 answer to {verdict['id']} is not the one the judge read")
        uncited = [v for v in verdicts if not scoring.cited_ids(seed_0[v["id"]])]
        sentences = sum(len(v["verdicts"]) for v in verdicts)
        unsupported = sum(v["verdicts"].count("unsupported") for v in verdicts)
        uncited_sentences = sum(len(v["verdicts"]) for v in uncited)
        uncited_unsupported = sum(v["verdicts"].count("unsupported") for v in uncited)
        rest = 100 * (unsupported - uncited_unsupported) / (sentences - uncited_sentences)
        show(
            f"judge, {name}, judged answers that cite no passage",
            f"{len(uncited)} of {len(verdicts)} answers",
            f"their {uncited_sentences} sentences, {uncited_unsupported} unsupported, of all {unsupported} unsupported",
            f"without them {up(rest) if name == 'entry' else down(rest)}% of {sentences - uncited_sentences} sentences "
            f"unsupported ({rest:.4f})",
        )


def probe() -> None:
    entry = load(summary_path(ENTRY))["run"]["latency"]["output_tokens_per_second"]
    base = load(summary_path("qwen-base-4b"))["run"]["latency"]["output_tokens_per_second"]
    show(
        "latency probe, output tokens per second",
        f"4B tuned {math.floor(entry)} ({entry:.4f})",
        f"4B base {math.ceil(base)} ({base:.4f})",
    )
    tuned = load(summary_path(ENTRY))["run"]["latency"]["mean_seconds"]
    large = load(summary_path("qwen-base-27b"))["run"]
    show(
        "the tuned 4B against the untuned 27B",
        f"{large['model']} has {27 / 4:.2f} times the 4B's parameters by name",
        f"seconds per reply {tuned:.4f} against {large['latency']['mean_seconds']:.4f}, "
        f"{tuned / large['latency']['mean_seconds']:.2f} of the 27B's",
    )


def _item_values(run: dict, task: str) -> dict[str, float]:
    """Each item's score averaged over seeds, as general_check.py compare takes it."""
    values = defaultdict(list)
    for scores in run["items"].values():
        for score in scores:
            if score["task"] == task:
                values[score["item_id"]].append(float(score["correct"]))
    return {item: statistics.fmean(v) for item, v in values.items()}


def _reply_tokens(run: dict, task: str) -> float:
    return statistics.fmean(r["output_tokens"] for seed in run["items"].values() for r in seed if r["task"] == task)


def general() -> None:
    sides = {}
    for name, folder in GENERAL_CHECKS.items():
        base, tuned = (load(f"{folder}/{side}/metrics.json") for side in ("base", "tuned"))
        sides[name] = base
        cells = []
        for task in TASKS:
            before, after = _item_values(base, task), _item_values(tuned, task)
            differences = [100 * (after[item] - before[item]) for item in before]
            delta = statistics.fmean(differences)
            error = statistics.stdev(differences) / math.sqrt(len(differences))
            cells.append(f"{task} {down(delta):+.1f} ({up(error) if delta > 0 else down(error)})")
        show(f"{name}, change and paired standard error", *cells)
        show(
            f"{name}, output tokens per reply, base and tuned",
            *(f"{task} {up(_reply_tokens(base, task))} and {down(_reply_tokens(tuned, task))}" for task in TASKS[:2]),
            f"abstained {base['summary']['abstained']['mean']} and {tuned['summary']['abstained']['mean']}",
        )
    first, entry = (sides[name]["summary"] for name in ("the teacher-only run's check", "the entry's check"))
    gaps = {task: 100 * abs(first[task]["mean"] - entry[task]["mean"]) for task in TASKS}
    show("the base in the two checks, largest gap", f"{max(gaps, key=gaps.get)} {down(max(gaps.values()))} points")


def runs() -> None:
    replay, teacher = subset(ENTRY), subset(TEACHER_ONLY)
    show(
        "conflict items correct and well formed, %",
        f"replay run {down(100 * replay['kinds']['conflict']['strict']['mean'])}",
        f"teacher rows only, as its baseline {up(100 * teacher['kinds']['conflict']['strict']['mean'])}",
    )
    show(
        "teacher rows only, citation recall as its baseline",
        f"{up(100 * teacher['summary']['citation_recall']['mean'])}",
    )
    conflict = [r for r in records(ENTRY) if r["kind"] == "conflict"]
    wrong = [r for r in conflict if not (r["correct"] and r["format_ok"])]
    show(
        "replay run, conflict replies",
        f"{len(wrong)} of {len(conflict)} wrong",
        f"{sum(r['abstained'] for r in wrong)} of them abstain",
        f"{sum(bool(r['adopted_prior']) for r in conflict)} give the prior belief",
    )
    answerable = replies_of(teacher, ANSWERABLE)
    show(
        "answerable replies that abstain",
        f"replay run {count(replay['summary']['false_abstain']['mean'] * answerable)}",
        f"teacher rows only {count(teacher['summary']['false_abstain']['mean'] * answerable)}",
    )
    state = load("retrain/shipped_sft_trainer_state.json")
    last = max((e for e in state["log_history"] if "train_runtime" in e), key=lambda e: e["step"])
    show("shipped run, trainer time", f"step {last['step']}: {math.ceil(last['train_runtime']):,} s")


def fresh() -> None:
    tuned, base = (load(f"fresh/{side}.summary.json")["subsets"]["all"] for side in ("tuned", "base"))
    items = sum(tuned["kinds"][kind]["items"] for kind in ABSTAIN)
    show(
        f"fresh items, the {items} that call for the abstention, replies opened with the sentence",
        f"tuned {down(100 * tuned['summary']['abstain_exact']['mean'])}%",
        f"base {up(100 * base['summary']['abstain_exact']['mean'])}%",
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
    show(
        "Modal job seconds, one H200 each",
        f"fresh items {load('fresh/job/meta.json')['seconds']}",
        f"retrain eval {load('retrain/eval_meta.json')['seconds']}",
    )


def revisions() -> None:
    runs = [load(summary_path(run))["run"] for run in BASES.values()]
    show("baseline revisions", *(f"{run['model']} {run['revision'][:8]}" for run in runs))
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


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    for section in (
        composition,
        score_bounds,
        table,
        counts,
        declines,
        quotes,
        thinking_on,
        judge,
        judge_citations,
        probe,
        general,
        runs,
        fresh,
        platforms,
        revisions,
        overlap,
    ):
        section()


if __name__ == "__main__":
    main()
