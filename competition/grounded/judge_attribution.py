"""An LLM attribution judge for the grounded eval. For one seed of an eval run (eval.py's replies) a judge model rates
each sentence of each answer (scoring.sentences' units) supported, partial or unsupported against only the passages
the answer cites; abstentions, missing answers and answers on unanswerable items are not sent. `judge` appends one
verdict record per reply as it arrives, resumes where it stopped and stops before its estimated spend passes --max-usd;
`report` gives each judge's verdict shares and, for judges of the same replies, their agreement and Cohen's kappa."""

import argparse
import asyncio
import hashlib
import json
import logging
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Hashable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Literal, get_args

import scoring
from jsonl import append_jsonl, read_jsonl
from pacing import Pacer
from teacher_client import Completion, TeacherClient, TokenCapReached, parse_json_reply, resolve_service

logger = logging.getLogger(__name__)

JUDGE_SYSTEM = (
    "You check answers against their sources. For each sentence of an answer you decide whether the passages the "
    "answer cites support it, reading only those passages and never your own knowledge."
)
JUDGE_PROMPT = """A reader asked: {question}

The answer cites these passages:

{passages}
{missing}
The answer, split into numbered sentences, with its citation brackets removed:

{sentences}

Rate each sentence against the cited passages above, read together, and nothing else: a fact they do not state is \
not supported, even if it is true. Use the question only to see what a sentence refers to; the names, numbers and \
dates a sentence repeats from the question count as given. Do not judge whether the answer is correct, complete or \
on topic.

- "supported": everything the sentence states is in the passages, in their words or in others. Hedging a stated \
fact ("about", "reportedly", "may") or leaving details out keeps a sentence supported. A sentence that states no \
fact, such as a lead-in, is supported, and so is one saying the passages do not give some detail when they indeed \
do not.
- "partial": part of what the sentence states is in the passages and part is not, and the part that is not (an \
unstated cause, purpose, comparison, generalization or judgment, say) holds no number, name or date.
- "unsupported": nothing the sentence states is in the passages, or it contradicts them, or it holds a number, name \
or date the passages do not hold. A number (an amount, count, share, measure or rank), a name (of a person, \
organization, product, place or event) or a date (a day, month, year or time) is in the passages only when they give \
that same value, in any notation: 29,000 or 29 thousand, Nov. 3 or November 3, 3 or three. A number the sentence \
computes, converts or rounds from theirs is not in them.

Return only this JSON object, with one entry per numbered sentence ({count} in all), in order:
{{"verdicts": [{{"sentence": 1, "verdict": "supported", "why": ""}}]}}
"verdict" is "supported", "partial" or "unsupported". For "partial" and "unsupported", "why" quotes the words of the \
sentence that the passages do not support; for "supported" it is ""."""
MISSING_IDS = "The answer also cites {ids}, which the documents do not hold, so those citations support nothing."
REMINDER = (
    "That reply could not be read. Reply with only the JSON object, with one entry per numbered sentence ({count} in "
    'all) and each "verdict" one of "supported", "partial" or "unsupported": '
    '{{"verdicts": [{{"sentence": 1, "verdict": "supported", "why": ""}}]}}'
)
# Every verdict record names the rubric it was judged under; a resume or a report refuses to mix two.
RUBRIC_DIGEST = hashlib.sha256("\n".join((JUDGE_SYSTEM, JUDGE_PROMPT, MISSING_IDS, REMINDER)).encode()).hexdigest()
# A first try and one retry after an unusable reply.
ATTEMPTS = 2
# Failed calls in a row (the client's own retries spent, or the request refused) that stop the run.
FAILURE_STREAK = 3
PROGRESS_EVERY = 20
_SPACE_BEFORE_PUNCTUATION = re.compile(r" (?=[.,;:!?])")

Verdict = Literal["supported", "partial", "unsupported"]
VERDICTS: tuple[Verdict, ...] = get_args(Verdict)


class UnusableReply(ValueError):
    """A judge reply that gives no verdicts; ``reason`` is no_content, no_json or wrong_verdicts."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class SpendCapReached(RuntimeError):
    """Raised before a call whose worst case could take the run's estimated spend past its cap."""


@dataclass(frozen=True)
class Case:
    """One reply to judge: its item, seed and answer digest, the answer's sentences as the judge reads them, the (id,
    text) of every cited passage the documents hold, and the cited ids they lack."""

    item_id: str
    seed: int
    kind: str | None
    question: str
    answer_sha256: str
    sentences: tuple[str, ...]
    passages: tuple[tuple[str, str], ...]
    missing: tuple[str, ...]


@dataclass(frozen=True)
class Judge:
    """A judge model behind ``client``, the eval run it judges (its calls' ledger purpose is ``judge:<run>``), its
    output budget per call, reasoning included, and its extra request parameters."""

    client: TeacherClient
    model: str
    run: str
    max_tokens: int
    params: dict

    @property
    def purpose(self) -> str:
        return f"judge:{self.run}"


@dataclass
class Spend:
    """A run's estimated USD at per-million-token prices: what answered calls cost plus the most the calls in flight
    can cost, kept under ``cap``."""

    price_in: float
    price_out: float
    cap: float
    spent: float = 0.0
    held: float = 0.0

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.price_in + completion_tokens * self.price_out) / 1e6

    def worst_case(self, messages: list[dict], max_tokens: int) -> float:
        """The most a call can cost: a prompt token per byte of its messages, and its whole output budget."""
        return self.cost(sum(len(message["content"].encode()) for message in messages), max_tokens)

    def reserve(self, worst: float) -> None:
        """Hold ``worst`` for a call about to go out; raises SpendCapReached, holding nothing, when that could take the
        estimate past the cap."""
        if self.spent + self.held + worst > self.cap:
            raise SpendCapReached(
                f"the next call could take the estimated spend past the ${self.cap:g} cap "
                f"(${self.spent:.4f} spent, ${self.held:.4f} in flight)"
            )
        self.held += worst

    def settle(self, held: float, spent: float) -> None:
        """Release a call's hold and add what it cost."""
        self.held -= held
        self.spent += spent


def sentence_text(unit: str) -> str:
    """A scoring.sentences unit as the judge reads it: without the control character that stands for each citation,
    on one line, with no space before punctuation."""
    text = "".join(ch for ch in unit if ch.isspace() or unicodedata.category(ch) != "Cc")
    return _SPACE_BEFORE_PUNCTUATION.sub("", " ".join(text.split()))


def select_cases(items: Sequence[dict], replies: Sequence[dict]) -> tuple[list[Case], Counter]:
    """The replies to judge, in order, and the others counted by why they are not: ``no_answer`` (none, or one with
    no sentence), ``abstained``, or ``answered_unanswerable`` (an answer the deterministic score already marks wrong).
    Raises on a reply to an item the items lack, or a second reply to one item."""
    by_id = {str(item["id"]): item for item in items}
    seen: set[str] = set()
    cases: list[Case] = []
    skipped: Counter = Counter()
    for reply in replies:
        item_id = str(reply["id"])
        if item_id not in by_id:
            raise ValueError(f"a reply names item {item_id}, which the items do not hold")
        if item_id in seen:
            raise ValueError(f"item {item_id} has two replies")
        seen.add(item_id)
        item, answer = by_id[item_id], reply["answer"]
        score = scoring.score_item(item, answer)
        units = tuple(sentence_text(unit) for unit in scoring.sentences(answer or ""))
        if not score.answered or not units:
            skipped["no_answer"] += 1
        elif score.abstained:
            skipped["abstained"] += 1
        elif not score.answerable:
            skipped["answered_unanswerable"] += 1
        else:
            texts = {passage["pid"]: passage["text"] for doc in item["documents"] for passage in doc["passages"]}
            case = Case(
                item_id=item_id,
                seed=int(reply["seed"]),
                kind=item.get("kind"),
                question=item["question"],
                answer_sha256=hashlib.sha256(answer.encode()).hexdigest(),
                sentences=units,
                passages=tuple((pid, texts[pid]) for pid in score.cited if pid in texts),
                missing=score.invalid_cited,
            )
            cases.append(case)
    return cases, skipped


def judge_messages(case: Case) -> list[dict]:
    """The judge's system and user messages for one case: the question, the full text of every cited passage, the
    cited ids the documents lack, the numbered sentences and the rubric."""
    passages = "\n\n".join(f"[{pid}] {text}" for pid, text in case.passages) or "(none)"
    missing = f"\n{MISSING_IDS.format(ids=', '.join(case.missing))}\n" if case.missing else ""
    numbered = "\n".join(f"{n}. {text}" for n, text in enumerate(case.sentences, start=1))
    prompt = JUDGE_PROMPT.format(
        question=case.question, passages=passages, missing=missing, sentences=numbered, count=len(case.sentences)
    )
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": prompt}]


def parse_verdicts(text: str | None, count: int) -> list[tuple[Verdict, str]]:
    """The verdict and its why of sentences 1 to ``count``, read from the JSON object of a judge reply (inside a code
    fence or prose too). Raises UnusableReply when the reply is empty (no_content), holds no JSON object (no_json), or
    does not give exactly one known verdict per sentence (wrong_verdicts)."""
    if not text or not text.strip():
        raise UnusableReply("no_content")
    value = parse_json_reply(text)
    if value is None:
        raise UnusableReply("no_json")
    entries = value.get("verdicts")
    if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
        raise UnusableReply("wrong_verdicts")
    found: dict[int, tuple[Verdict, str]] = {}
    for entry in entries:
        number, verdict = entry.get("sentence"), str(entry.get("verdict", "")).strip().lower()
        if isinstance(number, str) and number.strip().isdigit():
            number = int(number)
        if type(number) is not int or number in found or verdict not in VERDICTS:
            raise UnusableReply("wrong_verdicts")
        found[number] = (verdict, str(entry.get("why") or ""))
    if sorted(found) != list(range(1, count + 1)):
        raise UnusableReply("wrong_verdicts")
    return [found[n] for n in range(1, count + 1)]


async def paced_call(
    judge: Judge, messages: list[dict], spend: Spend, pacer: Pacer
) -> tuple[Completion | None, float]:
    """One call let through by ``pacer`` within the spend cap: its completion (None when the call failed) and its
    estimated cost, the worst case when the service reports no usage. Raises SpendCapReached, or the client's
    TokenCapReached, before sending."""
    worst = spend.worst_case(messages, judge.max_tokens)
    spend.reserve(worst)
    completion, cost = None, 0.0
    try:
        await pacer.wait()
        completion = await asyncio.to_thread(
            judge.client.complete, judge.model, messages, judge.purpose, judge.max_tokens, **judge.params
        )
        if completion is not None:
            reported = completion.prompt_tokens is not None and completion.completion_tokens is not None
            cost = spend.cost(completion.prompt_tokens, completion.completion_tokens) if reported else worst
    finally:
        spend.settle(worst, cost)
    return completion, cost


def verdict_record(
    judge: Judge,
    case: Case,
    usage: dict,
    verdicts: list[tuple[Verdict, str]] | None,
    unparsed: str | None = None,
    reply: str | None = None,
) -> dict:
    """One line of a verdict file: who judged which reply under which rubric, the sentences it read, its verdicts and
    whys (None when unparsed, with the reason and the last reply), and the calls' tokens and estimated USD."""
    return {
        "judge": judge.model,
        "run": judge.run,
        "id": case.item_id,
        "seed": case.seed,
        "kind": case.kind,
        "answer_sha256": case.answer_sha256,
        "rubric": RUBRIC_DIGEST,
        "sentences": list(case.sentences),
        "verdicts": None if verdicts is None else [verdict for verdict, _ in verdicts],
        "why": None if verdicts is None else [why for _, why in verdicts],
        "unparsed": unparsed,
        "reply": reply,
        **usage,
    }


async def judge_case(judge: Judge, case: Case, spend: Spend, pacer: Pacer) -> dict | None:
    """The verdict record of one case. An unusable reply is asked again, up to ATTEMPTS calls: an empty one (a
    reasoning model out of budget) as first asked, any other shown its reply and reminded of the format; the record is
    unparsed after the last, never guessed. None when a call failed."""
    first = judge_messages(case)
    messages = first
    usage = dict.fromkeys(("calls", "prompt_tokens", "completion_tokens", "reasoning_tokens", "usd"), 0)
    for _ in range(ATTEMPTS):
        completion, cost = await paced_call(judge, messages, spend, pacer)
        if completion is None:
            return None
        usage["calls"] += 1
        usage["prompt_tokens"] += completion.prompt_tokens or 0
        usage["completion_tokens"] += completion.completion_tokens or 0
        usage["reasoning_tokens"] += completion.reasoning_tokens
        usage["usd"] += cost
        try:
            return verdict_record(judge, case, usage, parse_verdicts(completion.text, len(case.sentences)))
        except UnusableReply as error:
            unusable = error
        messages = first
        if completion.text and completion.text.strip():
            reminder = REMINDER.format(count=len(case.sentences))
            messages = [
                *first,
                {"role": "assistant", "content": completion.text},
                {"role": "user", "content": reminder},
            ]
    return verdict_record(judge, case, usage, None, unusable.reason, completion.text)


async def judge_all(
    judge: Judge, cases: Sequence[Case], spend: Spend, pacer: Pacer, verdict_file: Path, concurrency: int
) -> tuple[Counter, str | None]:
    """Judge every case, ``concurrency`` at a time, appending each verdict record to ``verdict_file`` as it arrives;
    the counts of judged, unparsed and failed replies, and why the run stopped early (None when it did not). It stops
    starting cases once a call could pass the spend cap or the ledger's token cap, or after FAILURE_STREAK failed
    calls in a row."""
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=concurrency))
    slots = asyncio.Semaphore(concurrency)
    counts: Counter = Counter()
    stopped: str | None = None
    streak = 0

    async def judge_one(case: Case) -> None:
        nonlocal stopped, streak
        async with slots:
            if stopped:
                return
            try:
                record = await judge_case(judge, case, spend, pacer)
            except (SpendCapReached, TokenCapReached) as error:
                stopped = stopped or str(error)
                return
            if record is None:
                counts["failed"] += 1
                streak += 1
                if streak >= FAILURE_STREAK:
                    stopped = stopped or f"{streak} calls in a row failed"
                return
            streak = 0
            append_jsonl(verdict_file, record)
            counts["unparsed" if record["unparsed"] else "judged"] += 1
            done = counts["judged"] + counts["unparsed"]
            if done % PROGRESS_EVERY == 0:
                logger.info(
                    "%d/%d replies done, %d unparsed, $%.4f estimated",
                    done,
                    len(cases),
                    counts["unparsed"],
                    spend.spent,
                )

    await asyncio.gather(*(judge_one(case) for case in cases))
    return counts, stopped


def reply_key(record: dict) -> tuple[str, int, str]:
    """The reply a verdict record judges: its item id, seed and answer digest."""
    return record["id"], record["seed"], record["answer_sha256"]


def pending_cases(cases: Sequence[Case], records: Sequence[dict], model: str) -> list[Case]:
    """The cases ``model`` has no verdict record of yet, parsed or unparsed. Raises when a record was judged under
    another rubric."""
    stale = {record["rubric"] for record in records} - {RUBRIC_DIGEST}
    if stale:
        raise ValueError(f"the verdict file holds verdicts under rubric {sorted(stale)}; pass another --verdicts")
    done = {reply_key(record) for record in records if record["judge"] == model}
    return [case for case in cases if (case.item_id, case.seed, case.answer_sha256) not in done]


def cohen_kappa(pairs: Sequence[tuple[Hashable, Hashable]]) -> float | None:
    """Cohen's kappa of two raters' labels on the same units, (observed - chance) / (1 - chance) agreement, chance
    from each rater's own label shares; None with no units, or when chance agreement is 1 (both give one label
    throughout)."""
    if not pairs:
        return None
    observed = sum(a == b for a, b in pairs) / len(pairs)
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(first[label] * second[label] for label in first) / len(pairs) ** 2
    return None if chance == 1 else (observed - chance) / (1 - chance)


def _share(count: int, total: int) -> float | None:
    return count / total if total else None


def _fully_supported(record: dict) -> bool:
    return all(verdict == "supported" for verdict in record["verdicts"])


def verdict_shares(records: Sequence[dict]) -> dict:
    """Replies, those judged and unparsed, the share of judged replies fully supported (every sentence supported), and
    each verdict's share of their sentences; shares in [0, 1], None over nothing."""
    judged = [record for record in records if record["verdicts"] is not None]
    labels = Counter(verdict for record in judged for verdict in record["verdicts"])
    sentences = sum(labels.values())
    return {
        "replies": len(records),
        "judged": len(judged),
        "unparsed": len(records) - len(judged),
        "fully_supported": _share(sum(_fully_supported(record) for record in judged), len(judged)),
        "sentences": sentences,
        **{verdict: _share(labels[verdict], sentences) for verdict in VERDICTS},
    }


def judge_stats(records: Sequence[dict]) -> dict:
    """verdict_shares of one judge's records, overall and per item kind, with the seeds, the unparsed replies by
    reason, and the calls, tokens and estimated USD spent."""
    tokens = ("calls", "prompt_tokens", "completion_tokens", "reasoning_tokens")
    kinds = sorted({record["kind"] for record in records}, key=str)
    return {
        **verdict_shares(records),
        "seeds": sorted({record["seed"] for record in records}),
        "unparsed_reasons": dict(Counter(record["unparsed"] for record in records if record["unparsed"])),
        **{field: sum(record[field] for record in records) for field in tokens},
        "usd": round(sum(record["usd"] for record in records), 4),
        "by_kind": {str(kind): verdict_shares([r for r in records if r["kind"] == kind]) for kind in kinds},
    }


def agreement(first: Sequence[dict], second: Sequence[dict]) -> dict | None:
    """How two judges agree on the replies both judged: on fully supported (the share that agrees and Cohen's kappa)
    and on each sentence's verdict (the same two); None when they judged no reply in common. Raises when they read one
    answer as different sentences."""
    theirs = {reply_key(record): record for record in second if record["verdicts"] is not None}
    pairs = [
        (mine, theirs[reply_key(mine)]) for mine in first if mine["verdicts"] is not None and reply_key(mine) in theirs
    ]
    if not pairs:
        return None
    for mine, other in pairs:
        if mine["sentences"] != other["sentences"]:
            raise ValueError(
                f"item {mine['id']} seed {mine['seed']}: the judges read the answer as different sentences"
            )
    fully = [(_fully_supported(mine), _fully_supported(other)) for mine, other in pairs]
    sentences = [pair for mine, other in pairs for pair in zip(mine["verdicts"], other["verdicts"], strict=True)]
    return {
        "replies": len(pairs),
        "fully_supported_agreement": _share(sum(a == b for a, b in fully), len(fully)),
        "fully_supported_kappa": cohen_kappa(fully),
        "sentences": len(sentences),
        "sentence_agreement": _share(sum(a == b for a, b in sentences), len(sentences)),
        "sentence_kappa": cohen_kappa(sentences),
    }


def build_report(records: Sequence[dict]) -> dict:
    """Per eval run, each judge's judge_stats and the agreement of every two judges with replies in common. Raises when
    the records mix rubrics or hold one verdict twice."""
    rubrics = sorted({record["rubric"] for record in records})
    if len(rubrics) > 1:
        raise ValueError(f"the verdicts mix rubrics {rubrics}; report each rubric's files apart")
    keys = Counter((record["judge"], *reply_key(record)) for record in records)
    repeated = [key for key, count in keys.items() if count > 1]
    if repeated:
        raise ValueError(f"{len(repeated)} verdicts appear twice, e.g. {repeated[0]}; pass each verdict file once")
    runs: defaultdict[str, defaultdict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        runs[record["run"]][record["judge"]].append(record)
    report: dict = {"rubric": rubrics[0] if rubrics else None, "runs": {}}
    for run, judges in sorted(runs.items()):
        pairs = [(a, b, agreement(judges[a], judges[b])) for a, b in combinations(sorted(judges), 2)]
        report["runs"][run] = {
            "judges": {judge: judge_stats(judged) for judge, judged in sorted(judges.items())},
            "agreement": [{"judges": [a, b], **result} for a, b, result in pairs if result],
        }
    return report


def run_name(run_dir: Path) -> str:
    """An eval run's name as eval.py lays its output out: ``<--out>/<model or adapter>``, the directory's last two
    parts."""
    path = run_dir.resolve()
    return f"{path.parent.name}/{path.name}"


def run_judge(args: argparse.Namespace) -> None:
    """Judge the pending replies of one seed of a run; with --dry-run, show the plan and call nothing."""
    replies_path = Path(args.run_dir) / f"replies_seed{args.seed}.jsonl"
    replies = read_jsonl(replies_path)
    if not replies:
        raise SystemExit(f"{replies_path} holds no replies")
    cases, skipped = select_cases(read_jsonl(args.items), replies)
    cases = cases[: args.limit]
    todo = pending_cases(cases, read_jsonl(args.verdicts), args.model)
    run = run_name(Path(args.run_dir))
    logger.info(
        "%s seed %d: %d replies, not judged %s; %d to judge, %d of them judged by %s already",
        run,
        args.seed,
        len(replies),
        dict(skipped),
        len(cases),
        len(cases) - len(todo),
        args.model,
    )
    spend = Spend(args.price_in, args.price_out, args.max_usd)
    if args.dry_run:
        plan = {
            "to_send": len(todo),
            "worst_case_usd": round(sum(spend.worst_case(judge_messages(c), args.max_tokens) for c in todo), 4),
            "first_request": judge_messages(todo[0]) if todo else None,
        }
        sys.stdout.write(json.dumps(plan, indent=1, ensure_ascii=False) + "\n")
        return
    if not todo:
        return
    # Both files are appended to after each paid call, so their directories must exist before the first.
    for path in (args.verdicts, args.ledger):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    service, spec = resolve_service(args.base_url)
    client = TeacherClient(service, Path(args.key_file).read_text().strip(), Path(args.ledger), args.token_cap, spec)
    judge = Judge(client, args.model, run, args.max_tokens, args.params)
    counts, stopped = asyncio.run(
        judge_all(judge, todo, spend, Pacer(args.rate), Path(args.verdicts), args.concurrency)
    )
    logger.info(
        "%d judged, %d unparsed, %d failed; estimated spend $%.4f of the $%g cap",
        counts["judged"],
        counts["unparsed"],
        counts["failed"],
        spend.spent,
        args.max_usd,
    )
    if stopped:
        logger.warning(
            "stopped early: %s; the verdicts so far are in %s, and a rerun sends only the rest", stopped, args.verdicts
        )
    elif counts["failed"]:
        logger.warning("%d replies have no verdict as their calls failed; a rerun sends only those", counts["failed"])


def run_report(args: argparse.Namespace) -> None:
    """Write build_report over the verdict files to the log and to --out."""
    records = []
    for path in args.verdicts:
        found = read_jsonl(path)
        if not found:
            raise SystemExit(f"{path} holds no verdicts")
        records.extend(found)
    text = json.dumps(build_report(records), indent=1)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    logger.info("%s", text)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    judge = commands.add_parser("judge", help="judge one seed of an eval run")
    judge.set_defaults(handler=run_judge)
    judge.add_argument("--run-dir", required=True, help="eval.py's output directory, holding replies_seed<N>.jsonl")
    judge.add_argument("--items", required=True, help="the eval items (JSONL) the run answered")
    judge.add_argument("--seed", type=int, default=0, help="the seed whose replies are judged (default 0)")
    judge.add_argument("--base-url", required=True, help="the judge's OpenAI-compatible endpoint")
    judge.add_argument("--model", required=True, help="the judge model")
    judge.add_argument("--key-file", required=True, help="file holding the endpoint's key")
    judge.add_argument("--price-in", type=float, required=True, help="USD per million prompt tokens")
    judge.add_argument("--price-out", type=float, required=True, help="USD per million completion tokens")
    judge.add_argument(
        "--max-usd", type=float, required=True, help="stop before this run's estimated spend could pass this"
    )
    judge.add_argument("--max-tokens", type=int, default=4000, help="output budget per call, reasoning included")
    judge.add_argument(
        "--params", type=json.loads, default={}, help="extra request parameters as JSON, e.g. '{\"temperature\": 0}'"
    )
    judge.add_argument("--rate", type=float, default=1.0, help="requests per second, with no burst")
    judge.add_argument("--concurrency", type=int, default=4, help="calls in flight at once")
    judge.add_argument(
        "--limit",
        type=int,
        help="only the first N replies there are to judge, verdict or not (pilots; a larger N adds more)",
    )
    judge.add_argument(
        "--verdicts", required=True, help="verdict records (JSONL); a rerun sends only replies without one"
    )
    judge.add_argument("--ledger", required=True, help="token usage ledger (JSONL), shared by all calls")
    judge.add_argument("--token-cap", type=int, default=20_000_000, help="refuse calls past this many ledger tokens")
    judge.add_argument(
        "--dry-run", action="store_true", help="show the plan and the first request; read no key, call nothing"
    )
    report = commands.add_parser("report", help="report verdict files: per-judge shares and agreement")
    report.set_defaults(handler=run_report)
    report.add_argument("verdicts", nargs="+", help="verdict files the judge command wrote")
    report.add_argument("--out", help="write the report JSON here as well")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    args = parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
