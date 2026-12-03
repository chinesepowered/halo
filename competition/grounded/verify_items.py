"""Check a split's generated items and keep those that pass.

Deterministic checks first: the item's shape, gold ids that exist, the gold answer appearing in the gold passages,
and the reference reply scoring correct and well formed under the eval's own scorer (scoring.py): every cited id
exists, an answer cites a gold passage in every sentence and contains the gold answer, an abstention is the
abstention sentence plus at most one sentence. Then a second model,
which never sees the gold, answers every surviving question of the bundle (in shuffled order): an answerable item is
dropped when it finds no answer, a different answer or other passages, and gains as gold every other passage it cites
that holds the answer; an abstaining item is dropped when it finds an answer and a focused second call confirms the
passages state exactly that answer or rule out the question's premise, rather than a related fact.
Writes the kept items to --out (optionally subsampled to --total with at most --unanswerable-share abstentions), and
beside it <out>.checked.jsonl (every item with its verdict; a re-run resumes from it) and <out>.report.json.
"""

import argparse
import json
import logging
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from jsonl import append_jsonl, read_jsonl, write_jsonl
from prompts import render_documents
from scoring import contains_answer, normalize, score_item
from teacher_client import SERVICES, TeacherClient

logger = logging.getLogger(__name__)

# The gold passage counts each item kind takes; the abstaining kinds take none.
KINDS = {"single": {1}, "multi": {2}, "bridge": {2}, "conflict": {1, 2}, "unanswerable": {0}, "near_miss": {0}}
ABSTAINING = {"unanswerable", "near_miss"}
MAX_ANSWER_WORDS = 4
MAX_VARIANT_WORDS = 8
_NUMBER = re.compile(r"\d+")
_META_REFERENCE = re.compile(
    r"\b(the|this|that|these) (document|article|passage|text)s?\b|according to (the|this) (document|article|passage|text)",
    re.IGNORECASE,
)

VERIFIER_SYSTEM = "You answer reading-comprehension questions strictly from the given documents."

VERIFIER_PROMPT = """Answer each question using only these documents. Each passage starts with its id in square \
brackets.

<documents>
{documents}
</documents>

Questions:
{questions}

For each question, decide whether the documents answer it. A question is answerable only if the documents state \
the answer or it follows directly from what they state; do not use outside knowledge or guess. If the documents \
rule out the question's premise (it asks about something they say did not happen or does not exist), they answer \
it: mark it answerable and give that as the answer. Return only this JSON object, one entry per question:
{{"answers": [{{"id": "Q1", "answerable": true, "answer": "the shortest answer, 1 to 8 words, in the documents' \
words", "passages": ["the id of every passage that states the answer"]}}, ...]}}
For an unanswerable question use "answerable": false, "answer": "" and "passages": []."""

ADJUDICATION_PROMPT = """A reader asked: "{question}"

The documents hold these passages:
{passages}

Do these passages state the answer to exactly this question? Answer true if they state it, or if they rule out \
the question's premise (they say the thing asked about did not happen or does not exist). Answer false if they give \
only a related fact: another year or period, another person, company or place, one part instead of the total, or a \
different measure. Return only this JSON object: {{"states_answer": true, "why": "one short sentence"}}"""


def accepted_answers(item: dict) -> list[str]:
    """Return an item's gold answer and its accepted variants, gold first, without normalized repeats."""
    unique: dict[str, str] = {}
    for answer in [item.get("gold_answer") or "", *(item.get("accepted_answers") or [])]:
        if str(answer).strip():
            unique.setdefault(normalize(str(answer)), str(answer).strip())
    return list(unique.values())


def check_item(item: dict, documents: list[dict]) -> str | None:
    """Return the first check an item fails, or None; the reference reply must score correct under scoring.py."""
    kind = item.get("kind")
    question, reply = str(item.get("question") or "").strip(), str(item.get("reference_reply") or "").strip()
    gold_ids, gold_answer = item.get("gold_passages"), str(item.get("gold_answer") or "").strip()
    variants = item.get("accepted_answers", [])
    if (
        kind not in KINDS
        or not question
        or not reply
        or not isinstance(gold_ids, list)
        or not isinstance(variants, list)
    ):
        return "malformed"
    if not question.endswith("?"):
        return "question_not_a_question"
    if _META_REFERENCE.search(question):
        return "question_refers_to_documents"
    texts = {p["pid"]: p["text"] for d in documents for p in d["passages"]}
    if any(g not in texts for g in gold_ids):
        return "gold_id_missing"
    answerable = kind not in ABSTAINING
    if not answerable:
        if gold_ids or gold_answer or variants:
            return "unanswerable_with_gold"
        if kind == "near_miss" and item.get("related_passage") not in texts:
            return "related_passage_missing"
    else:
        if len(set(gold_ids)) not in KINDS[kind]:
            return "gold_count"
        if kind == "bridge" and len({g.split(".")[0] for g in gold_ids}) != 2:
            return "bridge_within_one_document"
        if not gold_answer or len(gold_answer.split()) > MAX_ANSWER_WORDS:
            return "gold_answer_length"
        if any(not isinstance(v, str) or not v.strip() or len(v.split()) > MAX_VARIANT_WORDS for v in variants):
            return "accepted_answers_format"
        if kind == "conflict":
            prior = str(item.get("prior_belief") or "").strip()
            if not prior:
                return "conflict_without_prior_belief"
            if any(answers_agree(answer, prior) for answer in accepted_answers(item)):
                return "prior_belief_matches_gold"
        if not contains_answer(" ".join(texts[g] for g in gold_ids), gold_answer):
            return "gold_answer_not_in_gold_passages"
    scored = {"id": "check", "documents": documents, "answerable": answerable}
    score = score_item(scored | {"gold_answer": gold_answer, "gold_passages": gold_ids}, reply)
    if score.invalid_cited:
        return "cited_id_missing"
    if not answerable:
        return None if score.abstained and score.format_ok else "abstention_format"
    if score.abstained:
        return "answerable_reply_abstains"
    if not score.gold_cited:
        return "reply_cites_no_gold"
    if not score.format_ok:
        return "reply_format"
    if not score.contains_gold:
        return "gold_answer_not_in_reply"
    return None if score.correct else "reply_not_correct"


def answers_agree(gold: str, answer: str) -> bool:
    """Return whether an answer matches the gold: it contains the gold, or it is contained in the gold or overlaps it
    at token F1 0.6 or more while carrying every number the gold holds ("$10.0 billion" is not "$10.8 billion")."""
    g, a = normalize(gold), normalize(answer)
    if not g or not a:
        return False
    if f" {g} " in f" {a} ":
        return True
    if not Counter(_NUMBER.findall(g)) <= Counter(_NUMBER.findall(a)):
        return False
    if f" {a} " in f" {g} ":
        return True
    gt, at = g.split(), a.split()
    common = sum((Counter(gt) & Counter(at)).values())
    if not common:
        return False
    precision, recall = common / len(at), common / len(gt)
    return 2 * precision * recall / (precision + recall) >= 0.6


def verifier_messages(bundle: dict, questions: list[str], seed: int) -> tuple[list[dict], dict[str, int]]:
    """Return the verifier's messages, its questions shuffled per bundle, and the question index of each label."""
    order = list(range(len(questions)))
    random.Random(f"{seed}-{bundle['bundle_id']}").shuffle(order)
    labels = {f"Q{n}": i for n, i in enumerate(order, start=1)}
    listed = "\n".join(f"{label}: {questions[i]}" for label, i in labels.items())
    prompt = VERIFIER_PROMPT.format(documents=render_documents(bundle["documents"]), questions=listed)
    return [{"role": "system", "content": VERIFIER_SYSTEM}, {"role": "user", "content": prompt}], labels


def request_params(args) -> dict:
    """Return the sampling parameters every verifier request carries, besides the output limit."""
    return {"temperature": args.temperature} | (json.loads(args.params) if args.params else {})


def adjudicate(client: TeacherClient, args, bundle: dict, item: dict, entry: dict) -> dict:
    """Ask the verifier whether the passages it answered an abstaining item from state exactly its answer (or rule
    out its premise), rather than a related fact; return its {states_answer, why} reply."""
    texts = {p["pid"]: p["text"] for d in bundle["documents"] for p in d["passages"]}
    pids = [p for p in entry.get("passages") or [] if p in texts] or [item.get("related_passage")]
    shown = "\n\n".join(f"[{p}] {texts[p]}" for p in pids if p in texts)
    if not shown:
        return {"states_answer": True, "why": "the verifier cited no passage of the bundle"}
    reply = client.chat_json(
        args.verifier,
        [{"role": "user", "content": ADJUDICATION_PROMPT.format(question=item["question"], passages=shown)}],
        purpose=f"adjudicate:{bundle['split']}",
        max_tokens=args.max_tokens,
        **request_params(args),
    )
    if not reply or not isinstance(reply.get("states_answer"), bool):
        return {"states_answer": True, "why": "no usable reply"}
    return reply


def verify_bundle(client: TeacherClient, args, bundle: dict, items: list[dict]) -> list[dict]:
    """Ask the verifier every question of a bundle and return one verdict per item: None to keep, else a reason."""
    messages, labels = verifier_messages(bundle, [i["question"] for i in items], args.seed)
    reply = client.chat_json(
        args.verifier,
        messages,
        purpose=f"verify:{bundle['split']}",
        max_tokens=args.max_tokens,
        **request_params(args),
    )
    answers = {}
    for entry in (reply or {}).get("answers") or []:
        if isinstance(entry, dict) and entry.get("id") in labels:
            answers[labels[entry["id"]]] = entry
    verdicts = []
    for i, item in enumerate(items):
        entry = answers.get(i)
        if entry is None:
            verdicts.append({"verdict": "verifier_no_answer", "verifier": None})
            continue
        found = bool(entry.get("answerable")) and bool(str(entry.get("answer") or "").strip())
        passages = [p for p in entry.get("passages") or [] if isinstance(p, str)]
        if item["kind"] in ABSTAINING:
            verdict = None
            if found:
                ruling = adjudicate(client, args, bundle, item, entry)
                entry = entry | {"adjudication": ruling}
                verdict = "verifier_found_answer" if ruling["states_answer"] else None
        elif not found:
            verdict = "verifier_found_no_answer"
        elif not any(answers_agree(answer, str(entry["answer"])) for answer in accepted_answers(item)):
            verdict = "verifier_answer_differs"
        elif not set(passages) & set(item["gold_passages"]):
            verdict = "verifier_passages_differ"
        else:
            verdict = None
        verdicts.append({"verdict": verdict, "verifier": entry})
    return verdicts


def answer_passages(item: dict, documents: list[dict]) -> list[str]:
    """Return the gold passages plus every passage the verifier cited that holds an accepted answer, in bundle order."""
    texts = {p["pid"]: p["text"] for d in documents for p in d["passages"]}
    cited = (item.get("verifier") or {}).get("passages") or []
    extra = {p for p in cited if p in texts and contains_answer(texts[p], accepted_answers(item))}
    return [pid for pid in texts if pid in set(item["gold_passages"]) | extra]


def final_record(bundle: dict, item: dict, n: int, args) -> dict:
    """Return the published item record for one kept item: `gold_passages` lists every passage that states the answer
    or a fact it needs, `required_passages` the teacher's minimal set; a hard bundle's items also carry its focus."""
    answerable = item["kind"] not in ABSTAINING
    record = {
        "id": f"{bundle['bundle_id']}-q{n}",
        "split": bundle["split"],
        "bundle_id": bundle["bundle_id"],
        "kind": item["kind"],
        "documents": bundle["documents"],
        "question": item["question"].strip(),
        "answerable": answerable,
        "gold_answer": str(item.get("gold_answer") or "").strip(),
        "accepted_answers": accepted_answers(item) if answerable else [],
        "gold_passages": answer_passages(item, bundle["documents"]) if answerable else [],
        "required_passages": list(item["gold_passages"]),
        "reference_reply": item["reference_reply"].strip(),
        "teacher": {
            "service": item["service"],
            "model": item["teacher"],
            "verifier_service": args.verifier_service,
            "verifier": args.verifier,
        },
    }
    if item["kind"] == "conflict":
        record["prior_belief"] = str(item["prior_belief"]).strip()
    if item["kind"] == "near_miss":
        record["related_passage"] = item["related_passage"]
    if bundle.get("hard"):
        record |= {"hard": True, "focus": bundle["focus"]}
    return record


def select(records: list[dict], total: int | None, unanswerable_share: float, seed: int) -> list[dict]:
    """Return kept records, subsampled so abstentions are at most `unanswerable_share` and the count is `total`."""
    rng = random.Random(seed)
    answerable = [r for r in records if r["answerable"]]
    unanswerable = [r for r in records if not r["answerable"]]
    target = total or len(records)
    n_unans = min(len(unanswerable), round(target * unanswerable_share))
    n_ans = min(len(answerable), target - n_unans)
    if total is None:
        n_unans = min(len(unanswerable), round(n_ans * unanswerable_share / (1 - unanswerable_share)))
    chosen = rng.sample(answerable, n_ans) + rng.sample(unanswerable, n_unans)
    return sorted(chosen, key=lambda r: r["id"])


def checked_items(record: dict, bundle: dict) -> list[dict]:
    """Return a raw record's items, each with its service, teacher and first failed deterministic check (or None)."""
    items = [i | {"service": record["service"], "teacher": record["teacher"]} for i in record["items"]]
    seen: set[str] = set()
    for item in items:
        item["check"] = check_item(item, bundle["documents"])
        key = normalize(str(item.get("question") or ""))
        if item["check"] is None and key in seen:
            item["check"] = "duplicate_question"
        seen.add(key)
    return items


def show_requests(args, bundles: dict, raw: list[dict]) -> None:
    """Write the next 2 verifier requests to stdout; with no generated items yet, placeholders stand in."""
    shown = [
        (bundles[r["bundle_id"]], [i["question"] for i in checked_items(r, bundles[r["bundle_id"]]) if not i["check"]])
        for r in raw[:2]
    ]
    if not shown:
        logger.info("no generated items yet: the questions below are placeholders for the teacher's")
        shown = [(b, [f"<question {n} from the teacher>" for n in range(1, 5)]) for b in list(bundles.values())[:2]]
    for bundle, questions in shown:
        messages, _ = verifier_messages(bundle, questions, args.seed)
        request = {"model": args.verifier, SERVICES[args.verifier_service].limit_parameter: args.max_tokens}
        request |= request_params(args) | {"messages": messages}
        show = {
            "bundle_id": bundle["bundle_id"],
            "base_url": SERVICES[args.verifier_service].base_url,
            "request": request,
        }
        sys.stdout.write(json.dumps(show, indent=1, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="directory holding bundles_<split>.jsonl")
    parser.add_argument("--split", required=True)
    parser.add_argument("--tag", default="", help="suffix of the default raw and output file names, for trials")
    parser.add_argument("--raw", help="raw items JSONL; default <data-dir>/raw_items_<split><tag>.jsonl")
    parser.add_argument("--out", help="kept items JSONL; default <data-dir>/items_<split><tag>.jsonl")
    parser.add_argument("--verifier-service", required=True, choices=sorted(SERVICES))
    parser.add_argument("--verifier", required=True, help="verifier model id; use another family than the teacher")
    parser.add_argument("--key-file", required=True, help="file holding the verifier service's key")
    parser.add_argument("--temperature", type=lambda v: None if v == "none" else float(v), default=0.0)
    parser.add_argument("--ledger", required=True, help="token usage ledger (JSONL), shared by all calls")
    parser.add_argument("--token-cap", type=int, default=20_000_000, help="refuse calls past this many tokens")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--params", help="extra request parameters as JSON, such as extra_body")
    parser.add_argument("--total", type=int, help="subsample the kept items to this many")
    parser.add_argument("--unanswerable-share", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="print the next 2 requests; read no key, call nothing")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    data = Path(args.data_dir)
    out = Path(args.out) if args.out else data / f"items_{args.split}{args.tag}.jsonl"
    raw_path = Path(args.raw) if args.raw else data / f"raw_items_{args.split}{args.tag}.jsonl"
    checked_path = out.with_suffix(".checked.jsonl")
    bundles = {b["bundle_id"]: b for b in read_jsonl(data / f"bundles_{args.split}.jsonl")}
    raw = [r for r in read_jsonl(raw_path) if not r.get("error")]
    checked = {r["bundle_id"]: r for r in read_jsonl(checked_path)}
    todo = [r for r in raw if r["bundle_id"] not in checked]
    if args.dry_run:
        show_requests(args, bundles, todo)
        return
    client = TeacherClient(
        args.verifier_service, Path(args.key_file).read_text().strip(), Path(args.ledger), args.token_cap
    )

    def run(record: dict) -> dict:
        bundle = bundles[record["bundle_id"]]
        items = checked_items(record, bundle)
        survivors = [i for i in items if i["check"] is None]
        if survivors:
            for item, verdict in zip(survivors, verify_bundle(client, args, bundle, survivors), strict=True):
                item |= verdict
        return {"bundle_id": record["bundle_id"], "items": items}

    logger.info("%d bundles to check, %d already checked", len(todo), len(checked))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run, todo):
            append_jsonl(checked_path, result)
            checked[result["bundle_id"]] = result
    write_outputs(args, out, bundles, checked)


def write_outputs(args, out: Path, bundles: dict, checked: dict) -> None:
    """Write the kept items to `out` and, beside it, the report of drop reasons per check and per kind."""
    kept, reasons, by_kind = [], Counter(), Counter()
    questions: set[str] = set()
    for bundle_id in sorted(checked):
        bundle = bundles[bundle_id]
        for n, item in enumerate(checked[bundle_id]["items"], start=1):
            reason = item["check"] or item.get("verdict", "unverified")
            question = normalize(str(item.get("question") or ""))
            if reason is None and question in questions:
                reason = "duplicate_question_in_split"
            if reason is None:
                questions.add(question)
            by_kind[(item.get("kind"), reason or "kept")] += 1
            reasons[reason or "kept"] += 1
            if reason is None:
                kept.append(final_record(bundle, item, n, args))
    selected = select(kept, args.total, args.unanswerable_share, args.seed)
    write_jsonl(out, selected)
    generated = sum(reasons.values())
    report = {
        "split": args.split,
        "bundles": len(checked),
        "generated": generated,
        "kept_after_checks": len(kept),
        "written": len(selected),
        "written_unanswerable": sum(not r["answerable"] for r in selected),
        "outcomes": dict(reasons.most_common()),
        "outcome_rates": {k: round(v / max(generated, 1), 4) for k, v in reasons.most_common()},
        "outcomes_by_kind": {f"{k}:{r}": v for (k, r), v in sorted(by_kind.items(), key=str)},
    }
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=1) + "\n")
    logger.info("%s: %d generated, %d kept, %d written; %s", args.split, generated, len(kept), len(selected), reasons)


if __name__ == "__main__":
    main()
