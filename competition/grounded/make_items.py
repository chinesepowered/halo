"""Generate grounded question-answer items for a split's bundles with a teacher model.

Per bundle the teacher writes two single-passage questions, one that needs two passages (two documents when the
bundle has several) and one plausible question the documents do not answer. Per hard bundle (4-5 documents, two of
them in focus) it writes a single-passage question on each focus document, a bridge across the two, a knowledge
conflict with the earlier answer a model would likely give, and two near-miss questions the documents do not answer
although they hold a related fact. Each answerable item has a gold answer of at most 4 words, accepted variants, its
gold passage ids and a reference reply in the task's format. Bundles of a later round are asked to avoid the questions
earlier rounds wrote for the same documents. Appends one record per bundle to --out (default
<data-dir>/raw_items_<split><tag>.jsonl); a re-run skips bundles already written.
"""

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

from jsonl import append_jsonl, read_jsonl
from prompts import ABSTENTION, render_documents
from teacher_client import SERVICES, TeacherClient, TokenCapReached

logger = logging.getLogger(__name__)

TEACHER_SYSTEM = "You write evaluation data for a grounded question-answering task. You are exact and literal."

_QUESTION_RULES = """Rules for every question:
- Self-contained: name the specific entity, event, product or place. Never write "the document", "the article", \
"the passage", "the text" or "according to".
- One short, factual, unambiguous answer: a number, date, name, place or short phrase. No yes/no, opinion or \
open-ended "why" or "how" questions.
- Do not copy a sentence from the passage into the question; paraphrase."""

_ANSWER_FIELDS = """- "gold_answer": the shortest span that answers the question, at most 4 words, copied character for character \
from one of the gold passages.
- "accepted_answers": 1 to 5 other ways a correct reply could write the same answer: another date or number format, \
with or without the unit, currency sign or title, an abbreviation or the full name; each at most 6 words.
- "gold_passages": the ids of the passages that hold the answer and the facts it needs.
- "reference_reply": 1 to 3 short sentences that answer directly and contain the gold_answer exactly as written. \
End every sentence with the ids of the passages that support it, in square brackets before the final period, \
such as "The council approved the plan on Nov. 12 [D1.P4]." or "... [D1.P2][D2.P5]." Cite only passages that \
support the sentence, state nothing the cited passages do not support, and never mention "the documents" or \
"the passage"."""

GENERATION_PROMPT = """Below are {count} split into passages. Each passage starts with its id in square brackets.

<documents>
{documents}
</documents>

Write exactly 4 questions about these documents, in this order:
1. kind "single": answerable from ONE passage (1 gold passage).
2. kind "single": answerable from ONE passage; a different passage and a different fact than question 1.
3. kind "multi": answering it needs facts from TWO different passages (2 gold passages), so one passage alone is \
not enough: the question names something that only one passage identifies and asks for a fact that only the other \
passage holds (for example "How many jobs will the factory that builds bus batteries create?" when one passage says \
what the factory builds and another how many jobs it creates). {multi_scope}Never join two separate questions with \
"and", and never compare unrelated facts (which came first, which is larger).
4. kind "unanswerable": a plausible, specific question on the same topic, about the same people, organizations or \
events, that a reader of these documents might ask, but that the documents do NOT answer: the answer is neither \
stated nor directly inferable. No false premise, and no question about the documents themselves.

{rules}
{avoid}
For kinds "single" and "multi":
{answer_fields}

For kind "unanswerable":
- "gold_answer": "", "accepted_answers": [] and "gold_passages": [].
- "reference_reply": exactly "{abstention}" then ONE short sentence that says what the documents do report on the \
topic and what they leave out, ending with the id of the passage it describes in square brackets, such as \
"They report the council's budget vote but not the parks department's share [D1.P3]."

Return only this JSON object, with no other text:
{{"items": [{{"kind": "single", "question": "...", "gold_answer": "...", "accepted_answers": ["..."], \
"gold_passages": ["D1.P3"], "reference_reply": "..."}}, ...]}}"""

HARD_PROMPT = """Below are {count} documents split into passages. Each passage starts with its id in square brackets. \
Documents {focus_a} and {focus_b} are the focus: every question is about them. The other documents are \
distractors on similar topics from the same weeks.

<documents>
{documents}
</documents>

Write these questions, in this order:
1. kind "single", one about {focus_a} and one about {focus_b}: answerable from ONE passage (1 gold passage). Prefer \
a fact for which another document states a similar fact about something else (another city, company, product, date \
or figure), so that a careless reader would pick the wrong one.
2. kind "bridge": the question names something that only one focus document identifies and asks for a fact that \
only the other focus document holds, so the answer needs one passage from each (2 gold passages, one in {focus_a} \
and one in {focus_b}); for example "Who chairs the board that approved the 2027 budget?" when one document says \
which board approved the budget and the other names its chair. {shared}Write it only if the two focus documents \
share a person, organization, place or event; otherwise leave it out.
3. kind "conflict": a question whose answer, as a focus document states it explicitly, differs from what a language \
model trained before November 2026 would likely answer: a new office-holder, an updated figure, a changed rule or \
price, a new record or result (1 or 2 gold passages). Put that likely earlier answer in "prior_belief". Write it only \
if the document states the new fact explicitly and the earlier answer is specific and plausible; otherwise leave it \
out.
4. kind "near_miss", two of them: plausible questions about the focus documents that the documents do NOT answer, \
although they hold a closely related fact: the 2027 figure when the documents give only the 2026 one, the figure \
for one company when the documents give it only for another, a total when the documents give only one part. Put \
the id of the passage with the related fact in "related_passage". No false premise: never ask about something the \
documents say did not happen or does not exist (the amount of a settlement they say was not reached), since the \
documents answer such a question by ruling it out.

{rules}

For kinds "single", "bridge" and "conflict":
{answer_fields}

For kind "near_miss":
- "gold_answer": "", "accepted_answers": [], "gold_passages": [] and "related_passage": the passage id.
- "reference_reply": exactly "{abstention}" then ONE short sentence that says what the documents give instead, \
ending with the related passage's id in square brackets, such as "They give the 2026 figure, $4.1 million, but not \
the 2027 one [D2.P3]."

Return only this JSON object, with no other text:
{{"items": [{{"kind": "single", "question": "...", "gold_answer": "...", "accepted_answers": ["..."], \
"gold_passages": ["D1.P3"], "reference_reply": "..."}}, {{"kind": "conflict", ..., "prior_belief": "..."}}, \
{{"kind": "near_miss", ..., "related_passage": "D2.P3"}}]}}"""


def generation_messages(bundle: dict, avoid: list[str]) -> list[dict]:
    """Return the teacher's messages for one bundle, the hard prompt for a hard bundle; `avoid` lists questions earlier
    rounds asked on its documents."""
    n_docs = len(bundle["documents"])
    fields = {
        "documents": render_documents(bundle["documents"]),
        "rules": _QUESTION_RULES,
        "answer_fields": _ANSWER_FIELDS,
        "abstention": ABSTENTION,
    }
    if bundle.get("hard"):
        focus_a, focus_b = bundle["focus"]
        names = ", ".join(bundle.get("shared_entities") or [])
        common = f"Both focus documents name: {names}; a bridge can build on one of them. " if names else ""
        prompt = HARD_PROMPT.format(count=n_docs, focus_a=focus_a, focus_b=focus_b, shared=common, **fields)
    else:
        avoid_text = ""
        if avoid:
            listed = "\n".join(f"  - {q}" for q in avoid[:12])
            avoid_text = (
                f"- Ask about different facts than these questions, already asked on these documents:\n{listed}\n"
            )
        prompt = GENERATION_PROMPT.format(
            count="one document" if n_docs == 1 else f"{n_docs} documents",
            multi_scope="Use two documents only when they report on the same event, organization or topic; "
            "otherwise use two passages of one document. "
            if n_docs > 1
            else "",
            avoid=avoid_text,
            **fields,
        )
    return [{"role": "system", "content": TEACHER_SYSTEM}, {"role": "user", "content": prompt}]


def request_params(args) -> dict:
    """Return the sampling parameters every generation request carries, besides the output limit."""
    return {"temperature": args.temperature} | (json.loads(args.params) if args.params else {})


def show_requests(args, bundles: list[dict], avoid: list[list[str]]) -> None:
    """Write the requests the next bundles would send to stdout: base URL, model, parameters and full messages."""
    service = SERVICES[args.service]
    for bundle, asked in zip(bundles, avoid, strict=True):
        request = {"model": args.teacher, service.limit_parameter: args.max_tokens}
        request |= request_params(args) | {"messages": generation_messages(bundle, asked)}
        show = {"bundle_id": bundle["bundle_id"], "base_url": service.base_url, "request": request}
        sys.stdout.write(json.dumps(show, indent=1, ensure_ascii=False) + "\n")


def generate(client: TeacherClient, args, bundle: dict, avoid: list[str]) -> dict:
    """Return the bundle's raw generation record: the teacher's items, or an error."""
    reply = client.chat_json(
        args.teacher,
        generation_messages(bundle, avoid),
        purpose=f"generate:{bundle['split']}",
        max_tokens=args.max_tokens,
        **request_params(args),
    )
    record = {"bundle_id": bundle["bundle_id"], "split": bundle["split"], "service": args.service}
    record["teacher"] = args.teacher
    items = reply.get("items") if reply else None
    if not isinstance(items, list):
        return record | {"error": "no_items", "items": []}
    return record | {"items": [i for i in items if isinstance(i, dict)]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="directory holding bundles_<split>.jsonl")
    parser.add_argument("--split", required=True)
    parser.add_argument("--service", required=True, choices=sorted(SERVICES), help="service hosting the teacher")
    parser.add_argument("--teacher", required=True, help="teacher model id on the service")
    parser.add_argument("--key-file", required=True, help="file holding the service's key")
    parser.add_argument("--tag", default="", help="suffix of the output file, for trials")
    parser.add_argument("--out", help="raw items JSONL to append to; default <data-dir>/raw_items_<split><tag>.jsonl")
    parser.add_argument("--ledger", required=True, help="token usage ledger (JSONL), shared by all calls")
    parser.add_argument("--token-cap", type=int, default=20_000_000, help="refuse calls past this many tokens")
    parser.add_argument("--limit", type=int, help="generate for the first N bundles only")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=6000)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--params", help="extra request parameters as JSON, such as extra_body")
    parser.add_argument("--dry-run", action="store_true", help="print the next 2 requests; read no key, call nothing")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    data = Path(args.data_dir)
    all_bundles = read_jsonl(data / f"bundles_{args.split}.jsonl")
    documents_of = {b["bundle_id"]: b["documents"] for b in all_bundles}
    bundles = all_bundles[: args.limit]
    out = Path(args.out) if args.out else data / f"raw_items_{args.split}{args.tag}.jsonl"
    done = {r["bundle_id"] for r in read_jsonl(out) if not r.get("error")}
    asked: dict[str, list[str]] = {}

    def remember(record: dict) -> None:
        for doc in documents_of[record["bundle_id"]]:
            asked.setdefault(doc["doc_id"], []).extend(str(i.get("question", "")) for i in record["items"])

    for record in read_jsonl(out):
        if not record.get("error"):
            remember(record)
    client = None
    for round_no in sorted({b["round"] for b in bundles}):
        todo = [b for b in bundles if b["round"] == round_no and b["bundle_id"] not in done]
        avoid = [[q for d in b["documents"] for q in asked.get(d["doc_id"], [])] for b in todo]
        logger.info("round %d: %d bundles to generate", round_no, len(todo))
        if args.dry_run:
            if todo:
                show_requests(args, todo[:2], avoid[:2])
                return
            continue
        if client is None:
            key = Path(args.key_file).read_text().strip()
            client = TeacherClient(args.service, key, Path(args.ledger), args.token_cap)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            try:
                records = pool.map(partial(generate, client, args), todo, avoid)
                for bundle, record in zip(todo, records, strict=True):
                    append_jsonl(out, record)
                    remember(record)
                    flag = " ERROR" if "error" in record else ""
                    logger.info("%s: %d items%s", bundle["bundle_id"], len(record["items"]), flag)
            except TokenCapReached as error:
                logger.error("stopping: %s", error)
                return
    if client is not None:
        logger.info("%s tokens used so far (ledger): %d", args.service, client.used)


if __name__ == "__main__":
    main()
