"""Give generated items a short gold answer and accepted variants, for items written before the teacher was asked for
them.

The teacher sees each answerable item's question, gold answer and gold passages, in batches, and proposes a short
answer of at most 4 words and other ways to write it. The short answer replaces the gold only when it is a sub-span of
the old gold, so the reference reply still contains it; a variant is kept only when it shares a word or number with
the gold. Items that already carry an accepted answer beyond the gold, and abstentions, pass through unchanged.
Writes --out; --items stays as it is.
"""

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from jsonl import read_jsonl, write_jsonl
from scoring import normalize
from teacher_client import SERVICES, TeacherClient
from verify_items import MAX_ANSWER_WORDS, MAX_VARIANT_WORDS, accepted_answers

logger = logging.getLogger(__name__)

VARIANTS_PROMPT = """Each question below comes with its correct answer and the passages that state it. For each \
one, give:
- "short_answer": the answer in at most 4 words, copied from the given answer (drop qualifiers such as "about", \
"approximately", "more than" and any words the question already supplies); the given answer itself if it already \
has at most 4 words.
- "variants": 1 to 5 other ways a correct reply could write the same answer: another date or number format, with \
or without the unit, currency sign or title, an abbreviation or the full name; each at most 6 words.

{questions}

Return only this JSON object: {{"answers": [{{"id": "A1", "short_answer": "...", "variants": ["..."]}}, ...]}}"""


def variant_messages(batch: list[dict]) -> list[dict]:
    """Return the teacher's messages for a batch of items."""
    blocks = []
    for n, item in enumerate(batch, start=1):
        passages = {p["pid"]: p["text"] for d in item["documents"] for p in d["passages"]}
        context = " ".join(passages[g] for g in item["gold_passages"])
        blocks.append(f"A{n}. Question: {item['question']}\nAnswer: {item['gold_answer']}\nPassages: {context}")
    prompt = VARIANTS_PROMPT.format(questions="\n\n".join(blocks))
    return [{"role": "user", "content": prompt}]


def shares_a_token(variant: str, gold: str) -> bool:
    """Return whether a variant and the gold share a word or a number (leading zeros ignored)."""

    def tokens(text: str) -> set[str]:
        return {t.lstrip("0") or "0" for t in normalize(text).split()}

    return bool(tokens(variant) & tokens(gold))


def needs_variants(item: dict) -> bool:
    """Whether an answerable item holds no accepted answer beyond its gold, so the teacher is asked for variants."""
    return bool(item["answerable"]) and len(accepted_answers(item)) <= 1


def apply_variants(item: dict, entry: dict) -> dict:
    """Return the item with the teacher's short answer (when it is a sub-span of the gold) and its kept variants."""
    gold = item["gold_answer"]
    short = str(entry.get("short_answer") or "").strip()
    variants = [str(v).strip() for v in entry.get("variants") or [] if isinstance(v, str)]
    if short and len(short.split()) <= MAX_ANSWER_WORDS and f" {normalize(short)} " in f" {normalize(gold)} ":
        variants, gold = [gold, *variants], short
    kept = [v for v in variants if v and len(v.split()) <= MAX_VARIANT_WORDS and shares_a_token(v, gold)]
    updated = item | {"gold_answer": gold, "accepted_answers": kept}
    return updated | {"accepted_answers": accepted_answers(updated)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True, help="items JSONL to read")
    parser.add_argument("--out", required=True, help="items JSONL to write")
    parser.add_argument("--service", required=True, choices=sorted(SERVICES))
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--key-file", required=True)
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--token-cap", type=int, default=20_000_000)
    parser.add_argument("--batch", type=int, default=20, help="items per teacher call")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=6000)
    parser.add_argument("--dry-run", action="store_true", help="print the first request; read no key, call nothing")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    items = read_jsonl(args.items)
    todo = [i for i, item in enumerate(items) if needs_variants(item)]
    batches = [todo[k : k + args.batch] for k in range(0, len(todo), args.batch)]
    logger.info("%d of %d items need variants, in %d batches", len(todo), len(items), len(batches))
    if args.dry_run:
        if batches:
            messages = variant_messages([items[i] for i in batches[0]])
            sys.stdout.write(json.dumps({"model": args.teacher, "messages": messages}, indent=1) + "\n")
        return
    client = TeacherClient(args.service, Path(args.key_file).read_text().strip(), Path(args.ledger), args.token_cap)

    def run(batch: list[int]) -> dict:
        reply = client.chat_json(
            args.teacher, variant_messages([items[i] for i in batch]), "variants", args.max_tokens, temperature=0.2
        )
        entries = {e.get("id"): e for e in (reply or {}).get("answers") or [] if isinstance(e, dict)}
        return {i: entries.get(f"A{n}") for n, i in enumerate(batch, start=1)}

    shortened = missing = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run, batches):
            for i, entry in result.items():
                if entry is None:
                    missing += 1
                    continue
                updated = apply_variants(items[i], entry)
                shortened += updated["gold_answer"] != items[i]["gold_answer"]
                items[i] = updated
    write_jsonl(args.out, items)
    logger.info("wrote %s: %d gold answers shortened, %d items without a reply", args.out, shortened, missing)


if __name__ == "__main__":
    main()
