"""Check eval item files against what eval.py and scoring.py need: the file loads as eval.py loads it, each item
renders into the prompt, and each carries the fields the scorer reads, of the types it reads them as. Prints every
problem with its file and item id, and exits non-zero on any.

  python competition/grounded/validate_items.py <items.jsonl> [<items.jsonl> ...]
"""

import argparse
import json
import sys
from pathlib import Path

from eval_items import load_items
from prompts import passage_id
from scoring import item_ids, score_item

# Optional fields the scorer reads as a list of strings: as a bare string it would read the string's characters.
_STRING_LISTS = ("gold_passages", "required_passages", "accepted_answers")


def line_problems(path: Path) -> list[str]:
    """Where a local file the loader refuses goes wrong: each line that is not a JSON object with an id, and each id
    that several lines share."""
    lines: dict[str, list[int]] = {}
    problems = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                problems.append(f"line {number}: not JSON ({error.msg})")
                continue
            if not isinstance(item, dict) or "id" not in item:
                problems.append(f"line {number}: not a JSON object with an id")
                continue
            lines.setdefault(str(item["id"]), []).append(number)
    repeated = {item_id: numbers for item_id, numbers in lines.items() if len(numbers) > 1}
    return problems + [f"item {i}: its id repeats on lines {', '.join(map(str, n))}" for i, n in repeated.items()]


def document_problems(documents: object) -> list[str]:
    """What stops prompts.render_documents: each document must be an object with a title and a list of passages, each
    passage an object with a text and the pid its position gives it."""
    if not isinstance(documents, list):
        return ["documents is not a list"]
    problems = []
    for k, doc in enumerate(documents, start=1):
        if not isinstance(doc, dict) or "title" not in doc or not isinstance(doc.get("passages"), list):
            problems.append(f"document {k} is not an object with a title and a list of passages")
            continue
        for m, passage in enumerate(doc["passages"], start=1):
            if not isinstance(passage, dict) or "pid" not in passage or "text" not in passage:
                problems.append(f"document {k} passage {m} is not an object with a pid and a text")
            elif passage["pid"] != passage_id(k, m):
                problems.append(f"document {k} passage {m} has pid {passage['pid']!r}, not {passage_id(k, m)!r}")
    return problems


def _is_strings(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def field_problems(item: dict) -> list[str]:
    """The fields the scorer reads that are missing, or of a type it would misread or fail on."""
    problems = [] if isinstance(item.get("answerable"), bool) else ["answerable is not true or false"]
    for field in _STRING_LISTS:
        if item.get(field) is not None and not _is_strings(item[field]):
            problems.append(f"{field} is not a list of strings")
    if not isinstance(item.get("gold_answer") or "", str):
        problems.append("gold_answer is not a string")
    prior = item.get("prior_belief")
    if prior is not None and not (isinstance(prior, str) or _is_strings(prior)):
        problems.append("prior_belief is not a string or a list of strings")
    return problems


def item_problems(item: dict) -> list[str]:
    """Every problem one item would give eval.py or scoring.py: a field the prompt or the scorer needs and lacks or
    misreads, what scoring.score_item refuses, and gold passages its documents lack, which the scorer counts as
    invalid citations."""
    problems = [] if "question" in item else ["no question"]
    problems += document_problems(item["documents"]) if "documents" in item else ["no documents"]
    problems += field_problems(item)
    if problems:
        return problems
    try:
        score_item(item, None)
    except ValueError as error:
        return [str(error)]
    missing = sorted(set(item.get("gold_passages") or ()) - item_ids(item))
    if item["answerable"] and missing:
        problems.append(f"gold_passages {missing} are not passages of its documents")
    return problems


def file_problems(source: str) -> tuple[int, list[str]]:
    """The items eval.py would load from ``source`` (0 when it refuses the file) and every problem, each line naming
    the item or the line it concerns."""
    try:
        items = load_items([source], None)
    except (OSError, ValueError, KeyError, TypeError) as error:
        path = Path(source)
        lines = line_problems(path) if path.is_file() else []
        return 0, [f"eval.py's loader refuses the file: {type(error).__name__}: {error}", *lines]
    return len(items), [f"item {item['id']}: {problem}" for item in items for problem in item_problems(item)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="items files: JSONL, or hf://datasets/<repo>@<revision>/<file>")
    args = parser.parse_args()
    failed = False
    for source in args.files:
        count, problems = file_problems(source)
        sys.stdout.writelines(f"{source}: {problem}\n" for problem in problems)
        sys.stdout.write(f"{source}: {count} items, {len(problems)} problems\n")
        failed |= bool(problems)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
