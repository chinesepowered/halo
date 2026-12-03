"""Build the general-skills check's fixed items from public Hub datasets at pinned revisions, downloaded anonymously:
GSM8K test problems, MMLU test questions stratified over subjects, IFEval prompts whose every instruction
general_check.py verifies, and BFCL simple single-call items. Each draw ranks rows by a seeded hash of their ids, so the
pinned files give the same items anywhere; the file interleaves the tasks, so any prefix samples each of them.
  python competition/grounded/build_general_items.py --out <data dir>/general_items.jsonl"""

import argparse
import hashlib
import inspect
import itertools
import logging
import math
import pathlib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import pyarrow.parquet as pq
from general_check import INSTRUCTION_CHECKS
from huggingface_hub import hf_hub_download
from jsonl import read_jsonl, write_jsonl

logger = logging.getLogger(__name__)

# Items per task, and the seed of every draw: together with the pinned files they define the check's items.
MATH_ITEMS = 150
KNOWLEDGE_ITEMS = 200
INSTRUCTION_ITEMS = 120
TOOL_ITEMS = 60
SEED = 0
MATH_PROMPT = (
    'Solve the following math problem. End your reply with a final line of the form "Answer: N", where N is the final '
    "number alone.\n\n{question}"
)
KNOWLEDGE_PROMPT = (
    'Answer the following multiple-choice question. End your reply with a final line of the form "Answer: X", where X '
    "is the letter of the correct option.\n\n{question}\n\n{options}"
)
# BFCL's Python type names that JSON Schema spells otherwise, as BFCL's own GORILLA_TO_OPENAPI maps them.
_JSON_SCHEMA_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


@dataclass(frozen=True)
class Source:
    """One file of a public Hub dataset at a pinned revision."""

    repo: str
    revision: str
    path: str

    def locate(self, row: int | str) -> str:
        """Where a row of the file sits: ``<repo>@<revision>/<path>#<row>``."""
        return f"{self.repo}@{self.revision}/{self.path}#{row}"


GSM8K = Source("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet")
MMLU = Source("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", "all/test-00000-of-00001.parquet")
IFEVAL = Source("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", "ifeval_input_data.jsonl")
BFCL_QUESTIONS = Source(
    "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
    "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
    "BFCL_v3_simple.json",
)
BFCL_ANSWERS = Source(BFCL_QUESTIONS.repo, BFCL_QUESTIONS.revision, "possible_answer/BFCL_v3_simple.json")


def read_rows(source: Source) -> list[dict]:
    """The rows of a pinned file, downloaded without a token into the Hub cache: Parquet, or one JSON object a line."""
    path = hf_hub_download(source.repo, source.path, repo_type="dataset", revision=source.revision, token=False)
    return pq.read_table(path).to_pylist() if path.endswith(".parquet") else read_jsonl(path)


def _rank(seed: int, item_id: str) -> str:
    return hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()


def draw(items: Sequence[dict], count: int, seed: int) -> list[dict]:
    """The ``count`` items whose ids hash lowest under ``seed``, in their original order; raises when there are fewer."""
    if count > len(items):
        raise ValueError(f"cannot draw {count} items from {len(items)}")
    chosen = sorted(range(len(items)), key=lambda i: _rank(seed, items[i]["id"]))[:count]
    return [items[i] for i in sorted(chosen)]


def stratified_counts(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Each stratum's share of ``total``, proportional to its size by largest remainder and at least one."""
    quotas = {name: total * size / sum(sizes.values()) for name, size in sizes.items()}
    counts = {name: max(1, math.floor(quota)) for name, quota in quotas.items()}
    remaining = total - sum(counts.values())
    if remaining < 0:
        raise ValueError(f"{len(sizes)} strata cannot each get one of {total} items")
    for name in sorted(quotas, key=lambda name: (counts[name] - quotas[name], name))[:remaining]:
        counts[name] += 1
    return counts


def math_items(rows: list[dict]) -> list[dict]:
    """Every GSM8K row as a math item; its gold is the number after the solution's ####, without thousands commas."""
    return [
        {
            "id": f"gsm8k-{index:04d}",
            "task": "math",
            "prompt": MATH_PROMPT.format(question=row["question"]),
            "answer": row["answer"].rpartition("####")[2].strip().replace(",", ""),
            "source": GSM8K.locate(index),
        }
        for index, row in enumerate(rows)
    ]


def knowledge_items(rows: list[dict]) -> list[dict]:
    """Every MMLU row as a knowledge item with its options lettered A-D; its gold is the correct option's letter."""
    return [
        {
            "id": f"mmlu-{index:05d}",
            "task": "knowledge",
            "subject": row["subject"],
            "prompt": KNOWLEDGE_PROMPT.format(
                question=row["question"],
                options="\n".join(
                    f"{letter}) {choice}" for letter, choice in zip("ABCD", row["choices"], strict=True)
                ),
            ),
            "answer": "ABCD"[row["answer"]],
            "source": MMLU.locate(index),
        }
        for index, row in enumerate(rows)
    ]


def instruction_items(rows: list[dict]) -> list[dict]:
    """The IFEval rows whose every instruction general_check.INSTRUCTION_CHECKS verifies, as instruction-following
    items; raises on a row whose kwargs its checker does not take."""
    items = []
    for row in rows:
        if not set(row["instruction_id_list"]) <= INSTRUCTION_CHECKS.keys():
            continue
        instructions = [
            {"id": instruction_id, "kwargs": kwargs}
            for instruction_id, kwargs in zip(row["instruction_id_list"], row["kwargs"], strict=True)
        ]
        for instruction in instructions:
            inspect.signature(INSTRUCTION_CHECKS[instruction["id"]]).bind("", **instruction["kwargs"])
        items.append(
            {
                "id": f"ifeval-{row['key']}",
                "task": "instruction_following",
                "prompt": row["prompt"],
                "instructions": instructions,
                "source": IFEVAL.locate(row["key"]),
            }
        )
    return items


def json_schema(schema: dict) -> dict:
    """A BFCL parameter schema with JSON Schema's type names, through its properties and items."""
    converted = dict(schema)
    if isinstance(schema.get("type"), str):
        converted["type"] = _JSON_SCHEMA_TYPES.get(schema["type"], schema["type"])
    if isinstance(schema.get("properties"), dict):
        converted["properties"] = {name: json_schema(value) for name, value in schema["properties"].items()}
    if isinstance(schema.get("items"), dict):
        converted["items"] = json_schema(schema["items"])
    return converted


def tool_items(questions: list[dict], answers: list[dict]) -> list[dict]:
    """Every BFCL simple question as a tool item: its user turn, its one function as a JSON Schema tool, and the
    reference call, which names the function the item offers (as BFCL scores it) with each argument's accepted values.
    Raises on a question that is not one user turn offering one function."""
    accepted = {answer["id"]: answer["ground_truth"] for answer in answers}
    items = []
    for question in questions:
        turns, functions, ground_truth = question["question"], question["function"], accepted[question["id"]]
        if [len(turn) for turn in turns] != [1] or turns[0][0]["role"] != "user" or len(functions) != 1:
            raise ValueError(f"BFCL item {question['id']} is not one user turn offering one function")
        if len(ground_truth) != 1:
            raise ValueError(f"BFCL item {question['id']} has {len(ground_truth)} reference calls, not one")
        function = functions[0] | {"parameters": json_schema(functions[0]["parameters"])}
        items.append(
            {
                "id": f"bfcl-{question['id']}",
                "task": "tool_use",
                "prompt": turns[0][0]["content"],
                "tools": [{"type": "function", "function": function}],
                "call": {"name": function["name"], "arguments": next(iter(ground_truth[0].values()))},
                "source": BFCL_QUESTIONS.locate(question["id"]),
            }
        )
    return items


def build_items(
    gsm8k: list[dict],
    mmlu: list[dict],
    ifeval: list[dict],
    bfcl_questions: list[dict],
    bfcl_answers: list[dict],
    seed: int = SEED,
) -> list[dict]:
    """The check's items from the source rows: each task's draw (MMLU per subject, by :func:`stratified_counts`),
    interleaved math, knowledge, instruction following, tool use, math, ... until each task runs out."""
    knowledge = knowledge_items(mmlu)
    by_subject: dict[str, list[dict]] = {}
    for item in knowledge:
        by_subject.setdefault(item["subject"], []).append(item)
    counts = stratified_counts({subject: len(items) for subject, items in by_subject.items()}, KNOWLEDGE_ITEMS)
    chosen = {item["id"] for subject, items in by_subject.items() for item in draw(items, counts[subject], seed)}
    tasks = [
        draw(math_items(gsm8k), MATH_ITEMS, seed),
        [item for item in knowledge if item["id"] in chosen],
        draw(instruction_items(ifeval), INSTRUCTION_ITEMS, seed),
        draw(tool_items(bfcl_questions, bfcl_answers), TOOL_ITEMS, seed),
    ]
    return [item for group in itertools.zip_longest(*tasks) for item in group if item is not None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="the items file to write (JSONL)")
    parser.add_argument("--seed", type=int, default=SEED, help=f"the draws' seed (default {SEED}: the check's items)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sources = (GSM8K, MMLU, IFEVAL, BFCL_QUESTIONS, BFCL_ANSWERS)
    items = build_items(*(read_rows(source) for source in sources), seed=args.seed)
    write_jsonl(args.out, items)
    digest = hashlib.sha256(pathlib.Path(args.out).read_bytes()).hexdigest()
    logger.info("wrote %s: %s, sha256 %s", args.out, dict(Counter(item["task"] for item in items)), digest)


if __name__ == "__main__":
    main()
