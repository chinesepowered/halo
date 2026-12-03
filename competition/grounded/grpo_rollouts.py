"""Offline-GRPO rollouts without a model: which items to sample, a generated reply as the completion messages Halo's
offline GRPO renders back to the same text, and a group's distinct completions with how often each was drawn.

Run alone it is the sampling dry run, calling nothing: it selects the items, renders their prompts with the training
config's template, and reports their token lengths and the requests sample_grpo.py would send. With --check-replies it
also checks that saved generations (eval.py's replies files) parse and render back exactly."""

import argparse
import json
import logging
import random
import re
import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import yaml
from build_sft import TRAIN_SPLITS
from jsonl import read_jsonl
from prompts import build_messages
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

GENERATION_PROMPT = "<|start|>assistant"
TURN_END = "<|eot|>"
# A reply the sampler wrote after the generation prompt, with the prompt put back: at most one reasoning segment, then
# the answer, with no special token inside either body.
_REPLY_RE = re.compile(
    r"(?:<\|start\|>assistant to=self<\|message\|>(?P<reasoning>(?:(?!<\|).)*)<\|eom\|>)?"
    r"<\|start\|>assistant to=user<\|message\|>(?P<answer>(?:(?!<\|).)*)",
    re.DOTALL,
)

Render = Callable[[list[dict]], str]


def select_items(
    items: Sequence[dict], count: int | None, seed: int, exclude: frozenset[str] = frozenset()
) -> list[dict]:
    """``count`` items (every one when None) outside ``exclude``, drawn with ``seed`` so answerable and unanswerable
    items keep their share of the pool; raises when the pool holds fewer, or any item outside the train splits."""
    splits = Counter(item.get("split") for item in items)
    if not splits or not set(splits) <= TRAIN_SPLITS:
        raise ValueError(f"GRPO samples train items only; the pool holds {dict(splits)}")
    pool = [item for item in items if str(item["id"]) not in exclude]
    if count is None:
        return pool
    if count > len(pool):
        raise ValueError(f"asked for {count} items, but only {len(pool)} remain after the exclusions")
    rng = random.Random(seed)
    answerable = [item for item in pool if item["answerable"]]
    unanswerable = [item for item in pool if not item["answerable"]]
    rng.shuffle(answerable)
    rng.shuffle(unanswerable)
    take_unanswerable = round(count * len(unanswerable) / len(pool))
    chosen = unanswerable[:take_unanswerable] + answerable[: count - take_unanswerable]
    rng.shuffle(chosen)
    return chosen


def completion_messages(generated: str) -> list[dict] | None:
    """The assistant message list the chat template writes as ``generated``, the text a sampler returned after the
    prompt's generation prompt with its stop token left out: the `to=user` body as content, a `to=self` segment as
    reasoning_content, which is None without one. Every message carries the same keys: `datasets` reads a column whose
    messages differ in keys as JSON, and Halo's row renderer then splits each rendered completion into characters.
    None for any other shape (a tool call, a second segment, no answer, an empty reasoning segment, which the template
    would not write back)."""
    match = _REPLY_RE.fullmatch(GENERATION_PROMPT + generated)
    if match is None or match["reasoning"] == "":
        return None
    return [{"role": "assistant", "content": match["answer"], "reasoning_content": match["reasoning"]}]


def renders_back(render: Render, prompt: list[dict], completion: list[dict], generated: str) -> bool:
    """Whether the template writes ``prompt + completion`` as ``prompt`` followed by the generation prompt,
    ``generated`` and the turn end: offline GRPO then trains on the text the model sampled."""
    return render(prompt + completion) == render(prompt) + GENERATION_PROMPT + generated + TURN_END


def completion_key(completion: list[dict]) -> str:
    """A completion's identity across files: its messages as canonical JSON."""
    return json.dumps(completion, ensure_ascii=False, sort_keys=True)


def distinct_completions(completions: Sequence[list[dict]]) -> tuple[list[list[dict]], list[int]]:
    """Each distinct completion once, in the order first drawn, and how many times each was drawn."""
    counts = Counter(completion_key(completion) for completion in completions)
    distinct = list({completion_key(completion): completion for completion in completions}.values())
    return distinct, [counts[completion_key(completion)] for completion in distinct]


def build_renderer(tokenizer, template: str) -> Render:
    """The chat template as Halo renders a training row: text, no generation prompt."""
    return lambda messages: tokenizer.apply_chat_template(messages, chat_template=template, tokenize=False)


def _quantiles(values: Sequence[int]) -> dict[str, float]:
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def check_replies(render: Render, items: dict[str, dict], paths: Sequence[str]) -> dict:
    """How many saved generations (eval.py's ``generated``) parse into completion messages and render back exactly."""
    outcomes: Counter = Counter()
    for path in paths:
        for reply in read_jsonl(path):
            item = items.get(str(reply["id"]))
            if item is None:
                outcomes["unknown_item"] += 1
                continue
            completion = completion_messages(reply["generated"])
            if completion is None:
                outcomes["unparsed"] += 1
            elif not renders_back(render, build_messages(item), completion, reply["generated"]):
                outcomes["renders_differently"] += 1
            else:
                outcomes["answer_only" if completion[0]["reasoning_content"] is None else "with_reasoning"] += 1
    return dict(outcomes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", required=True, help="the RL prompt pool: train items JSONL")
    parser.add_argument("--prompts", type=int, help="items to sample (default all)")
    parser.add_argument("--samples", type=int, default=8, help="completions per item")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude", help="items JSONL whose ids are left out of the pool, such as the SFT items")
    parser.add_argument("--config", required=True, help="the offline-GRPO training YAML: its template and caps")
    parser.add_argument("--tokenizer", required=True, help="Glimmer tokenizer: a local directory or a hub id")
    parser.add_argument("--check-replies", nargs="*", default=[], help="eval.py replies files to parse and render")
    parser.add_argument("--check-items", help="the items the --check-replies files answer")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[2]
    template = (root / config["chat_template"]).read_text(encoding="utf-8")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    render = build_renderer(tokenizer, template)

    exclude = frozenset(str(item["id"]) for item in read_jsonl(args.exclude)) if args.exclude else frozenset()
    items = select_items(read_jsonl(args.items), args.prompts, args.seed, exclude)
    lengths = [len(tokenizer(render(build_messages(item)), add_special_tokens=False)["input_ids"]) for item in items]
    over = sum(length > config["max_prompt_length"] for length in lengths)
    plan = {
        "items": len(items),
        "unanswerable": sum(not item["answerable"] for item in items),
        "kinds": dict(Counter(item.get("kind") for item in items)),
        "requests": len(items) * args.samples,
        "prompt_tokens": _quantiles(lengths),
        "prompts_over_max_prompt_length": over,
        "max_prompt_length": config["max_prompt_length"],
    }
    if args.check_replies:
        if not args.check_items:
            raise SystemExit("--check-replies needs --check-items, the items those replies answer")
        answered = {str(item["id"]): item for item in read_jsonl(args.check_items)}
        plan["checked_replies"] = check_replies(render, answered, args.check_replies)
    logger.info(json.dumps(plan, indent=1))
    if over:
        raise SystemExit(f"{over} prompts exceed max_prompt_length; offline GRPO would cut their documents")


if __name__ == "__main__":
    main()
