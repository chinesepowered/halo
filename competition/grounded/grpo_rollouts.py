"""Rollouts without a model: which items to sample, a sampled assistant turn as the completion messages a model
profile's chat template renders back to the same text, and a group's distinct completions with how often each was drawn.

Run alone it is the sampling dry run, calling nothing: it selects the items, renders their prompts with the profile's
training render, and reports their token lengths and the requests sample_grpo.py would send. With --check-replies it
also checks that saved generations (eval.py's replies files) parse and render back exactly."""

import argparse
import json
import logging
import random
import re
import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml
from build_sft import TRAIN_SPLITS
from jinja2.exceptions import TemplateError
from jsonl import read_jsonl
from model_profiles import GLIMMER, ModelProfile, load_tokenizer, require_profile
from prompts import build_messages

logger = logging.getLogger(__name__)

# The probe reply's reasoning and answer: the template's own text around them is the shape of a turn.
_REASONING, _ANSWER = "\x01", "\x02"
_PROBE_PROMPT = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]

Render = Callable[[list[dict]], str]


@dataclass(frozen=True)
class TurnShape:
    """How a training render writes the final assistant turn after its prompt, from the turn's opening through its
    closer: with reasoning (None where the template writes none) and without, each a pattern with the reasoning and
    the answer in place; the closer the template writes after the answer, whose part from the engine's stop token on
    the model does not write; and the tokenizer's added tokens, none of which a reasoning or an answer may hold."""

    reasoned: re.Pattern[str] | None
    plain: re.Pattern[str]
    closer: str
    added_tokens: re.Pattern[str]

    def tail(self, stop: str) -> str | None:
        """What the template writes after a reply the engine ended on the token ``stop``: the closer from ``stop`` on,
        or None when the closer holds no such token (a turn the template does not close there, such as a tool call)."""
        start = self.closer.find(stop)
        return None if start < 0 else self.closer[start:]

    def completion(self, turn: str) -> list[dict] | None:
        """The assistant message list the template writes as ``turn`` (the opening the prompt wrote, the sampled text
        and its tail): the answer as content and the reasoning as reasoning_content, which is None without one. Every
        message carries the same keys: `datasets` reads a column whose messages differ in keys as JSON, and Halo's row
        renderer then splits each rendered completion into characters. None for any other shape: neither pattern
        matches, or an added token sits inside the reasoning or the answer (a tool call, a second segment)."""
        for pattern in (self.reasoned, self.plain):
            match = pattern.fullmatch(turn) if pattern else None
            if match is None:
                continue
            reasoning = match.groupdict().get("reasoning")
            if any(self.added_tokens.search(body) for body in (match["answer"], reasoning or "")):
                return None
            return [{"role": "assistant", "content": match["answer"], "reasoning_content": reasoning}]
        return None


def _turn_pattern(turn: str) -> re.Pattern[str]:
    """``turn`` with the probe's reasoning a non-empty group and its answer a group that may be empty."""
    groups = {_REASONING: "(?P<reasoning>.+?)", _ANSWER: "(?P<answer>.*?)"}
    parts = re.split(f"([{_REASONING}{_ANSWER}])", turn)
    return re.compile("".join(groups.get(part, re.escape(part)) for part in parts), re.DOTALL)


def turn_shape(render: Render, tokenizer) -> TurnShape:
    """The shape of the final assistant turn ``render`` writes, read off probe replies with and without reasoning;
    raises when a probe's render does not extend its prompt's or does not hold its answer once."""
    bare = render(_PROBE_PROMPT)

    def probe(reasoning: str | None) -> str:
        text = render([*_PROBE_PROMPT, {"role": "assistant", "content": _ANSWER, "reasoning_content": reasoning}])
        if not text.startswith(bare) or text.count(_ANSWER) != 1:
            raise ValueError("the chat template does not write a reply once after its prompt, as a training row ends")
        return text[len(bare) :]

    plain, reasoned = probe(None), probe(_REASONING)
    tokens = sorted({token.content for token in tokenizer.added_tokens_decoder.values()}, key=len, reverse=True)
    return TurnShape(
        reasoned=_turn_pattern(reasoned) if _REASONING in reasoned else None,
        plain=_turn_pattern(plain),
        closer=plain.rpartition(_ANSWER)[2],
        added_tokens=re.compile("|".join(map(re.escape, tokens)) if tokens else r"(?!)"),
    )


def turn_opening(prompt_text: str, bare: str) -> str:
    """What the eval's generation prompt writes after the training render of the same messages: the start of the turn
    the model continues. Raises when the eval prompt does not extend the training render."""
    if not prompt_text.startswith(bare):
        raise ValueError("the eval prompt does not start with the training render of its messages")
    return prompt_text[len(bare) :]


def build_renderer(tokenizer, profile: ModelProfile, level: str | None) -> Render:
    """The profile's chat template as Halo renders a training row: text, no generation prompt, at the row level
    ``level`` (None: no level)."""
    return lambda messages: profile.render_row(tokenizer, {"messages": messages, "reasoning_effort": level})


def answer_only(
    shape: TurnShape, profile: ModelProfile, prompt_text: str, opening: str, generated: str, tail: str
) -> tuple[list[dict], str] | None:
    """A sample kept as its answer alone, read with the eval's reply parser, so the model's own reasoning syntax need
    not render back: the assistant message list and the turn it renders as (the opening, the answer and the tail).
    None when the sample holds no answer or an added token sits inside it."""
    answer = profile.split_turn(prompt_text, generated)[2]
    if not answer or shape.added_tokens.search(answer):
        return None
    return [{"role": "assistant", "content": answer, "reasoning_content": None}], opening + answer + tail


def renders_back(render: Render, prompt: list[dict], completion: list[dict], turn: str) -> bool:
    """Whether the template writes ``prompt + completion`` as ``prompt`` followed by ``turn`` (the opening, the sampled
    text and its tail): a trainer then trains on the text the model sampled. A completion the template refuses, such as
    an empty answer, does not render back."""
    try:
        return render(prompt + completion) == render(prompt) + turn
    except TemplateError:
        return False


def row_level(rollout: dict) -> dict:
    """The template level a rollout row's prompt rendered at, as the column a training row carries it in; empty for a
    profile with no level."""
    return {"reasoning_effort": rollout["reasoning_effort"]} if "reasoning_effort" in rollout else {}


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


def completion_key(completion: list[dict]) -> str:
    """A completion's identity across files: its messages as canonical JSON."""
    return json.dumps(completion, ensure_ascii=False, sort_keys=True)


def distinct_completions(completions: Sequence[list[dict]]) -> tuple[list[list[dict]], list[int]]:
    """Each distinct completion once, in the order first drawn, and how many times each was drawn."""
    counts = Counter(completion_key(completion) for completion in completions)
    distinct = list({completion_key(completion): completion for completion in completions}.values())
    return distinct, [counts[completion_key(completion)] for completion in distinct]


def merge_rollouts(runs: Sequence[Sequence[dict]]) -> list[dict]:
    """One rollout row per item from several sampling runs of one model on the same items: the item's distinct
    completions in the order first drawn, each counted as often as the runs drew it. Raises when two runs rendered an
    item's prompt or template level differently."""
    merged: dict[str, dict] = {}
    drawn: dict[str, Counter] = {}
    for rows in runs:
        for row in rows:
            item_id = str(row["item_id"])
            pooled = merged.setdefault(item_id, {**row, "completions": []})
            if pooled["prompt"] != row["prompt"] or row_level(pooled) != row_level(row):
                raise ValueError(
                    f"item {item_id}: the runs rendered its prompt differently; pool runs of one template"
                )
            counts = drawn.setdefault(item_id, Counter())
            for completion, count in zip(row["completions"], row["counts"], strict=True):
                key = completion_key(completion)
                if key not in counts:
                    pooled["completions"].append(completion)
                counts[key] += count
    return [
        {**row, "counts": [drawn[item_id][completion_key(completion)] for completion in row["completions"]]}
        for item_id, row in merged.items()
    ]


def _quantiles(values: Sequence[int]) -> dict[str, float]:
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def check_replies(tokenizer, profile: ModelProfile, items: dict[str, dict], paths: Sequence[str]) -> dict:
    """How many saved generations (eval.py's ``generated``, rendered at the profile's pinned prompt) parse into
    completion messages and render back exactly. A reply file records no stop token, so each tail the closer offers
    is tried in order."""
    render = build_renderer(tokenizer, profile, profile.eval_template_kwargs.get("reasoning_effort"))
    shape = turn_shape(render, tokenizer)
    tails = [shape.closer[match.start() :] for match in shape.added_tokens.finditer(shape.closer)]
    outcomes: Counter = Counter()
    for path in paths:
        for reply in read_jsonl(path):
            item = items.get(str(reply["id"]))
            if item is None:
                outcomes["unknown_item"] += 1
                continue
            prompt = build_messages(item, profile.reasoning_strength)
            opening = turn_opening(profile.render_prompt(tokenizer, item), render(prompt))
            turns = [opening + reply["generated"] + tail for tail in tails]
            parsed = [(shape.completion(turn), turn) for turn in turns]
            parsed = [(completion, turn) for completion, turn in parsed if completion is not None]
            exact = [completion for completion, turn in parsed if renders_back(render, prompt, completion, turn)]
            if not parsed:
                outcomes["unparsed"] += 1
            elif not exact:
                outcomes["renders_differently"] += 1
            else:
                outcomes["answer_only" if exact[0][0]["reasoning_content"] is None else "with_reasoning"] += 1
    return dict(outcomes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", required=True, help="the prompt pool: train items JSONL")
    parser.add_argument("--prompts", type=int, help="items to sample (default all)")
    parser.add_argument("--samples", type=int, default=8, help="completions per item")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--exclude", help="items JSONL whose ids are left out of the pool, such as the SFT items")
    parser.add_argument("--model", default=GLIMMER.hub_id, help="the profile (a hub id model_profiles.PROFILES holds)")
    parser.add_argument("--config", required=True, help="the training YAML the rows feed: its template and caps")
    parser.add_argument("--tokenizer", required=True, help="the model's tokenizer: a local directory or a hub id")
    parser.add_argument("--check-replies", nargs="*", default=[], help="eval.py replies files to parse and render")
    parser.add_argument("--check-items", help="the items the --check-replies files answer")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    profile = require_profile(args.model)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if config.get("chat_template") != profile.chat_template:
        raise SystemExit(
            f"{args.config} trains on {config.get('chat_template')}, but {profile.hub_id}'s profile renders "
            f"{profile.chat_template}"
        )
    tokenizer = load_tokenizer(args.tokenizer)
    render = build_renderer(tokenizer, profile, profile.eval_template_kwargs.get("reasoning_effort"))

    exclude = frozenset(str(item["id"]) for item in read_jsonl(args.exclude)) if args.exclude else frozenset()
    items = select_items(read_jsonl(args.items), args.prompts, args.seed, exclude)
    lengths = [
        len(tokenizer(render(build_messages(item, profile.reasoning_strength)), add_special_tokens=False)["input_ids"])
        for item in items
    ]
    cap_name = "max_prompt_length" if "max_prompt_length" in config else "max_length"
    over = sum(length > config[cap_name] for length in lengths)
    plan = {
        "model": profile.hub_id,
        "items": len(items),
        "unanswerable": sum(not item["answerable"] for item in items),
        "kinds": dict(Counter(item.get("kind") for item in items)),
        "requests": len(items) * args.samples,
        "prompt_tokens": _quantiles(lengths),
        f"prompts_over_{cap_name}": over,
        cap_name: config[cap_name],
    }
    if args.check_replies:
        if not args.check_items:
            raise SystemExit("--check-replies needs --check-items, the items those replies answer")
        answered = {str(item["id"]): item for item in read_jsonl(args.check_items)}
        plan["checked_replies"] = check_replies(tokenizer, profile, answered, args.check_replies)
    logger.info(json.dumps(plan, indent=1))
    if over:
        raise SystemExit(f"{over} prompts exceed {cap_name}; training would cut or drop their rows")


if __name__ == "__main__":
    main()
