"""Replay rows without a model: a replay prompt as general_eval.py prompts the general check, and the base model's
sampled reply to it as an SFT row whose training render is the text the model wrote, at the profile's template level
(grpo_rollouts' turn shape and render-back check). A row file's messages all carry the same keys, since `datasets` reads a
messages column whose messages differ in keys as JSON."""

from collections.abc import Sequence
from dataclasses import dataclass

import general_check
from grpo_rollouts import Render, TurnShape, renders_back, turn_opening
from model_profiles import ModelProfile, prompt_token_ids


@dataclass(frozen=True)
class ReplayPrompt:
    """A replay prompt ready to sample: its record, the system and user messages a row holds, the eval-mode generation
    prompt's ids, and the opening that prompt writes after the messages' training render."""

    record: dict
    messages: list[dict]
    ids: list[int]
    opening: str


@dataclass(frozen=True)
class Sample:
    """One sampled reply: its text, the engine's finish reason, the token it ended on and its length in tokens."""

    text: str
    finish_reason: str
    stop_token: str
    tokens: int


def require_prompts(records: Sequence[dict]) -> list[dict]:
    """The replay prompt records; raises when there are none, when one has no id or no prompt text, or on a repeated
    id."""
    if not records:
        raise ValueError("there are no replay prompts")
    if any(not record.get("id") or not str(record.get("prompt") or "").strip() for record in records):
        raise ValueError("every replay prompt needs an id and a prompt text")
    ids = [str(record["id"]) for record in records]
    if len(set(ids)) != len(ids):
        raise ValueError(f"replay prompt ids repeat, e.g. {next(i for i in ids if ids.count(i) > 1)}")
    return list(records)


def prepare(tokenizer, profile: ModelProfile, render: Render, record: dict) -> ReplayPrompt:
    """``record``'s prompt as general_check.render_prompt sends it (the neutral system prompt, the profile's eval template
    variables) and the messages a row holds for it; raises when that prompt does not extend the messages' training
    render."""
    messages = [
        {"role": "system", "content": general_check.system_prompt(profile.reasoning_strength)},
        {"role": "user", "content": record["prompt"]},
    ]
    text = general_check.render_prompt(tokenizer, profile, record)
    return ReplayPrompt(record, messages, prompt_token_ids(tokenizer, text), turn_opening(text, render(messages)))


def replay_row(
    prompt: ReplayPrompt,
    sample: Sample,
    shape: TurnShape,
    render: Render,
    tokenizer,
    level: str | None,
    max_length: int | None,
) -> tuple[dict | None, str | None]:
    """The SFT row of a sampled reply (the prompt's messages, the reply as the training template's assistant turn with
    any reasoning as reasoning_content, and ``level`` as reasoning_effort when there is one), or None and why it is
    dropped: cut at the token budget, ended on a token the template does not close the turn with, no turn of the
    template, no answer, rendering differently from the text sampled, or longer than ``max_length``."""
    if sample.finish_reason != "stop":
        return None, "cut_at_max_tokens"
    tail = shape.tail(sample.stop_token)
    if tail is None:
        return None, "ended_without_turn_end"
    turn = prompt.opening + sample.text + tail
    completion = shape.completion(turn)
    if completion is None:
        return None, "unparsed"
    if not completion[-1]["content"].strip():
        return None, "empty_answer"
    if not renders_back(render, prompt.messages, completion, turn):
        return None, "renders_differently"
    closing = len(tokenizer(tail[len(sample.stop_token) :], add_special_tokens=False)["input_ids"])
    if max_length and len(prompt.ids) + sample.tokens + closing > max_length:
        return None, "over_max_length"
    return {
        "messages": [*prompt.messages, *completion],
        **({} if level is None else {"reasoning_effort": level}),
    }, None


def uniform_messages(rows: Sequence[dict]) -> list[dict]:
    """The rows with every message holding the same keys, role and content first: each key some message gives a value
    (the missing ones None), none that every message leaves None."""
    keys = {key for row in rows for message in row["messages"] for key, value in message.items() if value is not None}
    ordered = ["role", "content", *sorted(keys - {"role", "content"})]
    return [
        {**row, "messages": [{key: message.get(key) for key in ordered} for message in row["messages"]]}
        for row in rows
    ]


def verify_renders(profile: ModelProfile, tokenizer, before: Sequence[dict], after: Sequence[dict]) -> None:
    """Raises on the first row whose training render ``after`` differs from ``before`` (rows in the same order)."""
    for index, (old, new) in enumerate(zip(before, after, strict=True)):
        if profile.render_row(tokenizer, old) != profile.render_row(tokenizer, new):
            raise ValueError(f"row {index} renders differently once its messages carry the same keys")
