"""Replay rows without a model: a replay prompt as general_eval.py prompts the general check (with its tools, for a tool
prompt), and the base model's sampled reply to it as an SFT row whose training render is the text the model wrote, at
the profile's template level: an answer as the template's assistant turn (grpo_rollouts' turn shape), or one tool call
as the assistant's tool_calls under the row's tools column, its turn closed where the template closes a call's. A row
file has one column set and its messages one key set, since `datasets` reads a messages column whose messages differ in
keys as JSON."""

import json
from collections.abc import Sequence
from dataclasses import dataclass

import general_check
from grpo_rollouts import Render, TurnShape, renders_back, turn_opening
from model_profiles import ModelProfile, prompt_token_ids
from scoring import split_reply

# The column a row's tools are in, as JSON text (Halo's tools_field takes a list or its JSON text).
TOOLS_COLUMN = "tools"


@dataclass(frozen=True)
class ReplayPrompt:
    """A replay prompt ready to sample: its record, the system and user messages a row holds, its tools as JSON text
    (None without), the eval-mode generation prompt's ids, the opening that prompt writes after the messages' training
    render, and the text it writes after the profile's assistant marker (where the call readers start)."""

    record: dict
    messages: list[dict]
    tools: str | None
    ids: list[int]
    opening: str
    prefix: str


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


def _parsed_arguments(messages: Sequence[dict]) -> list[dict]:
    return [
        message
        | {
            "tool_calls": [
                call | {"function": call["function"] | {"arguments": json.loads(call["function"]["arguments"])}}
                for call in message["tool_calls"]
            ]
        }
        if message.get("tool_calls")
        else message
        for message in messages
    ]


def render_row(tokenizer, profile: ModelProfile, row: dict) -> str:
    """A row's text as Halo's SFT renders it under the profile's template: its messages at its reasoning_effort level,
    declaring the tools its tools column holds, each tool call's JSON text arguments kept where the template writes them
    as stored and parsed where it does not (halo.data.chat_render.resolve_template_conversation)."""
    variables = {} if row.get("reasoning_effort") is None else {"reasoning_effort": row["reasoning_effort"]}
    if row.get(TOOLS_COLUMN) is not None:
        variables["tools"] = json.loads(row[TOOLS_COLUMN])

    def render(messages: Sequence[dict]) -> str:
        return tokenizer.apply_chat_template(
            list(messages), chat_template=profile.template_text, tokenize=False, **variables
        )

    calls = [call["function"]["arguments"] for message in row["messages"] for call in message.get("tool_calls") or ()]
    if not calls:
        return render(row["messages"])
    try:
        text = render(row["messages"])
        if all(arguments in text for arguments in calls):
            return text
    except Exception:  # a template's own raise on text arguments, read as Halo's own template probes read it
        pass
    return render(_parsed_arguments(row["messages"]))


def _row(prompt: ReplayPrompt, completion: list[dict], level: str | None) -> dict:
    tools = {} if prompt.tools is None else {TOOLS_COLUMN: prompt.tools}
    return {
        "messages": [*prompt.messages, *completion],
        **tools,
        **({} if level is None else {"reasoning_effort": level}),
    }


def _renderer(tokenizer, profile: ModelProfile, prompt: ReplayPrompt, level: str | None) -> Render:
    """Messages as a row of ``prompt`` (its tools) at ``level`` renders them."""
    return lambda messages: render_row(
        tokenizer, profile, {"messages": messages, TOOLS_COLUMN: prompt.tools, "reasoning_effort": level}
    )


def prepare(tokenizer, profile: ModelProfile, record: dict, level: str | None) -> ReplayPrompt:
    """``record``'s prompt as general_check.render_prompt sends it (the neutral system prompt, the record's tools, the
    profile's eval template variables) and the messages a row holds for it; raises when that prompt does not extend
    the messages' training render at ``level``."""
    messages = [
        {"role": "system", "content": general_check.system_prompt(profile.reasoning_strength)},
        {"role": "user", "content": record["prompt"]},
    ]
    tools = json.dumps(record["tools"], ensure_ascii=False) if record.get("tools") else None
    text = general_check.render_prompt(tokenizer, profile, record)
    training = render_row(tokenizer, profile, {"messages": messages, TOOLS_COLUMN: tools, "reasoning_effort": level})
    prefix = profile.split_turn(text, "")[0]
    return ReplayPrompt(
        record, messages, tools, prompt_token_ids(tokenizer, text), turn_opening(text, training), prefix
    )


def _closed_turn(prompt: ReplayPrompt, sample: Sample, shape: TurnShape) -> tuple[str | None, str | None]:
    """The sampled turn with the template's closer from the stop token on, or None and why it is dropped."""
    if sample.finish_reason != "stop":
        return None, "cut_at_max_tokens"
    tail = shape.tail(sample.stop_token)
    if tail is None:
        return None, "ended_without_turn_end"
    return prompt.opening + sample.text + tail, None


def _call_tail(
    render: Render, prompt: ReplayPrompt, completion: list[dict], sample: Sample
) -> tuple[str | None, str | None]:
    """What the template writes after a call turn's sampled text, from the token the engine stopped on, or None and why
    the turn is dropped. A call closes where the template closes it (Gemma 4's <|tool_response>, gpt-oss's <|call|>),
    not where an answer turn closes, so the render itself gives the tail; it must go on with the stop token."""
    try:
        written = render(prompt.messages + completion)
        head = render(prompt.messages) + prompt.opening + sample.text
    except Exception:  # a template's own raise on a turn it does not render, as Halo's template probes read it
        return None, "renders_differently"
    if not written.startswith(head):
        return None, "renders_differently"
    tail = written[len(head) :]
    if not tail.startswith(sample.stop_token):
        return None, "ended_without_turn_end"
    return tail, None


def _over_length(prompt: ReplayPrompt, sample: Sample, tail: str, tokenizer, max_length: int | None) -> bool:
    """Whether the row runs past ``max_length``: the prompt, the sampled tokens and what ``tail`` adds after the stop
    token."""
    closing = len(tokenizer(tail[len(sample.stop_token) :], add_special_tokens=False)["input_ids"])
    return bool(max_length) and len(prompt.ids) + sample.tokens + closing > max_length


def replay_row(
    prompt: ReplayPrompt,
    sample: Sample,
    shape: TurnShape,
    profile: ModelProfile,
    tokenizer,
    level: str | None,
    max_length: int | None,
) -> tuple[dict | None, str | None]:
    """The SFT row of a sampled reply to a prompt without tools (the prompt's messages, the reply as the training
    template's assistant turn with any reasoning as reasoning_content, and ``level`` as reasoning_effort when there is
    one), or None and why it is dropped: cut at the token budget, ended on a token the template does not close the turn
    with, no turn of the template, no answer, rendering differently from the text sampled, or longer than
    ``max_length``."""
    turn, reason = _closed_turn(prompt, sample, shape)
    if turn is None:
        return None, reason
    completion = shape.completion(turn)
    if completion is None:
        return None, "unparsed"
    if not completion[-1]["content"].strip():
        return None, "empty_answer"
    if not renders_back(_renderer(tokenizer, profile, prompt, level), prompt.messages, completion, turn):
        return None, "renders_differently"
    if _over_length(prompt, sample, shape.tail(sample.stop_token), tokenizer, max_length):
        return None, "over_max_length"
    return _row(prompt, completion, level), None


def tool_row(
    prompt: ReplayPrompt,
    sample: Sample,
    profile: ModelProfile,
    tokenizer,
    level: str | None,
    max_length: int | None,
) -> tuple[dict | None, str | None]:
    """The SFT row of a sampled reply to a tool prompt: the prompt's messages and tools column, and the reply's one call
    (general_check's reader for the profile's reply format) as the assistant's tool_calls, its arguments as JSON text,
    any reasoning as reasoning_content; or None and why it is dropped: cut, not exactly one call, rendering differently
    from the text sampled (text around the call included), ended on a token other than the one the template writes
    after the call, or longer than ``max_length``."""
    if sample.finish_reason != "stop":
        return None, "cut_at_max_tokens"
    calls = general_check.CALL_READERS[profile.reply_format](prompt.prefix + sample.text)
    if len(calls) != 1:
        return None, "not_one_call"
    reasoning = split_reply(prompt.prefix + sample.text, profile.reply_format)[0]
    function = {"name": calls[0].name, "arguments": json.dumps(calls[0].arguments, ensure_ascii=False)}
    completion = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": function}],
            "reasoning_content": reasoning or None,
        }
    ]
    tail, reason = _call_tail(_renderer(tokenizer, profile, prompt, level), prompt, completion, sample)
    if tail is None:
        return None, reason
    if _over_length(prompt, sample, tail, tokenizer, max_length):
        return None, "over_max_length"
    return _row(prompt, completion, level), None


def uniform_rows(rows: Sequence[dict]) -> list[dict]:
    """The rows with one column set and their messages with one key set, role and content first: a column or key that
    some row or message gives a value goes to every one (None where missing), and one that none gives a value goes."""
    columns = {key for row in rows for key, value in row.items() if value is not None}
    keys = {key for row in rows for message in row["messages"] for key, value in message.items() if value is not None}
    ordered = ["role", "content", *sorted(keys - {"role", "content"})]
    return [
        {column: row.get(column) for column in ["messages", *sorted(columns - {"messages"})]}
        | {"messages": [{key: message.get(key) for key in ordered} for message in row["messages"]]}
        for row in rows
    ]


def verify_renders(profile: ModelProfile, tokenizer, before: Sequence[dict], after: Sequence[dict]) -> None:
    """Raises on the first row whose training render (render_row) ``after`` differs from ``before`` (rows in the same
    order)."""
    for index, (old, new) in enumerate(zip(before, after, strict=True)):
        if render_row(tokenizer, profile, old) != render_row(tokenizer, profile, new):
            raise ValueError(f"row {index} renders differently once the rows carry one column and key set")
