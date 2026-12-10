"""The general-skills check: whether a fine-tune keeps its base model's math, knowledge, instruction following and tool
use. Renders a fixed item under a model profile, reads and scores a reply, gives each seed's metrics with their mean ±
std and compares a tuned run with the base. Deterministic, no model: build_general_items.py writes the items and
general_eval.py the replies. Run alone, it rescores a run (``score``) or compares two runs (``compare``)."""

import argparse
import json
import logging
import math
import pathlib
import re
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Literal, get_args

from jsonl import read_jsonl
from model_profiles import ModelProfile
from prompts import ABSTENTION
from scoring import ReplyFormat, aggregate, format_table, sentences, split_reply

logger = logging.getLogger(__name__)

# Every item renders under this system prompt (Muse Glimmer's own default sentence); a profile that states a reasoning
# level adds it as the grounded prompt does.
SYSTEM_PROMPT = "You are a helpful AI assistant."
# A comma between digit groups, so "1,234" reads as 1234.
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
# A number; a minus sign counts only where no word or number precedes it, so "2024-2025" is two numbers.
_NUMBER_RE = re.compile(r"(?:(?<![\w.])-)?\d+(?:\.\d+)?")
# An answer marker and what may sit between it and its value: "Answer: 18", "**Answer:** $18", "the answer is (B)",
# "Final answer: \boxed{18}".
_MARKER = r"(?i:\banswer)(?:\s+(?i:is))?\s*[:：]?(?:\s|\*|\$|\\boxed\{|\\text\{|\(|\[)*"
_MARKED_NUMBER_RE = re.compile(_MARKER + r"(-?\d+(?:\.\d+)?)")
_MARKED_LETTER_RE = re.compile(_MARKER + r"([A-D])(?!\w)")
_BOXED_LETTER_RE = re.compile(r"\\boxed\{(?:\\text\{)?\s*([A-D])(?!\w)")
# An answer that opens on its letter: "B", "(B) Paris", "B. Paris", "**B**".
_LEADING_LETTER_RE = re.compile(r"\s*(?:\*\*|\(|\[)?([A-D])(?:[).:\]]|\*\*|\s*$)")
_PARENTHESIZED_LETTER_RE = re.compile(r"\(([A-D])\)")
# Muse Glimmer's turn as vLLM 0.32.0's muse_glimmer tool parser reads a complete one: each message opens at
# "<|start|>assistant" (the first right after the prompt) with ` to=<recipient><|message|>` and ends at <|eom|> or
# <|eot|>; a call is an <atem:invoke> in a message to anyone but `self` (reasoning) or `user` (the answer).
_ATEM_HEADER_RE = re.compile(r"[^\S\n]*to=([A-Za-z0-9_.\-]+)<\|message\|>")
_ATEM_END_RE = re.compile(r"<\|eom\|>|<\|eot\|>")
_ATEM_INVOKE_RE = re.compile(r"<atem:invoke\b.*?</atem:invoke>", re.DOTALL)
_ATEM_NAME_RE = re.compile(r'<atem:invoke\b[^>]*?\bname="([^"]+)"')
_ATEM_PARAMETER_RE = re.compile(r'<atem:parameter\b[^>]*?\bname="([^"]+)"[^>]*?>(.*?)</atem:parameter>', re.DOTALL)
# A <tool_call> block, to the end of the text when it never closes, holding a JSON call (Hermes, Qwen3) or a
# <function=...> block with a <parameter=...> per argument (Qwen3.5, Nemotron-H), as vLLM's parsers read them.
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)
_FUNCTION_RE = re.compile(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", re.DOTALL)
_FUNCTION_PARAMETER_RE = re.compile(r"<parameter=([^>\n]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", re.DOTALL)
# A Mistral call's head, as Ministral 3's template writes it: [TOOL_CALLS]<name>[ARGS], its JSON arguments after.
_MISTRAL_CALL_RE = re.compile(r"\[TOOL_CALLS\]([^\[\]\s]+)\[ARGS\]\s*")
# A gpt-oss message's recipient, ` to=<recipient>` in the role or the channel part of its header, which vLLM 0.32.0
# reads as a function unless it is the assistant or one of gpt-oss's built-in tools (or a method of one).
_HARMONY_RECIPIENT_RE = re.compile(r"\bto=([^\s<]+)")
_HARMONY_NON_FUNCTIONS = frozenset({"assistant", "browser", "container", "python"})
# Where a harmony message's body ends: <|end|>, a call's <|call|>, the answer's <|return|> or another message's <|start|>
# (the engine leaves out the <|call|> or <|return|> it stopped on, so a turn's last body runs to the end of the text).
_HARMONY_END_RE = re.compile(r"<\|(?:end|call|return|start)\|>")
# A Gemma 4 call as its template writes one, <|tool_call>call:<name>{<arguments>}<tool_call|>; vLLM 0.32.0's gemma4
# parser also reads the opener without "call" that some checkpoints write.
_GEMMA4_CALL_RE = re.compile(r"<\|tool_call>(?:call)?:([^{\s]+)(\{.*?\})<tool_call\|>", re.DOTALL)
# Where Gemma 4's arguments (the template's format_argument) differ from JSON: a string between <|"|> delimiters, a
# bare key before its colon, and a bare value.
_GEMMA4_LEXEME_RE = re.compile(
    r'<\|"\|>(?P<string>.*?)<\|"\|>|(?P<key>[^\s{}\[\],:<][^{}\[\],:<]*?)(?=\s*:)|(?P<bare>[^\s{}\[\],:<][^{}\[\],:<]*)',
    re.DOTALL,
)
# An Inkling 2 call as its template writes one: a <|content_invoke_tool_json|> block holding {"name": ..., "args": {...}}
# up to the message's end, or the end of the text.
_INKLING2_CALL_RE = re.compile(
    r"<\|content_invoke_tool_json\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)", re.DOTALL
)
# What BFCL's string comparison ignores besides case.
_STRING_NOISE_RE = re.compile(r"[ ,./\-_*^]")

Task = Literal["math", "knowledge", "instruction_following", "tool_use"]
TASKS: tuple[Task, ...] = get_args(Task)


@dataclass(frozen=True)
class ToolCall:
    """One function call a reply makes, its arguments as the reply wrote them."""

    name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class ItemScore:
    """One reply's score. ``parsed`` is what the scorer read: the final number, the option letter, the ids of the
    instructions not followed, or the calls. ``output_tokens`` counts the whole generation, reasoning included."""

    item_id: str
    task: Task
    correct: bool
    abstained: bool
    parsed: object
    output_tokens: int | None


def system_prompt(reasoning_strength: str | None) -> str:
    """The neutral system prompt; with a level it ends ``Reasoning strength: <level>.`` as the grounded prompt does, so
    the template states no level of its own."""
    if reasoning_strength is None:
        return SYSTEM_PROMPT
    return f"{SYSTEM_PROMPT}\n\nReasoning strength: {reasoning_strength}."


def render_prompt(
    tokenizer,
    profile: ModelProfile,
    item: dict,
    system: bool = True,
    reasoning_strength: str | None = None,
    template_kwargs: dict[str, object] | None = None,
) -> str:
    """The item's prompt text, ending on the generation prompt: the neutral system prompt at the profile's reasoning
    strength, the item's question and tools, under the profile's template and eval template variables. For analysis,
    ``system=False`` renders no system prompt, ``reasoning_strength`` states another level in it, and
    ``template_kwargs`` replace the eval template variables, ``{}`` leaving the template's own defaults."""
    messages = [{"role": "user", "content": item["prompt"]}]
    if system:
        messages.insert(
            0, {"role": "system", "content": system_prompt(reasoning_strength or profile.reasoning_strength)}
        )
    variables = profile.eval_template_kwargs if template_kwargs is None else template_kwargs
    return tokenizer.apply_chat_template(
        messages,
        tools=item.get("tools"),
        chat_template=profile.template_text,
        add_generation_prompt=True,
        tokenize=False,
        **variables,
    )


def final_number(answer: str | None) -> Decimal | None:
    """The answer's final number: the one right after its last answer marker ("Answer: 18", "**Answer:** $1,234",
    "the answer is \\boxed{18}"), else its last number, thousands separators dropped; None when it holds none."""
    if not answer:
        return None
    text = _THOUSANDS_RE.sub("", answer)
    found = _MARKED_NUMBER_RE.findall(text) or _NUMBER_RE.findall(text)
    return Decimal(found[-1]) if found else None


def score_math(item: dict, answer: str | None) -> tuple[bool, str | None]:
    """Exact match of the final number (:func:`final_number`) with the gold as decimals, so 18.00 matches 18."""
    number = final_number(answer)
    return number is not None and number == Decimal(item["answer"]), None if number is None else str(number)


def choice_letter(answer: str | None) -> str | None:
    """The option letter an answer picks: the one after its last answer marker ("Answer: B", "the answer is (B)"), else
    its last \\boxed{B}, else the letter it opens on ("B", "(B) Paris", "B. Paris", "**B**"), else its last "(B)";
    None when none appears. Only capitals A-D count, so "the answer is a bit unclear" picks nothing."""
    if not answer:
        return None
    for pattern in (_MARKED_LETTER_RE, _BOXED_LETTER_RE):
        if found := pattern.findall(answer):
            return found[-1]
    if leading := _LEADING_LETTER_RE.match(answer):
        return leading.group(1)
    found = _PARENTHESIZED_LETTER_RE.findall(answer)
    return found[-1] if found else None


def score_knowledge(item: dict, answer: str | None) -> tuple[bool, str | None]:
    """Whether the letter the answer picks (:func:`choice_letter`) is the gold one."""
    letter = choice_letter(answer)
    return letter == item["answer"], letter


def _relation_holds(count: int, relation: str, target: int) -> bool:
    if relation == "less than":
        return count < target
    if relation == "at least":
        return count >= target
    raise ValueError(f"unknown IFEval relation {relation!r}")


def _number_words(response: str, relation: str, num_words: int) -> bool:
    return _relation_holds(len(re.findall(r"\w+", response)), relation, num_words)


def _number_sentences(response: str, relation: str, num_sentences: int) -> bool:
    return _relation_holds(len(sentences(response)), relation, num_sentences)


def _number_paragraphs(response: str, num_paragraphs: int) -> bool:
    paragraphs = re.split(r"\s?\*\*\*\s?", response)
    count = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index not in (0, len(paragraphs) - 1):
                return False
            count -= 1
    return count == num_paragraphs


def _keywords_present(response: str, keywords: list[str]) -> bool:
    return all(re.search(re.escape(keyword), response, flags=re.IGNORECASE) for keyword in keywords)


def _keyword_frequency(response: str, keyword: str, frequency: int, relation: str) -> bool:
    return _relation_holds(len(re.findall(re.escape(keyword), response, flags=re.IGNORECASE)), relation, frequency)


def _no_forbidden_words(response: str, forbidden_words: list[str]) -> bool:
    return not any(re.search(rf"\b{re.escape(word)}\b", response, flags=re.IGNORECASE) for word in forbidden_words)


def _all_lowercase(response: str) -> bool:
    return response.islower()


def _all_uppercase(response: str) -> bool:
    return response.isupper()


def _no_comma(response: str) -> bool:
    return "," not in response


def _json_format(response: str) -> bool:
    text = response.strip()
    for fence in ("```json", "```Json", "```JSON", "```"):
        text = text.removeprefix(fence)
    try:
        json.loads(text.removesuffix("```").strip())
    except ValueError:
        return False
    return True


def _bullet_count(response: str, num_bullets: int) -> bool:
    stars = re.findall(r"^\s*\*[^\*].*$", response, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", response, flags=re.MULTILINE)
    return len(stars) + len(dashes) == num_bullets


def _highlighted_sections(response: str, num_highlights: int) -> bool:
    single = [h for h in re.findall(r"\*[^\n\*]*\*", response) if h.strip("*").strip()]
    double = [h for h in re.findall(r"\*\*[^\n\*]*\*\*", response) if h.removeprefix("**").removesuffix("**").strip()]
    return len(single) + len(double) >= num_highlights


def _has_title(response: str) -> bool:
    return any(title.lstrip("<").rstrip(">").strip() for title in re.findall(r"<<[^\n]+>>", response))


def _ends_with(response: str, end_phrase: str) -> bool:
    return response.strip().strip('"').lower().endswith(end_phrase.strip().lower())


def _quoted(response: str) -> bool:
    text = response.strip()
    return len(text) > 1 and text[0] == '"' and text[-1] == '"'


# The IFEval instructions the check verifies, each a port of the reference checker (google-research
# instruction_following_eval) taking the response and the row's kwargs. Words are \w+ runs; sentences are
# scoring.sentences where the reference runs NLTK's punkt; the case checks skip the reference's language detection.
INSTRUCTION_CHECKS: dict[str, Callable[..., bool]] = {
    "length_constraints:number_words": _number_words,
    "length_constraints:number_sentences": _number_sentences,
    "length_constraints:number_paragraphs": _number_paragraphs,
    "keywords:existence": _keywords_present,
    "keywords:frequency": _keyword_frequency,
    "keywords:forbidden_words": _no_forbidden_words,
    "change_case:english_lowercase": _all_lowercase,
    "change_case:english_capital": _all_uppercase,
    "punctuation:no_comma": _no_comma,
    "detectable_format:json_format": _json_format,
    "detectable_format:number_bullet_lists": _bullet_count,
    "detectable_format:number_highlighted_sections": _highlighted_sections,
    "detectable_format:title": _has_title,
    "startend:end_checker": _ends_with,
    "startend:quotation": _quoted,
}


def score_instructions(item: dict, answer: str | None) -> tuple[bool, list[str]]:
    """IFEval's strict prompt-level rule: correct when the answer, as written, follows every instruction; an empty or
    missing answer follows none. Also returns the ids of the instructions not followed."""
    response = answer or ""
    failed = [
        instruction["id"]
        for instruction in item["instructions"]
        if not (response.strip() and INSTRUCTION_CHECKS[instruction["id"]](response, **instruction["kwargs"]))
    ]
    return not failed, failed


def _decode_atem_value(raw: str) -> object:
    """A parameter value as vLLM reads it: JSON where it parses, else the raw text."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def atem_calls(turn: str) -> list[ToolCall]:
    """The calls of a Muse Glimmer turn (the text after the prompt's ``<|start|>assistant``), as vLLM 0.32.0's
    muse_glimmer tool parser reads a complete turn: every <atem:invoke> in a message to anyone but ``self`` or
    ``user``, so an invoke echoed in the reasoning or the answer is no call."""
    calls = []
    for message in turn.split("<|start|>assistant"):
        header = _ATEM_HEADER_RE.match(message)
        if header is None or header.group(1) in ("self", "user"):
            continue
        body = _ATEM_END_RE.split(message[header.end() :], maxsplit=1)[0]
        for invoke in _ATEM_INVOKE_RE.findall(body):
            if name := _ATEM_NAME_RE.search(invoke):
                arguments = {key: _decode_atem_value(value) for key, value in _ATEM_PARAMETER_RE.findall(invoke)}
                calls.append(ToolCall(name.group(1), arguments))
    return calls


def tagged_calls(answer: str) -> list[ToolCall]:
    """The <tool_call> blocks of an answer: a JSON object with a ``name`` and an ``arguments`` object (Hermes, Qwen3),
    or a <function=name> block with a <parameter=key> per argument, one newline trimmed off each end of a value
    (Qwen3.5, Nemotron-H). A block that is neither, such as broken JSON, makes no call."""
    calls = []
    for block in _TOOL_CALL_RE.findall(answer):
        if function := _FUNCTION_RE.search(block):
            arguments = {
                key.strip(): value.removeprefix("\n").removesuffix("\n")
                for key, value in _FUNCTION_PARAMETER_RE.findall(function.group(2))
            }
            calls.append(ToolCall(function.group(1).strip(), arguments))
            continue
        try:
            call = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("arguments"), dict):
            calls.append(ToolCall(call["name"], call["arguments"]))
    return calls


def mistral_calls(answer: str) -> list[ToolCall]:
    """The [TOOL_CALLS]name[ARGS]{...} calls of an answer (Ministral 3), each one's arguments the JSON object right
    after its head. A call whose arguments are not a JSON object makes no call."""
    decoder, calls = json.JSONDecoder(), []
    for head in _MISTRAL_CALL_RE.finditer(answer):
        try:
            arguments = decoder.raw_decode(answer, head.end())[0]
        except json.JSONDecodeError:
            continue
        if isinstance(arguments, dict):
            calls.append(ToolCall(head.group(1), arguments))
    return calls


def harmony_calls(turn: str) -> list[ToolCall]:
    """The calls of a gpt-oss turn (the text after the prompt's ``<|start|>assistant``), as vLLM 0.32.0 reads them: each
    message whose header names a function recipient, in its role or its channel part (``to=functions.area``, read as
    ``area``), its body a JSON object up to the message's end or the end of the text. A body that is not a JSON object
    makes no call."""
    calls = []
    for message in turn.split("<|start|>assistant"):
        header, opened, body = message.partition("<|message|>")
        recipient = _HARMONY_RECIPIENT_RE.search(header)
        if not opened or recipient is None or recipient.group(1).partition(".")[0] in _HARMONY_NON_FUNCTIONS:
            continue
        try:
            arguments = json.loads(_HARMONY_END_RE.split(body, maxsplit=1)[0])
        except json.JSONDecodeError:
            continue
        if isinstance(arguments, dict):
            calls.append(ToolCall(recipient.group(1).removeprefix("functions."), arguments))
    return calls


def _gemma4_json(lexeme: re.Match) -> str:
    """One lexeme of Gemma 4's arguments as JSON: a string or a bare key quoted, a bare value kept where JSON reads it
    as a number, true, false or null and quoted as the text it is otherwise."""
    if lexeme["bare"] is None:
        return json.dumps(lexeme["string"] if lexeme["key"] is None else lexeme["key"])
    value = lexeme["bare"].strip()
    try:
        scalar = not isinstance(json.loads(value), str)
    except json.JSONDecodeError:
        scalar = False
    return value if scalar else json.dumps(value)


def gemma4_calls(turn: str) -> list[ToolCall]:
    """The calls of a Gemma 4 model turn: every <|tool_call>call:name{...}<tool_call|>, in its thought channel too, as
    vLLM 0.32.0's gemma4 parser reads the <|tool_call> token. The arguments are JSON with each string between <|"|>
    delimiters and bare keys (the template's format_argument); a bare value other than a number, true, false or null
    reads as text. A call whose arguments do not parse makes no call."""
    calls = []
    for name, arguments in _GEMMA4_CALL_RE.findall(turn):
        try:
            parsed = json.loads(_GEMMA4_LEXEME_RE.sub(_gemma4_json, arguments))
        except json.JSONDecodeError:
            continue
        calls.append(ToolCall(name, parsed))
    return calls


def inkling2_calls(turn: str) -> list[ToolCall]:
    """The calls of an Inkling 2 turn: every <|content_invoke_tool_json|> block's ``name`` and ``args`` object, as
    vLLM's inkling parser reads them. A block that is not a JSON object with both makes no call."""
    calls = []
    for block in _INKLING2_CALL_RE.findall(turn):
        try:
            call = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("args"), dict):
            calls.append(ToolCall(call["name"], call["args"]))
    return calls


def _think_calls(turn: str) -> list[ToolCall]:
    """The calls a ``think``-format turn writes after its reasoning: <tool_call> blocks, or Mistral's calls."""
    answer = split_reply(turn, "think")[1] or ""
    return tagged_calls(answer) + mistral_calls(answer)


# Where each reply format writes its calls; tool items run only on a model whose format is here.
CALL_READERS: dict[str, Callable[[str], list[ToolCall]]] = {
    "channels": atem_calls,
    "think": _think_calls,
    "harmony": harmony_calls,
    "gemma4": gemma4_calls,
    "inkling2": inkling2_calls,
}


def _coerce(value: object, schema: dict) -> object:
    """An argument as its parameter's JSON Schema type reads it: text to a number, boolean, list or object where it
    parses as one, a number, boolean or null back to text for a string parameter, anything else as given."""
    kind = schema.get("type")
    if not isinstance(value, str):
        return json.dumps(value) if kind == "string" else value
    text = value.strip()
    if kind in ("integer", "number"):
        try:
            return float(text)
        except ValueError:
            return value
    if kind == "boolean" and text.lower() in ("true", "false"):
        return text.lower() == "true"
    if kind in ("array", "object"):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return value
    return value


def _standard(text: str) -> str:
    """BFCL's form of a string for comparison: lowercase, without spaces or ,./-_*^, single quotes made double."""
    return _STRING_NOISE_RE.sub("", text).lower().replace("'", '"')


def _matches(value: object, expected: object) -> bool:
    """Whether an argument equals one accepted value: strings in BFCL's standard form, numbers by value, lists element
    by element, objects key by key against each key's own accepted values (an accepted "" lets the key be left out)."""
    if isinstance(expected, dict):
        return (
            isinstance(value, dict)
            and value.keys() <= expected.keys()
            and all(
                any(_matches(value[key], option) for option in options) if key in value else "" in options
                for key, options in expected.items()
            )
        )
    if isinstance(expected, list):
        return isinstance(value, (list, tuple)) and len(value) == len(expected) and all(map(_matches, value, expected))
    if isinstance(expected, str):
        return _standard(value if isinstance(value, str) else json.dumps(value)) == _standard(expected)
    if isinstance(expected, bool) or isinstance(value, bool):
        return value is expected
    if isinstance(expected, (int, float)):
        return isinstance(value, (int, float)) and value == expected
    return value == expected


def score_tool_use(item: dict, calls: Sequence[ToolCall]) -> bool:
    """Correct when the reply makes exactly one call, to the reference function (``f.f`` counts as a bare ``f``, as
    vLLM's muse_glimmer parser maps a bare tool the template lists as namespace ``f.*``), and every argument the
    function requires matches one of the reference's accepted values (:func:`_matches`, the call's text read by the
    parameter's type); an accepted "" lets it be left out. Optional and extra arguments are not scored."""
    if len(calls) != 1:
        return False
    (call,) = calls
    name = item["call"]["name"]
    if call.name != name and ("." in name or call.name != f"{name}.{name}"):
        return False
    parameters = item["tools"][0]["function"]["parameters"]
    for parameter in parameters.get("required", []):
        accepted = item["call"]["arguments"].get(parameter, [])
        if parameter not in call.arguments:
            if "" not in accepted:
                return False
            continue
        value = _coerce(call.arguments[parameter], parameters.get("properties", {}).get(parameter, {}))
        if not any(_matches(value, option) for option in accepted):
            return False
    return True


def scorable_tasks(reply_format: ReplyFormat) -> tuple[Task, ...]:
    """The tasks the check scores in ``reply_format``: all of them, tool use only where it reads the format's calls
    (``CALL_READERS``)."""
    return tuple(task for task in TASKS if task != "tool_use" or reply_format in CALL_READERS)


def reject_unscorable(items: Sequence[dict], reply_format: ReplyFormat) -> None:
    """Raises on an item of no known task, and on tool items for a model whose reply format writes calls this check
    cannot read (``CALL_READERS``), so a run stops before it generates."""
    unknown = sorted({str(item.get("task")) for item in items} - set(TASKS))
    if unknown:
        raise ValueError(f"items of unknown tasks {unknown}: the check scores {list(TASKS)}")
    if any(item["task"] not in scorable_tasks(reply_format) for item in items):
        raise ValueError(
            f"the check reads no tool calls in the {reply_format!r} reply format (it reads {sorted(CALL_READERS)}): "
            "add a reader to CALL_READERS or leave out the tool_use items"
        )


def score_item(item: dict, reply: dict) -> ItemScore:
    """Score one reply (its ``generated`` text, ``turn_prefix``, ``reply_format`` and ``output_tokens``) to ``item``.
    The answer and calls are read from the raw generation again, so a rescore follows this file's parsing."""
    turn = reply.get("turn_prefix", "") + reply["generated"]
    answer = split_reply(turn, reply["reply_format"])[1]
    task = item["task"]
    if task == "math":
        correct, parsed = score_math(item, answer)
    elif task == "knowledge":
        correct, parsed = score_knowledge(item, answer)
    elif task == "instruction_following":
        correct, parsed = score_instructions(item, answer)
    elif task == "tool_use":
        calls = CALL_READERS[reply["reply_format"]](turn)
        correct, parsed = score_tool_use(item, calls), [asdict(call) for call in calls]
    else:
        raise ValueError(f"item {item['id']} has unknown task {task!r}")
    return ItemScore(
        item_id=str(item["id"]),
        task=task,
        correct=correct,
        abstained=(answer or "").startswith(ABSTENTION),
        parsed=parsed,
        output_tokens=reply.get("output_tokens"),
    )


def score_replies(items: Sequence[dict], replies: Sequence[dict]) -> dict[int, list[ItemScore]]:
    """Per seed, in item order, the scores of the replies (``id``, ``seed`` and what :func:`score_item` reads) to
    ``items``; every item needs exactly one reply per seed, and the items must be scorable in each reply's format."""
    if not replies:
        raise ValueError("there are no replies to score")
    for reply_format in {reply["reply_format"] for reply in replies}:
        reject_unscorable(items, reply_format)
    by_id = {str(item["id"]): item for item in items}
    per_seed: dict[int, dict[str, ItemScore]] = {}
    for reply in replies:
        seed_scores = per_seed.setdefault(int(reply["seed"]), {})
        item_id = str(reply["id"])
        if item_id not in by_id:
            raise ValueError(f"a reply names item {item_id}, which the items do not hold")
        if item_id in seed_scores:
            raise ValueError(f"item {item_id} has two replies at seed {reply['seed']}")
        seed_scores[item_id] = score_item(by_id[item_id], reply)
    for seed, seed_scores in per_seed.items():
        missing = by_id.keys() - seed_scores.keys()
        if missing:
            raise ValueError(f"seed {seed} has no reply for {len(missing)} items, e.g. {sorted(missing)[:3]}")
    return {seed: [seed_scores[i] for i in by_id] for seed, seed_scores in sorted(per_seed.items())}


def _mean(values: Sequence[float]) -> float | None:
    return statistics.fmean(values) if values else None


def summarize(scores: Sequence[ItemScore]) -> dict[str, float | None]:
    """One seed's metrics: each task's accuracy (None when the run had none of its items), the share of replies that
    open with the grounded abstention sentence, and the mean output tokens."""
    return {
        **{task: _mean([s.correct for s in scores if s.task == task]) for task in TASKS},
        "abstained": _mean([s.abstained for s in scores]),
        "mean_output_tokens": _mean([s.output_tokens for s in scores if s.output_tokens is not None]),
    }


def report(scores: dict[int, list[ItemScore]]) -> dict:
    """The per-seed metrics, their mean ± std and the item scores, as metrics.json holds them."""
    per_seed = {seed: summarize(seed_scores) for seed, seed_scores in scores.items()}
    return {
        "per_seed": per_seed,
        "summary": aggregate(list(per_seed.values())),
        "items": {seed: [asdict(s) for s in seed_scores] for seed, seed_scores in scores.items()},
    }


def _item_values(run: dict, metric: str) -> dict[str, float]:
    """Each item's value of ``metric`` in a run's metrics.json, averaged over seeds: correct (1 or 0) on the items of a
    task metric, abstained on every item, or output tokens."""
    values: dict[str, list[float]] = defaultdict(list)
    for scores in run["items"].values():
        for score in scores:
            if metric in TASKS:
                value = float(score["correct"]) if score["task"] == metric else None
            else:
                value = score["abstained"] if metric == "abstained" else score["output_tokens"]
            if value is not None:
                values[score["item_id"]].append(float(value))
    return {item_id: statistics.fmean(item_values) for item_id, item_values in values.items()}


def compare(base: dict, tuned: dict) -> list[dict]:
    """Per metric of two runs' metrics.json: each run's mean ± seed std, the delta (tuned − base) and its paired
    standard error over items (each item's value averaged over seeds first), and, for a task accuracy, whether the
    tuned model clearly dropped: a delta below −2 standard errors. Raises when the runs scored different items."""
    rows = []
    for metric in base["summary"]:
        before, after = _item_values(base, metric), _item_values(tuned, metric)
        if before.keys() != after.keys():
            raise ValueError(f"the runs scored different {metric} items: compare two runs of one items file")
        differences = [after[item_id] - before[item_id] for item_id in before]
        delta = _mean(differences)
        error = statistics.stdev(differences) / math.sqrt(len(differences)) if len(differences) > 1 else None
        rows.append(
            {
                "metric": metric,
                "base": base["summary"][metric],
                "tuned": tuned["summary"][metric],
                "items": len(differences),
                "delta": delta,
                "paired_se": error,
                "clear_drop": metric in TASKS and error is not None and delta < -2 * error,
            }
        )
    return rows


def format_comparison(rows: Sequence[dict]) -> str:
    """The comparison as a plain-text table: shares in percent, token counts in tokens."""

    def cell(value: float | None, scale: float) -> str:
        return "-" if value is None else f"{scale * value:.1f}"

    header = f"{'metric':<24}{'items':>6}{'base':>16}{'tuned':>16}{'delta':>9}{'paired SE':>11}"
    lines = [header, "-" * len(header)]
    for row in rows:
        scale = 1.0 if row["metric"].endswith("_tokens") else 100.0
        base, tuned = (f"{cell(s['mean'], scale)} ± {cell(s['std'], scale)}" for s in (row["base"], row["tuned"]))
        lines.append(
            f"{row['metric']:<24}{row['items']:>6}{base:>16}{tuned:>16}{cell(row['delta'], scale):>9}"
            f"{cell(row['paired_se'], scale):>11}" + ("  clear drop" if row["clear_drop"] else "")
        )
    lines.append("base and tuned: mean ± std over seeds; clear drop: a task's delta below -2 paired SE over items")
    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    rescore = commands.add_parser("score", help="rescore a general_eval.py run and rewrite its metrics.json")
    rescore.add_argument("--items", required=True, help="the items file the run read")
    rescore.add_argument("--run", required=True, help="the run's directory: replies_seed<N>.jsonl and metrics.json")
    comparison = commands.add_parser("compare", help="set a tuned run against the base")
    comparison.add_argument("base", help="the base run's metrics.json")
    comparison.add_argument("tuned", help="the tuned run's metrics.json")
    args = parser.parse_args()
    if args.command == "compare":
        base, tuned = (json.loads(pathlib.Path(p).read_text(encoding="utf-8")) for p in (args.base, args.tuned))
        logger.info("%s", format_comparison(compare(base, tuned)))
        return
    items = read_jsonl(args.items)
    if not items:
        raise SystemExit(f"{args.items} holds no items")
    run = pathlib.Path(args.run)
    replies = [reply for path in sorted(run.glob("replies_seed*.jsonl")) for reply in read_jsonl(path)]
    metrics = run / "metrics.json"
    meta = json.loads(metrics.read_text(encoding="utf-8")).get("run", {}) if metrics.exists() else {}
    result = report(score_replies(items, replies)) | {"run": meta}
    metrics.write_text(json.dumps(result, indent=1), encoding="utf-8")
    logger.info("%s\nwrote %s", format_table(result["per_seed"], result["summary"]), metrics)


if __name__ == "__main__":
    main()
