"""The general-skills check on fixture rows and hand-made replies, with no model, GPU, network or vLLM; the tests that
tokenize with a release tokenizer or render a release's own chat template skip when it is neither cached nor
downloadable: python -m pytest competition/grounded/test_general_check.py"""

import json
import pathlib
import random
import sys
from collections import Counter

import general_check
import pytest
from build_general_items import (
    INSTRUCTION_ITEMS,
    KNOWLEDGE_ITEMS,
    MATH_ITEMS,
    TOOL_ITEMS,
    build_items,
    draw,
    instruction_items,
    knowledge_items,
    math_items,
    stratified_counts,
    tool_items,
)
from general_check import (
    INSTRUCTION_CHECKS,
    SYSTEM_PROMPT,
    TASKS,
    ItemScore,
    ToolCall,
    atem_calls,
    choice_letter,
    compare,
    final_number,
    format_comparison,
    gemma4_calls,
    harmony_calls,
    inkling2_calls,
    mistral_calls,
    reject_unscorable,
    render_prompt,
    report,
    scorable_tasks,
    score_instructions,
    score_math,
    score_replies,
    score_tool_use,
    system_prompt,
    tagged_calls,
)
from huggingface_hub import hf_hub_download
from jinja2.exceptions import TemplateError
from jsonl import read_jsonl, write_jsonl
from model_profiles import GEMMA4_26B_A4B, GLIMMER, GPT_OSS_20B, INKLING2_MINI, QWEN3_5_4B, prompt_token_ids
from prompts import ABSTENTION
from prompts import system_prompt as grounded_system_prompt
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

MMLU_SUBJECTS = {"algebra": 509, "biology": 303, "chemistry": 145, "drama": 37, "ethics": 6}


def _tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")


def _sources() -> tuple[list[dict], ...]:
    gsm8k = [{"question": f"Problem {i}?", "answer": f"Work.\n#### {i * 1000:,}"} for i in range(200)]
    mmlu = [
        {"question": f"{subject} question {i}", "subject": subject, "choices": ["w", "x", "y", "z"], "answer": i % 4}
        for subject, size in MMLU_SUBJECTS.items()
        for i in range(size)
    ]
    ifeval = [
        {"key": 1000 + i, "prompt": f"Write {i}.", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]}
        for i in range(150)
    ] + [
        {
            "key": 2000 + i,
            "prompt": f"Écris {i}.",
            "instruction_id_list": ["punctuation:no_comma", "language:response_language"],
            "kwargs": [{}, {"language": "fr"}],
        }
        for i in range(30)
    ]
    parameters = {"type": "dict", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    questions = [
        {
            "id": f"simple_{i}",
            "question": [[{"role": "user", "content": f"Compute {i}."}]],
            "function": [{"name": f"f{i}", "description": "d", "parameters": parameters}],
        }
        for i in range(80)
    ]
    answers = [{"id": f"simple_{i}", "ground_truth": [{f"f{i}": {"x": [i]}}]} for i in range(80)]
    return gsm8k, mmlu, ifeval, questions, answers


def _math_item() -> dict:
    return {"id": "gsm8k-0001", "task": "math", "prompt": "What is 9 + 9?", "answer": "18"}


def _knowledge_item() -> dict:
    return {"id": "mmlu-00001", "task": "knowledge", "prompt": "Pick one.\n\nA) w\nB) x\nC) y\nD) z", "answer": "B"}


def _instruction_item() -> dict:
    instructions = [
        {"id": "punctuation:no_comma", "kwargs": {}},
        {"id": "length_constraints:number_words", "kwargs": {"relation": "at least", "num_words": 3}},
    ]
    return {"id": "ifeval-1000", "task": "instruction_following", "prompt": "Write.", "instructions": instructions}


def _tool_item(name: str = "area") -> dict:
    properties = {
        "base": {"type": "integer"},
        "height": {"type": "number"},
        "unit": {"type": "string"},
        "city": {"type": "string"},
        "stops": {"type": "array", "items": {"type": "string"}},
        "metric": {"type": "boolean"},
        "conditions": {"type": "object", "properties": {"school": {"type": "string"}}},
    }
    required = ["base", "height", "city", "stops", "metric", "conditions"]
    parameters = {"type": "object", "properties": properties, "required": required}
    arguments = {
        "base": [10],
        "height": [5.0],
        "unit": ["units", ""],
        "city": ["San Francisco", "SF"],
        "stops": [["Monterey", "Santa Barbara"], ["Santa Barbara", "Monterey"]],
        "metric": [True, ""],
        "conditions": [{"school": ["Bluebird High School", "Bluebird HS"], "department": ["Science", ""]}],
    }
    function = {"name": name, "description": "Area of a lot.", "parameters": parameters}
    return {
        "id": "bfcl-simple_0",
        "task": "tool_use",
        "prompt": "Find the area of the lot.",
        "tools": [{"type": "function", "function": function}],
        "call": {"name": name, "arguments": arguments},
    }


def _glimmer(answer: str) -> str:
    """A Muse Glimmer generation: a reasoning message, then ``answer`` to the user."""
    return f" to=self<|message|>Think.<|eom|><|start|>assistant to=user<|message|>{answer}<|eot|>"


def _atem(name: str, **arguments: str) -> str:
    """A Muse Glimmer generation: a reasoning message, then one ATEM call."""
    parameters = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in arguments.items())
    call = f'<atem:function_calls>\n<atem:invoke name="{name}">\n{parameters}</atem:invoke>\n</atem:function_calls>'
    return f" to=self<|message|>Call it.<|eom|><|start|>assistant to={name}<|message|>{call}<|eot|>"


def _reply(item: dict, seed: int, generated: str, output_tokens: int = 100) -> dict:
    return {
        "id": item["id"],
        "seed": seed,
        "generated": generated,
        "turn_prefix": "",
        "reply_format": "channels",
        "output_tokens": output_tokens,
    }


def test_the_items_file_is_the_same_bytes_on_every_build(tmp_path):
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    write_jsonl(first, build_items(*_sources()))
    write_jsonl(second, build_items(*_sources()))
    assert first.read_bytes() == second.read_bytes()
    items = read_jsonl(first)
    assert Counter(item["task"] for item in items) == {
        "math": MATH_ITEMS,
        "knowledge": KNOWLEDGE_ITEMS,
        "instruction_following": INSTRUCTION_ITEMS,
        "tool_use": TOOL_ITEMS,
    }
    assert len({item["id"] for item in items}) == len(items)
    # The tasks interleave, so a --limit prefix holds each of them.
    assert [item["task"] for item in items[:8]] == [*TASKS, *TASKS]
    assert [item["id"] for item in build_items(*_sources(), seed=1)] != [item["id"] for item in items]


def test_a_draw_follows_the_seed_and_ids_not_the_row_order():
    items = [{"id": f"row-{i}"} for i in range(50)]
    shuffled = random.Random(1).sample(items, len(items))
    assert {item["id"] for item in draw(items, 10, 0)} == {item["id"] for item in draw(shuffled, 10, 0)}
    assert draw(items, 10, 0) != draw(items, 10, 1)
    with pytest.raises(ValueError, match="cannot draw 51"):
        draw(items, 51, 0)


def test_mmlu_is_drawn_per_subject_in_proportion():
    assert stratified_counts(MMLU_SUBJECTS, 200) == {
        "algebra": 102,
        "biology": 61,
        "chemistry": 29,
        "drama": 7,
        "ethics": 1,
    }
    # A stratum lifted to its one item takes no remainder, however large its fraction.
    assert stratified_counts({"a": 46, "b": 45, "c": 9}, 10) == {"a": 5, "b": 4, "c": 1}
    knowledge = [item for item in build_items(*_sources()) if item["task"] == "knowledge"]
    assert Counter(item["subject"] for item in knowledge) == stratified_counts(MMLU_SUBJECTS, 200)


def test_built_items_carry_their_question_and_gold():
    (math,) = math_items([{"question": "How many?", "answer": "Work.\n#### 12,000"}])
    assert math["answer"] == "12000" and math["prompt"].endswith(
        '"Answer: N", where N is the final number alone.\n\nHow many?'
    )
    row = {"question": "Which?", "subject": "s", "choices": ["w", "x", "y", "z"], "answer": 2}
    (knowledge,) = knowledge_items([row])
    assert knowledge["answer"] == "C" and knowledge["prompt"].endswith("\n\nWhich?\n\nA) w\nB) x\nC) y\nD) z")


def test_ifeval_keeps_only_prompts_whose_every_instruction_the_check_verifies():
    _, _, ifeval, _, _ = _sources()
    items = instruction_items(ifeval)
    assert len(items) == 150 and all(item["id"].startswith("ifeval-1") for item in items)
    wrong = {"key": 9, "prompt": "p", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{"num_words": 3}]}
    with pytest.raises(TypeError):
        instruction_items([wrong])


def test_bfcl_items_use_json_schema_types_and_the_offered_function_name():
    question = {
        "id": "simple_363",
        "question": [[{"role": "user", "content": "Find a sushi place."}]],
        "function": [
            {
                "name": "restaurant_search.find_closest",
                "description": "d",
                "parameters": {
                    "type": "dict",
                    "properties": {
                        "location": {"type": "dict", "properties": {"lat": {"type": "float"}}},
                        "pair": {"type": "tuple", "items": {"type": "float"}},
                        "data": {"type": "any"},
                    },
                    "required": ["location"],
                },
            }
        ],
    }
    answer = {"id": "simple_363", "ground_truth": [{"find_closest": {"location": [{"lat": [1.5]}]}}]}
    (item,) = tool_items([question], [answer])
    parameters = item["tools"][0]["function"]["parameters"]
    assert parameters["type"] == "object"
    assert parameters["properties"]["location"] == {"type": "object", "properties": {"lat": {"type": "number"}}}
    assert parameters["properties"]["pair"] == {"type": "array", "items": {"type": "number"}}
    assert parameters["properties"]["data"] == {"type": "string"}
    # BFCL scores the function the item offers, whatever name its answer key spells.
    assert item["call"] == {"name": "restaurant_search.find_closest", "arguments": {"location": [{"lat": [1.5]}]}}


@pytest.mark.parametrize(
    ("answer", "number"),
    [
        ("Answer: 1,234", "1234"),
        ("**Answer:** $1,234.50", "1234.50"),
        ("The total is 5 + 13 = 18.\n\nAnswer: 18", "18"),
        # The marked number wins over a later one.
        ("The answer is 18. Step 2 was the hard part.", "18"),
        ("So it is \\boxed{18}", "18"),
        ("Final answer: \\boxed{-3}", "-3"),
        # No marker: the last number; a hyphen between numbers is no minus sign.
        ("From 2024-2025 it rose 7", "7"),
        ("no number", None),
        (None, None),
    ],
)
def test_final_number(answer, number):
    found = final_number(answer)
    assert (None if found is None else str(found)) == number


def test_math_matches_the_final_number_as_a_decimal():
    assert score_math(_math_item(), "Answer: 18.00") == (True, "18.00")
    assert score_math(_math_item() | {"answer": "1234"}, "It costs $1,234.") == (True, "1234")
    assert score_math(_math_item(), "Answer: 81") == (False, "81")
    assert score_math(_math_item(), None) == (False, None)


@pytest.mark.parametrize(
    ("answer", "letter"),
    [
        ("The answer is (B)", "B"),
        ("Answer: C", "C"),
        ("**Answer:** B) 42", "B"),
        ("Final answer: $\\boxed{\\text{C}}$", "C"),
        ("I think A is wrong; the answer is D.", "D"),
        ("\\boxed{A}", "A"),
        ("B", "B"),
        ("(A) Paris", "A"),
        ("C. Mitochondria", "C"),
        ("**D**", "D"),
        ("The correct option is (C).", "C"),
        # Lowercase and words that start with a capital pick nothing.
        ("The answer is a bit unclear", None),
        ("Answer: Bob", None),
        ("A cat sat on the mat.", None),
        (None, None),
    ],
)
def test_choice_letter(answer, letter):
    assert choice_letter(answer) == letter


@pytest.mark.parametrize(
    ("instruction", "kwargs", "response", "followed"),
    [
        ("length_constraints:number_words", {"relation": "at least", "num_words": 5}, "one two three four five", True),
        ("length_constraints:number_words", {"relation": "at least", "num_words": 5}, "one two", False),
        ("length_constraints:number_words", {"relation": "less than", "num_words": 3}, "one two", True),
        ("length_constraints:number_sentences", {"relation": "less than", "num_sentences": 3}, "One. Two.", True),
        (
            "length_constraints:number_sentences",
            {"relation": "less than", "num_sentences": 3},
            "Go. Run? Stop!",
            False,
        ),
        # An abbreviation ends no sentence.
        (
            "length_constraints:number_sentences",
            {"relation": "at least", "num_sentences": 3},
            "Dr. Li ran. Ok.",
            False,
        ),
        ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "First.\n***\nSecond.", True),
        ("length_constraints:number_paragraphs", {"num_paragraphs": 2}, "***\nFirst.\n***\nSecond.", True),
        ("length_constraints:number_paragraphs", {"num_paragraphs": 3}, "First.\n***\n\n***\nThird.", False),
        ("keywords:existence", {"keywords": ["Paris", "rain"]}, "paris has RAIN", True),
        ("keywords:existence", {"keywords": ["Paris", "rain"]}, "Paris", False),
        ("keywords:frequency", {"keyword": "data", "frequency": 2, "relation": "at least"}, "Data and data.", True),
        ("keywords:frequency", {"keyword": "data", "frequency": 2, "relation": "less than"}, "Data and data.", False),
        ("keywords:forbidden_words", {"forbidden_words": ["bad"]}, "A badge.", True),
        ("keywords:forbidden_words", {"forbidden_words": ["bad"]}, "A BAD day.", False),
        ("change_case:english_lowercase", {}, "all lower, 42.", True),
        ("change_case:english_lowercase", {}, "Not lower.", False),
        ("change_case:english_capital", {}, "ALL UPPER, 42.", True),
        ("change_case:english_capital", {}, "NOT all.", False),
        ("punctuation:no_comma", {}, "a b", True),
        ("punctuation:no_comma", {}, "a, b", False),
        ("detectable_format:json_format", {}, '```json\n{"a": [1, 2]}\n```', True),
        ("detectable_format:json_format", {}, '{"a": 1}', True),
        ("detectable_format:json_format", {}, "{'a': 1}", False),
        ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "Intro\n* one\n- two", True),
        ("detectable_format:number_bullet_lists", {"num_bullets": 2}, "- one\n- two\n- three", False),
        ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*one* and **two**", True),
        ("detectable_format:number_highlighted_sections", {"num_highlights": 2}, "*one* and ** **", False),
        ("detectable_format:title", {}, "<<My Title>>\nText.", True),
        ("detectable_format:title", {}, "<< >>\nText.", False),
        ("startend:end_checker", {"end_phrase": "Any other questions?"}, 'Done. Any other questions?"', True),
        ("startend:end_checker", {"end_phrase": "Any other questions?"}, "Any other questions? Bye.", False),
        ("startend:quotation", {}, ' "Wrapped." ', True),
        ("startend:quotation", {}, 'Not "wrapped"', False),
    ],
)
def test_instruction_checks(instruction, kwargs, response, followed):
    assert INSTRUCTION_CHECKS[instruction](response, **kwargs) is followed


def test_instruction_following_is_strict_and_prompt_level():
    item = _instruction_item()
    assert score_instructions(item, "three plain words") == (True, [])
    assert score_instructions(item, "two, words") == (
        False,
        ["punctuation:no_comma", "length_constraints:number_words"],
    )
    # No answer follows no instruction, even one that an empty text would pass.
    assert score_instructions(item, None) == (False, ["punctuation:no_comma", "length_constraints:number_words"])


def test_atem_calls_are_read_from_tool_messages_only():
    echo = '<atem:invoke name="area"><atem:parameter name="base">1</atem:parameter></atem:invoke>'
    turn = (
        f" to=self<|message|>I could write {echo} here.<|eom|>"
        + _atem("area", base="10", city="San Francisco").partition("<|eom|>")[2]
    )
    assert atem_calls(turn) == [ToolCall("area", {"base": 10, "city": "San Francisco"})]
    # An invoke written to the user, or with no channel header, is no call.
    assert atem_calls(f" to=user<|message|>{echo}<|eot|>") == []
    assert atem_calls(echo) == []
    # Values read as JSON where they parse, as vLLM reads them.
    (call,) = atem_calls(_atem("area", stops='["Monterey", "Santa Barbara"]', metric="true", city="SF"))
    assert call.arguments == {"stops": ["Monterey", "Santa Barbara"], "metric": True, "city": "SF"}


def test_tagged_calls_read_json_and_function_blocks():
    hermes = '<tool_call>\n{"name": "area", "arguments": {"base": 10, "city": "SF"}}\n</tool_call>'
    assert tagged_calls(f"Sure.\n{hermes}") == [ToolCall("area", {"base": 10, "city": "SF"})]
    qwen = "<tool_call>\n<function=area>\n<parameter=base>\n10\n</parameter>\n<parameter=city>\nSan\nFrancisco\n</parameter>"
    assert tagged_calls(qwen) == [ToolCall("area", {"base": "10", "city": "San\nFrancisco"})]
    assert tagged_calls('<tool_call>{"name": "area", "arguments": {"base": 10</tool_call>') == []
    assert tagged_calls('<tool_call>{"name": "area"}</tool_call>') == []


def test_mistral_calls_read_each_call_to_the_end_of_its_json_arguments():
    # As Ministral 3's template writes two calls; a brace inside a string ends no call.
    turn = '[TOOL_CALLS]area[ARGS]{"base": 10, "city": "S}F"}[TOOL_CALLS]geo.distance[ARGS]{"stops": ["A", "B"]}'
    assert mistral_calls(turn) == [
        ToolCall("area", {"base": 10, "city": "S}F"}),
        ToolCall("geo.distance", {"stops": ["A", "B"]}),
    ]
    assert mistral_calls('[TOOL_CALLS]area[ARGS]{"base": 10') == []
    assert mistral_calls("[TOOL_CALLS]area[ARGS][10]") == []
    # The think reader reads Ministral's calls beside the <tool_call> blocks of Qwen3.5 and Nemotron-H.
    assert general_check.CALL_READERS["think"]('[TOOL_CALLS]area[ARGS]{"base": 10}') == [
        ToolCall("area", {"base": 10})
    ]


@pytest.mark.parametrize(
    ("turn", "calls"),
    [
        # The channel-first header gpt-oss writes after its reasoning; the engine leaves out the <|call|> it stopped on.
        (
            "<|channel|>analysis<|message|>Need area.<|end|><|start|>assistant"
            '<|channel|>commentary to=functions.area <|constrain|>json<|message|>{"base":10,"city":"SF"}',
            [ToolCall("area", {"base": 10, "city": "SF"})],
        ),
        # The recipient-first header its template writes, as the turn's first message.
        (
            ' to=functions.area<|channel|>commentary json<|message|>{"base": 10}<|call|>',
            [ToolCall("area", {"base": 10})],
        ),
        # A bare recipient names a function too, as vLLM reads it; a built-in tool does not.
        ('<|channel|>commentary to=area json<|message|>{"base": 10}', [ToolCall("area", {"base": 10})]),
        ('<|channel|>commentary to=browser.search json<|message|>{"query": "area"}', []),
        # Two calls, the first ended by <|end|> rather than the <|call|> the engine stops on.
        (
            '<|channel|>commentary to=functions.area json<|message|>{"base": 10}<|end|>'
            '<|start|>assistant<|channel|>commentary to=functions.volume json<|message|>{"side": 2}',
            [ToolCall("area", {"base": 10}), ToolCall("volume", {"side": 2})],
        ),
        # A plain answer, and a call spelled out in the reasoning or the answer, make no call.
        ("<|channel|>analysis<|message|>Easy.<|end|><|start|>assistant<|channel|>final<|message|>It is 50.", []),
        (
            '<|channel|>analysis<|message|>Send to=functions.area {"base": 1}.<|end|>'
            '<|start|>assistant<|channel|>final<|message|>{"base": 1}',
            [],
        ),
        # Malformed JSON: cut short, or not an object.
        ('<|channel|>commentary to=functions.area <|constrain|>json<|message|>{"base": 10', []),
        ("<|channel|>commentary to=functions.area <|constrain|>json<|message|>[10]", []),
    ],
)
def test_harmony_calls_are_the_messages_to_a_function(turn, calls):
    assert harmony_calls(turn) == calls


@pytest.mark.parametrize(
    ("turn", "calls"),
    [
        # After the thought channel; the engine leaves out the <|tool_response> it stopped on.
        (
            '<|channel>thought\nThe user wants the area.<channel|><|tool_call>call:area{base:10,city:<|"|>SF, CA<|"|>}'
            "<tool_call|>",
            [ToolCall("area", {"base": 10, "city": "SF, CA"})],
        ),
        # Two calls: the second has the opener without "call" that vLLM also reads, and spaces around its lexemes.
        (
            "<|tool_call>call:area{base:10}<tool_call|><|tool_call>:volume{ side : 2 }<tool_call|>",
            [ToolCall("area", {"base": 10}), ToolCall("volume", {"side": 2})],
        ),
        # A bare value other than a number, true, false or null reads as text, as vLLM reads it.
        (
            "<|tool_call>call:area{unit:square feet,zip:94103}<tool_call|>",
            [ToolCall("area", {"unit": "square feet", "zip": 94103})],
        ),
        # A <|tool_call> in a thought channel left open is a call, as vLLM reads the token.
        ("<|channel>thought\nCall it.<|tool_call>call:area{base:10}<tool_call|>", [ToolCall("area", {"base": 10})]),
        # A plain answer makes no call.
        ("<|channel>thought\nEasy.<channel|>It is 50.<turn|>", []),
        # Malformed: a string never closed, a call cut short inside its arguments or before its closing token.
        ('<|tool_call>call:area{city:<|"|>SF}<tool_call|>', []),
        ("<|tool_call>call:area{base:10", []),
        ("<|tool_call>call:area{base:10}", []),
    ],
)
def test_gemma4_calls_read_its_argument_syntax(turn, calls):
    assert gemma4_calls(turn) == calls


@pytest.mark.parametrize(
    ("turn", "calls"),
    [
        # After its thinking, the model opens a message named for the tool, holding the call as JSON.
        (
            '<|content_thinking|>Call it.<|end_message|><|message_model|>area<|content_invoke_tool_json|>{"name":"area",'
            '"args":{"base":10,"city":"SF"}}<|end_message|>',
            [ToolCall("area", {"base": 10, "city": "SF"})],
        ),
        # Two calls, the second cut before its message ends.
        (
            '<|message_model|>a<|content_invoke_tool_json|>{"name":"a","args":{}}<|end_message|><|message_model|>b'
            '<|content_invoke_tool_json|> {"name": "b", "args": {"x": [1]}} ',
            [ToolCall("a", {}), ToolCall("b", {"x": [1]})],
        ),
        # A text answer makes no call; nor does broken JSON, or an object without its name or its args object.
        ("<|content_thinking|>Easy.<|end_message|><|message_model|><|content_text|>It is 50.<|end_message|>", []),
        ('<|content_invoke_tool_json|>{"name":"area","args":{"base":10<|end_message|>', []),
        ('<|content_invoke_tool_json|>{"args":{"base":10}}<|end_message|>', []),
        ('<|content_invoke_tool_json|>{"name":"area","arguments":{"base":10}}<|end_message|>', []),
    ],
)
def test_inkling2_calls_read_each_json_call_block(turn, calls):
    assert inkling2_calls(turn) == calls


def _round_trip(profile, assistant: dict) -> list[ToolCall]:
    """The calls the profile's reader finds in the assistant turn its template renders from ``assistant``."""
    tokenizer, item = _tokenizer(), _tool_item()
    messages = [
        {"role": "system", "content": system_prompt(profile.reasoning_strength)},
        {"role": "user", "content": item["prompt"]},
        assistant,
    ]
    variables = {"chat_template": profile.template_text, "tools": item["tools"], **profile.eval_template_kwargs}
    full = tokenizer.apply_chat_template(messages, tokenize=False, **variables)
    prompt = render_prompt(tokenizer, profile, item)
    assert full.startswith(prompt)
    prefix = profile.split_turn(prompt, "")[0]
    return general_check.CALL_READERS[profile.reply_format](prefix + full[len(prompt) :])


# A call's arguments in every JSON type, one string holding the delimiters of each call syntax.
TYPED_ARGUMENTS = {
    "base": 10,
    "height": 5.5,
    "city": 'San Francisco, CA: {"north": [1]}',
    "stops": ["Monterey", "Santa Barbara"],
    "metric": True,
    "unit": None,
    "conditions": {"school": "Bluebird HS", "grades": [9, 10]},
}


def test_each_reader_reads_the_call_its_template_writes():
    call = {"type": "function", "function": {"name": "area", "arguments": {"base": 10, "city": "San Francisco"}}}
    glimmer = {"role": "assistant", "content": "", "reasoning_content": "Call area.", "tool_calls": [call]}
    assert _round_trip(GLIMMER, glimmer) == [ToolCall("area", {"base": 10, "city": "San Francisco"})]
    qwen = {"role": "assistant", "content": "", "tool_calls": [call]}
    assert _round_trip(QWEN3_5_4B, qwen) == [ToolCall("area", {"base": "10", "city": "San Francisco"})]
    # gpt-oss and Inkling 2 write JSON and Gemma 4 its own syntax after the reasoning; each argument reads back in
    # its type.
    typed = {"type": "function", "function": {"name": "geo.area", "arguments": TYPED_ARGUMENTS}}
    for profile in (GPT_OSS_20B, GEMMA4_26B_A4B, INKLING2_MINI):
        reasoned = {"role": "assistant", "content": "", "reasoning_content": "Call it.", "tool_calls": [typed]}
        assert _round_trip(profile, reasoned) == [ToolCall("geo.area", TYPED_ARGUMENTS)]


@pytest.fixture(scope="module")
def release_templates() -> dict[str, str]:
    """The gpt-oss and Gemma 4 releases' own chat templates at the profiles' revisions."""
    try:
        return {
            profile.hub_id: pathlib.Path(
                hf_hub_download(profile.hub_id, "chat_template.jinja", revision=profile.revision, token=False)
            ).read_text(encoding="utf-8")
            for profile in (GPT_OSS_20B, GEMMA4_26B_A4B)
        }
    except OSError as error:
        pytest.skip(f"the release chat templates are neither cached nor downloadable: {error}")


@pytest.mark.parametrize(
    ("profile", "variables", "reasoning_key"),
    [
        (GPT_OSS_20B, {"reasoning_effort": "low"}, "thinking"),
        (GEMMA4_26B_A4B, {"enable_thinking": True}, "reasoning_content"),
    ],
    ids=["gpt-oss", "gemma4"],
)
def test_each_reader_reads_the_call_its_release_template_writes(release_templates, profile, variables, reasoning_key):
    tokenizer, item = _tokenizer(), _tool_item()
    call = {"type": "function", "function": {"name": "geo.area", "arguments": TYPED_ARGUMENTS}}
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": item["prompt"]}]
    assistant = {"role": "assistant", "content": "", reasoning_key: "Call it.", "tool_calls": [call]}

    def render(conversation: list[dict], **flags) -> str:
        template = release_templates[profile.hub_id]
        return tokenizer.apply_chat_template(
            conversation, tools=item["tools"], chat_template=template, tokenize=False, **variables, **flags
        )

    prompt, full = render(messages, add_generation_prompt=True), render([*messages, assistant])
    assert full.startswith(prompt)
    turn = profile.split_turn(prompt, "")[0] + full[len(prompt) :]
    assert general_check.CALL_READERS[profile.reply_format](turn) == [ToolCall("geo.area", TYPED_ARGUMENTS)]


# A call the reference accepts: the omittable boolean left out, strings and list order as BFCL accepts them.
CORRECT_ARGUMENTS = {
    "base": 10,
    "height": 5,
    "city": "san francisco",
    "stops": ["Santa Barbara", "Monterey"],
    "conditions": {"school": "Bluebird HS"},
}


@pytest.mark.parametrize(
    ("arguments", "correct"),
    [
        (CORRECT_ARGUMENTS, True),
        # Text values read by the parameter's type, as an ATEM or Qwen3.5 call writes them.
        (
            {
                "base": "10",
                "height": "5.0",
                "city": " San Francisco ",
                "stops": '["Monterey", "Santa Barbara"]',
                "metric": "true",
                "conditions": '{"school": "Bluebird High School", "department": "science"}',
            },
            True,
        ),
        # An optional argument is not scored.
        (CORRECT_ARGUMENTS | {"unit": "feet"}, True),
        (CORRECT_ARGUMENTS | {"base": 11}, False),
        ({k: v for k, v in CORRECT_ARGUMENTS.items() if k != "base"}, False),
        (CORRECT_ARGUMENTS | {"stops": ["Monterey"]}, False),
        (CORRECT_ARGUMENTS | {"metric": 1}, False),
        (CORRECT_ARGUMENTS | {"conditions": {"school": "Bluebird HS", "grade": "A"}}, False),
    ],
)
def test_tool_use_scores_the_required_arguments(arguments, correct):
    assert score_tool_use(_tool_item(), [ToolCall("area", arguments)]) is correct


def test_tool_use_wants_one_call_to_the_reference_name():
    assert not score_tool_use(_tool_item(), [])
    assert not score_tool_use(_tool_item(), [ToolCall("area", CORRECT_ARGUMENTS)] * 2)
    assert not score_tool_use(_tool_item(), [ToolCall("volume", CORRECT_ARGUMENTS)])
    # The template lists a bare tool as namespace "area.*", so a doubled name is that tool; a dotted one is not.
    assert score_tool_use(_tool_item(), [ToolCall("area.area", CORRECT_ARGUMENTS)])
    assert score_tool_use(_tool_item("geo.area"), [ToolCall("geo.area", CORRECT_ARGUMENTS)])
    assert not score_tool_use(_tool_item("geo.area"), [ToolCall("geo.area.geo.area", CORRECT_ARGUMENTS)])
    assert not score_tool_use(_tool_item("geo.area"), [ToolCall("area", CORRECT_ARGUMENTS)])


@pytest.mark.parametrize(
    ("reply_format", "generated"),
    [
        (
            "harmony",
            "<|channel|>analysis<|message|>Call area.<|end|><|start|>assistant<|channel|>commentary to=functions.area "
            f"<|constrain|>json<|message|>{json.dumps(CORRECT_ARGUMENTS)}",
        ),
        (
            "gemma4",
            '<|channel>thought\nCall area.<channel|><|tool_call>call:area{base:10,city:<|"|>san francisco<|"|>,'
            'conditions:{school:<|"|>Bluebird HS<|"|>},height:5,stops:[<|"|>Santa Barbara<|"|>,<|"|>Monterey<|"|>]}'
            "<tool_call|>",
        ),
    ],
)
def test_gpt_oss_and_gemma4_replies_score_their_tool_items(reply_format, generated):
    reply = {"id": "bfcl-simple_0", "seed": 0, "generated": generated, "turn_prefix": "", "reply_format": reply_format}
    (score,) = score_replies([_tool_item()], [reply])[0]
    assert score.correct and score.parsed == [{"name": "area", "arguments": CORRECT_ARGUMENTS}]


def test_glimmer_renders_the_neutral_prompt_at_the_grounded_level_with_its_tools():
    tokenizer, item = _tokenizer(), _tool_item()
    prompt = render_prompt(tokenizer, GLIMMER, item)
    system = prompt.partition("<|start|>system<|message|>")[2].partition("<|eot|>")[0]
    assert system.startswith(f"{SYSTEM_PROMPT}\n\nReasoning strength: low.\n\nIn this environment you have access")
    assert system.count("Reasoning strength") == 1
    assert '{"name": "area", "description": "Area of a lot.", "parameters": {"type": "object"' in system
    assert system.endswith('# Valid recipients: "self", "area.*", "user".')
    assert prompt.endswith(f"<|start|>user<|message|>{item['prompt']}<|eot|><|start|>assistant")
    # Without tools the system turn is the neutral prompt and the level alone.
    plain = render_prompt(tokenizer, GLIMMER, _math_item())
    assert (
        f'<|start|>system<|message|>{SYSTEM_PROMPT}\n\nReasoning strength: low.\n\n# Valid recipients: "self", "user".<|eot|>'
        in plain
    )
    # The level line is the grounded prompt's own.
    assert grounded_system_prompt("low").endswith(system_prompt("low").removeprefix(SYSTEM_PROMPT))


def test_a_thinking_off_profile_renders_no_level_line():
    prompt = render_prompt(_tokenizer(), QWEN3_5_4B, _math_item())
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert SYSTEM_PROMPT in prompt and "Reasoning strength" not in prompt


def test_analysis_renders_without_the_system_prompt_or_at_the_templates_defaults():
    tokenizer, item = _tokenizer(), _math_item()
    pinned = render_prompt(tokenizer, QWEN3_5_4B, item)
    bare = render_prompt(tokenizer, QWEN3_5_4B, item, system=False)
    assert SYSTEM_PROMPT in pinned and SYSTEM_PROMPT not in bare
    assert bare.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    # {} leaves the template's defaults: Qwen3.5 then thinks, so no empty think block closes the prompt.
    thinking = render_prompt(tokenizer, QWEN3_5_4B, item, system=False, template_kwargs={})
    assert not thinking.endswith("</think>\n\n") and thinking.endswith("<|im_start|>assistant\n<think>\n")
    # None keeps the pinned variables.
    assert render_prompt(tokenizer, QWEN3_5_4B, item, template_kwargs=None) == pinned


def test_analysis_states_another_reasoning_level():
    prompt = render_prompt(_tokenizer(), GLIMMER, _math_item(), reasoning_strength="high")
    assert f"{SYSTEM_PROMPT}\n\nReasoning strength: high." in prompt and "Reasoning strength: low" not in prompt


def test_gpt_oss_and_gemma4_prompts_declare_the_items_tools():
    tokenizer, item = _tokenizer(), _tool_item()
    oss = render_prompt(tokenizer, GPT_OSS_20B, item)
    assert "every message.\nCalls to these tools must go to the commentary channel: 'functions'.<|end|>" in oss
    assert (
        f"<|start|>developer<|message|># Instructions\n\n{SYSTEM_PROMPT}\n\n# Tools\n\n## functions\n\n"
        "namespace functions {\n\n// Area of a lot.\ntype area = (_: {\nbase: number,\nheight: number,\n"
    ) in oss
    assert oss.endswith(
        f"}} // namespace functions<|end|><|start|>user<|message|>{item['prompt']}<|end|><|start|>assistant"
    )
    # Without tools the developer message is the instructions alone, as the grounded rows render it.
    plain = render_prompt(tokenizer, GPT_OSS_20B, _math_item())
    assert (
        f"<|start|>developer<|message|># Instructions\n\n{SYSTEM_PROMPT}<|end|>" in plain and "functions" not in plain
    )
    # Harmony writes a call alone in its message: the template refuses a turn holding two, or text beside one.
    call = {"type": "function", "function": {"name": "area", "arguments": {"base": 10}}}
    for turn in ({"content": "", "tool_calls": [call, call]}, {"content": "Calling area.", "tool_calls": [call]}):
        with pytest.raises(TemplateError, match="one tool call per turn, alone"):
            tokenizer.apply_chat_template(
                [{"role": "assistant", **turn}], chat_template=GPT_OSS_20B.template_text, tokenize=False
            )
    gemma = render_prompt(tokenizer, GEMMA4_26B_A4B, item)
    assert '<|tool>declaration:area{description:<|"|>Area of a lot.<|"|>,parameters:{properties:{base:{type:' in gemma


@pytest.fixture(scope="module")
def glimmer_tokenizer():
    try:
        return AutoTokenizer.from_pretrained(GLIMMER.hub_id, revision=GLIMMER.revision, token=False)
    except OSError as error:
        pytest.skip(f"the Muse Glimmer tokenizer is neither cached nor downloadable: {error}")


def test_glimmer_prompts_tokenize_as_halo_tokenizes_a_row(glimmer_tokenizer):
    bos = glimmer_tokenizer.bos_token_id
    for item in (_math_item(), _tool_item()):
        text = render_prompt(glimmer_tokenizer, GLIMMER, item)
        assert text.startswith(
            f"<|begin_of_text|><|start|>system<|message|>{SYSTEM_PROMPT}\n\nReasoning strength: low."
        )
        ids = prompt_token_ids(glimmer_tokenizer, text)
        assert ids[0] == bos and ids.count(bos) == 1
        assert glimmer_tokenizer.decode(ids) == text
        assert GLIMMER.split_turn(text, _glimmer("Answer: 18"))[2] == "Answer: 18"


def test_reject_unscorable(monkeypatch):
    assert scorable_tasks("think") == scorable_tasks("harmony") == scorable_tasks("inkling2") == TASKS
    reject_unscorable([_math_item(), _tool_item()], "inkling2")
    # A reply format with no call reader scores every task but tool use.
    monkeypatch.delitem(general_check.CALL_READERS, "inkling2")
    assert scorable_tasks("inkling2") == ("math", "knowledge", "instruction_following")
    reject_unscorable([_math_item()], "inkling2")
    with pytest.raises(ValueError, match="no tool calls in the 'inkling2' reply format"):
        reject_unscorable([_math_item(), _tool_item()], "inkling2")
    with pytest.raises(ValueError, match="unknown tasks"):
        reject_unscorable([_math_item() | {"task": "poetry"}], "channels")


def _items() -> list[dict]:
    return [_math_item(), _knowledge_item(), _instruction_item(), _tool_item()]


def _replies() -> list[dict]:
    math, knowledge, instructions, tool = _items()
    arguments = {
        "base": "10",
        "height": "5",
        "city": "SF",
        "stops": '["Monterey", "Santa Barbara"]',
        "conditions": '{"school": "Bluebird HS"}',
    }
    return [
        _reply(math, 0, _glimmer("9 + 9 = 18.\n\nAnswer: 18"), 120),
        _reply(knowledge, 0, _glimmer("The answer is (B)"), 80),
        _reply(instructions, 0, _glimmer("three plain words"), 60),
        _reply(tool, 0, _atem("area", **arguments), 140),
        _reply(math, 1, _glimmer("Answer: 81"), 100),
        _reply(knowledge, 1, _glimmer(f"{ABSTENTION} They cover nothing."), 40),
        _reply(instructions, 1, _glimmer("two, words"), 20),
        _reply(tool, 1, _glimmer("I would call area."), 20),
    ]


def test_score_replies_reports_each_task_per_seed_with_mean_and_std():
    result = report(score_replies(_items(), _replies()))
    assert result["per_seed"][0] == {
        "math": 1.0,
        "knowledge": 1.0,
        "instruction_following": 1.0,
        "tool_use": 1.0,
        "abstained": 0.0,
        "mean_output_tokens": 100.0,
    }
    assert result["per_seed"][1] == {
        "math": 0.0,
        "knowledge": 0.0,
        "instruction_following": 0.0,
        "tool_use": 0.0,
        "abstained": 0.25,
        "mean_output_tokens": 45.0,
    }
    assert result["summary"]["math"]["mean"] == 0.5
    assert result["summary"]["math"]["std"] == pytest.approx(0.7071, abs=1e-4)
    parsed = {score["item_id"]: score["parsed"] for score in result["items"][0]}
    assert parsed["gsm8k-0001"] == "18" and parsed["mmlu-00001"] == "B" and parsed["ifeval-1000"] == []
    arguments = {"base": 10, "height": 5, "city": "SF", "stops": ["Monterey", "Santa Barbara"]}
    assert parsed["bfcl-simple_0"] == [
        {"name": "area", "arguments": arguments | {"conditions": {"school": "Bluebird HS"}}}
    ]
    assert [score["parsed"] for score in result["items"][1]] == [
        "81",
        None,
        ["punctuation:no_comma", "length_constraints:number_words"],
        [],
    ]


def test_score_replies_wants_one_reply_per_item_and_seed():
    items, replies = _items(), _replies()
    with pytest.raises(ValueError, match="no reply for 1 items"):
        score_replies(items, replies[:-1])
    with pytest.raises(ValueError, match="two replies at seed 0"):
        score_replies(items, [*replies, replies[0]])
    with pytest.raises(ValueError, match="which the items do not hold"):
        score_replies(items[1:], replies)


def test_rescoring_rewrites_the_metrics_and_keeps_the_run(tmp_path, monkeypatch):
    items_path, run = tmp_path / "items.jsonl", tmp_path / "run"
    run.mkdir()
    write_jsonl(items_path, _items())
    for seed in (0, 1):
        write_jsonl(run / f"replies_seed{seed}.jsonl", [r for r in _replies() if r["seed"] == seed])
    (run / "metrics.json").write_text(json.dumps({"run": {"model": "m"}}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["general_check.py", "score", "--items", str(items_path), "--run", str(run)])
    general_check.main()
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["run"] == {"model": "m"}
    assert metrics["per_seed"]["0"]["math"] == 1.0 and metrics["per_seed"]["1"]["abstained"] == 0.25


def _run(correct: dict[str, list[bool]], seeds: int = 3) -> dict:
    """A metrics.json as a run writes it (seeds as text), each task's items correct at every seed as given."""
    scores = {
        seed: [
            ItemScore(f"{task}-{i}", task, value, False, None, 100 + i)
            for task, values in correct.items()
            for i, value in enumerate(values)
        ]
        for seed in range(seeds)
    }
    return json.loads(json.dumps(report(scores)))


def test_compare_flags_a_drop_beyond_two_paired_standard_errors():
    base = _run({"math": [True] * 40, "knowledge": [True, False] * 20, "tool_use": [True] * 40})
    tuned = _run(
        {"math": [True] * 30 + [False] * 10, "knowledge": [True, False] * 20, "tool_use": [True] * 39 + [False]}
    )
    rows = {row["metric"]: row for row in compare(base, tuned)}
    assert rows["math"]["delta"] == pytest.approx(-0.25)
    assert rows["math"]["paired_se"] == pytest.approx(0.0693, abs=1e-4)
    assert rows["math"]["clear_drop"]
    assert rows["knowledge"]["delta"] == 0 and not rows["knowledge"]["clear_drop"]
    # One item of 40 lost: a delta of one standard error, within the noise.
    assert rows["tool_use"]["delta"] == pytest.approx(-0.025) and not rows["tool_use"]["clear_drop"]
    assert rows["instruction_following"]["delta"] is None and not rows["instruction_following"]["clear_drop"]
    assert rows["mean_output_tokens"]["delta"] == 0 and not rows["mean_output_tokens"]["clear_drop"]
    table = format_comparison(compare(base, tuned))
    assert [line.split()[0] for line in table.splitlines() if line.endswith("clear drop")] == ["math"]


def test_compare_refuses_runs_on_different_items():
    with pytest.raises(ValueError, match="different math items"):
        compare(_run({"math": [True] * 4}), _run({"math": [True] * 5}))
