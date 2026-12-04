"""Replay rows with a tokenizer built in memory (the pinned templates render text alone): the prompt the general check
sends, each sampled reply's row or drop reason, a tool call's row under its tools, and one column and key set
`datasets` reads as one struct, a tool row rendered as Halo's SFT renders it; Ministral's own template through its
release tokenizer, skipped when that is neither cached nor downloadable:
python -m pytest competition/grounded/test_replay_rows.py"""

import json

import datasets
import general_check
import pytest
from grpo_rollouts import build_renderer, turn_shape
from jsonl import write_jsonl
from model_profiles import (
    GEMMA4_26B_A4B,
    GLIMMER,
    GPT_OSS_20B,
    MINISTRAL_3_8B,
    PROFILES,
    QWEN3_5_4B,
    load_tokenizer,
    prompt_token_ids,
)
from replay_rows import (
    Sample,
    prepare,
    render_row,
    replay_row,
    require_prompts,
    tool_row,
    uniform_rows,
    verify_renders,
)
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from halo.data.chat_render import render_conversation

RECORD = {"id": "tulu-1", "stratum": "chat", "prompt": "Name three primes."}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "area",
            "description": "The area of a square.",
            "parameters": {"type": "object", "properties": {"side": {"type": "integer"}}, "required": ["side"]},
        },
    }
]
TOOL_RECORD = {
    "id": "hermes-1",
    "stratum": "tool_use",
    "prompt": "What is the area of a square of side 4?",
    "tools": TOOLS,
}
QWEN_STOP, GLIMMER_STOP = "<|im_end|>", "<|eot|>"
GLIMMER_REPLY = " to=self<|message|>Small ones.<|eom|><|start|>assistant to=user<|message|>2, 3 and 5."
QWEN_CALL = "<tool_call>\n<function=area>\n<parameter=side>\n4\n</parameter>\n</function>\n</tool_call>"
ATEM_CALL = (
    ' to=self<|message|>Use area.<|eom|><|start|>assistant to=area<|message|><atem:function_calls>\n<atem:invoke name="area">'
    '\n<atem:parameter name="side">4</atem:parameter>\n</atem:invoke>\n</atem:function_calls>'
)
# Gemma 4's own replies with thinking on at low, verbatim from the base's general check (run gemma4-general, seed 0):
# GSM8K items 0345 and 0217, the second's reasoning ending in a newline before <channel|>, and BFCL simple_24's call,
# after which the engine stopped on <|tool_response>. GCD_RECORD holds that item's prompt and tool.
GEMMA_MATH_REPLIES = (
    "<|channel>thought\n*   40 tables with 4 legs each.\n    *   50 tables with 3 legs each.\n\n    *   Legs from "
    "4-legged tables: 40 * 4 = 160.\n    *   Legs from 3-legged tables: 50 * 3 = 150.\n\n    *   Total legs = 160 + 150 = "
    "310.<channel|>To find the total number of legs, calculate the legs for each type of table and then add them "
    "together:\n\n1.  **4-legged tables:** 40 tables × 4 legs/table = 160 legs\n2.  **3-legged tables:** 50 tables × 3 "
    "legs/table = 150 legs\n3.  **Total legs:** 160 + 150 = 310 legs\n\nAnswer: 310",
    "<|channel>thought\n*   Number of roses = 4\n    *   Number of dahlias = roses + 7\n    *   Total flowers = roses + "
    "dahlias\n\n    *   Roses = 4\n    *   Dahlias = 4 + 7 = 11\n    *   Total flowers = 4 + 11 = 15\n\n    *   Roses: 4\n"
    "    *   Dahlias: 7 + 4 = 11\n    *   Total: 4 + 11 = 15\n<channel|>To find the total number of flowers in the vase, "
    "follow these steps:\n\n1.  **Identify the number of roses:** There are 4 roses.\n2.  **Calculate the number of "
    "dahlias:** There are 7 more dahlias than roses. So, $4 + 7 = 11$ dahlias.\n3.  **Calculate the total number of "
    "flowers:** Add the roses and the dahlias together. $4 + 11 = 15$.\n\nAnswer: 15",
)
GEMMA_CALL_REPLY = (
    "<|channel>thought\nThe user wants to find the greatest common divisor (GCD) of 12 and 18. I can use the `math.gcd` "
    "tool to find this.<channel|><|tool_call>call:math.gcd{num1:12,num2:18}<tool_call|>"
)
GEMMA_STOP, GEMMA_CALL_STOP = "<turn|>", "<|tool_response>"
GCD_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "math.gcd",
            "description": "Calculate the greatest common divisor of two integers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "num1": {"type": "integer", "description": "First number."},
                    "num2": {"type": "integer", "description": "Second number."},
                },
                "required": ["num1", "num2"],
            },
        },
    }
]
GCD_RECORD = {
    "id": "gcd-1",
    "stratum": "tool_use",
    "prompt": "Find the greatest common divisor (GCD) of 12 and 18",
    "tools": GCD_TOOLS,
}


def _tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")


def _setup(profile, record=RECORD, tokenizer=None):
    tokenizer = tokenizer or _tokenizer()
    level = profile.eval_template_kwargs.get("reasoning_effort")
    shape = turn_shape(build_renderer(tokenizer, profile, level), tokenizer)
    return tokenizer, level, shape, prepare(tokenizer, profile, record, level)


def _row(profile, text: str, stop: str, finish: str = "stop", tokens: int = 7, max_length: int | None = None):
    tokenizer, level, shape, prompt = _setup(profile)
    return replay_row(prompt, Sample(text, finish, stop, tokens), shape, profile, tokenizer, level, max_length)


def _tool_row(profile, text: str, stop: str, tokenizer=None, record=TOOL_RECORD):
    tokenizer, level, _, prompt = _setup(profile, record, tokenizer)
    return tool_row(prompt, Sample(text, "stop", stop, 30), profile, tokenizer, level, None)


@pytest.mark.parametrize(
    ("profile", "opening"),
    [(QWEN3_5_4B, "<|im_start|>assistant\n<think>\n\n</think>\n\n"), (GLIMMER, "<|start|>assistant")],
)
def test_the_prompt_is_the_general_checks_in_eval_mode(profile, opening):
    tokenizer, _, _, prompt = _setup(profile)
    text = general_check.render_prompt(tokenizer, profile, RECORD)
    assert prompt.ids == prompt_token_ids(tokenizer, text) and prompt.tools is None
    assert prompt.messages == [
        {"role": "system", "content": general_check.system_prompt(profile.reasoning_strength)},
        {"role": "user", "content": "Name three primes."},
    ]
    # The eval-mode opening: Qwen with thinking off writes its empty think block; Glimmer opens the turn.
    assert prompt.opening == opening and text.endswith(opening)


def test_a_tool_prompt_declares_its_tools_as_the_general_check_does():
    tokenizer, _, _, prompt = _setup(QWEN3_5_4B, TOOL_RECORD)
    text = general_check.render_prompt(tokenizer, QWEN3_5_4B, TOOL_RECORD)
    assert prompt.ids == prompt_token_ids(tokenizer, text) and '"name": "area"' in text
    assert json.loads(prompt.tools) == TOOLS and prompt.prefix == "<think>\n\n</think>\n\n"


def test_a_reply_that_renders_back_becomes_a_row_with_its_reasoning_and_level():
    system, user = _setup(QWEN3_5_4B)[3].messages
    assert _row(QWEN3_5_4B, "2, 3 and 5.", QWEN_STOP) == (
        {"messages": [system, user, {"role": "assistant", "content": "2, 3 and 5.", "reasoning_content": None}]},
        None,
    )
    row, reason = _row(GLIMMER, GLIMMER_REPLY, GLIMMER_STOP)
    assert reason is None and "reasoning_effort" not in row and "tools" not in row
    assert row["messages"][0]["content"].endswith("Reasoning strength: low.")
    assert row["messages"][-1] == {"role": "assistant", "content": "2, 3 and 5.", "reasoning_content": "Small ones."}
    harmony = (
        "<|channel|>analysis<|message|>Small ones.<|end|><|start|>assistant<|channel|>final<|message|>2, 3 and 5."
    )
    row, reason = _row(GPT_OSS_20B, harmony, "<|return|>")
    assert reason is None and row["reasoning_effort"] == "low"
    assert row["messages"][-1]["reasoning_content"] == "Small ones."


@pytest.mark.parametrize("reply", GEMMA_MATH_REPLIES, ids=["reasoning-ends-in-text", "reasoning-ends-in-newline"])
def test_gemmas_own_reply_trains_its_reasoning_as_written(reply):
    tokenizer, level, shape, prompt = _setup(GEMMA4_26B_A4B)
    row, reason = replay_row(
        prompt, Sample(reply, "stop", GEMMA_STOP, 120), shape, GEMMA4_26B_A4B, tokenizer, level, None
    )
    assert reason is None and row["reasoning_effort"] == "low"
    # The reasoning is kept verbatim, a newline the model wrote before <channel|> included.
    reasoning, _, answer = reply.removeprefix("<|channel>thought\n").partition("<channel|>")
    assert row["messages"][-1] == {"role": "assistant", "content": answer, "reasoning_content": reasoning}
    assert render_row(tokenizer, GEMMA4_26B_A4B, row).endswith(prompt.opening + reply + "<turn|>\n")


@pytest.mark.parametrize(
    ("profile", "text", "stop", "finish", "max_length", "reason"),
    [
        (QWEN3_5_4B, "2, 3 and", QWEN_STOP, "length", None, "cut_at_max_tokens"),
        (QWEN3_5_4B, "2, 3 and 5.", "<|endoftext|>", "stop", None, "ended_without_turn_end"),
        (GLIMMER, " to=self<|message|>Only thinking", GLIMMER_STOP, "stop", None, "unparsed"),
        (QWEN3_5_4B, "  \n", QWEN_STOP, "stop", None, "empty_answer"),
        # Qwen's template trims the answer, so a row would train other text than the reply ending in a newline.
        (QWEN3_5_4B, "2, 3 and 5.\n\n", QWEN_STOP, "stop", None, "renders_differently"),
        (QWEN3_5_4B, "2, 3 and 5.", QWEN_STOP, "stop", 30, "over_max_length"),
    ],
)
def test_each_unfit_reply_is_dropped_with_its_reason(profile, text, stop, finish, max_length, reason):
    assert _row(profile, text, stop, finish, max_length=max_length) == (None, reason)


@pytest.mark.parametrize(
    ("profile", "text", "stop", "arguments", "reasoning"),
    [
        # Qwen3.5's parameter blocks hold text; an ATEM value reads as JSON where it parses, as vLLM reads it.
        (QWEN3_5_4B, QWEN_CALL, QWEN_STOP, {"side": "4"}, None),
        (GLIMMER, ATEM_CALL, GLIMMER_STOP, {"side": 4}, "Use area."),
    ],
)
def test_a_call_becomes_the_assistants_tool_calls_beside_the_rows_tools(profile, text, stop, arguments, reasoning):
    tokenizer, level, shape, prompt = _setup(profile, TOOL_RECORD)
    row, reason = tool_row(prompt, Sample(text, "stop", stop, 30), profile, tokenizer, level, None)
    assert reason is None and json.loads(row["tools"]) == TOOLS
    (call,) = row["messages"][-1]["tool_calls"]
    assert call == {"type": "function", "function": {"name": "area", "arguments": json.dumps(arguments)}}
    assert row["messages"][-1]["content"] == "" and row["messages"][-1]["reasoning_content"] == reasoning
    # These templates write a block per argument and take no JSON text: the render parses it, as Halo's does, and
    # the row trains the turn the model wrote.
    assert render_row(tokenizer, profile, row).endswith(prompt.opening + text + shape.tail(stop))


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (QWEN_CALL + "\n" + QWEN_CALL, "not_one_call"),
        ("I would answer in words.", "not_one_call"),
        ("Let me call it.\n" + QWEN_CALL, "renders_differently"),
    ],
)
def test_a_reply_without_one_bare_call_is_dropped(text, reason):
    assert _tool_row(QWEN3_5_4B, text, QWEN_STOP) == (None, reason)


def test_gemmas_call_turn_closes_on_the_tool_response_its_template_writes():
    # Gemma 4 ends a call on <|tool_response>, where its template closes a call's turn, not on an answer's <turn|>.
    row, reason = _tool_row(GEMMA4_26B_A4B, GEMMA_CALL_REPLY, GEMMA_CALL_STOP, record=GCD_RECORD)
    assert reason is None and json.loads(row["tools"]) == GCD_TOOLS
    (call,) = row["messages"][-1]["tool_calls"]
    assert call == {"type": "function", "function": {"name": "math.gcd", "arguments": '{"num1": 12, "num2": 18}'}}
    assert row["messages"][-1]["reasoning_content"] == (
        "The user wants to find the greatest common divisor (GCD) of 12 and 18. I can use the `math.gcd` tool to find this."
    )
    _, _, _, prompt = _setup(GEMMA4_26B_A4B, GCD_RECORD)
    assert render_row(_tokenizer(), GEMMA4_26B_A4B, row).endswith(prompt.opening + GEMMA_CALL_REPLY + GEMMA_CALL_STOP)
    # A call the engine ended on another token would train a turn the model did not close that way.
    assert _tool_row(GEMMA4_26B_A4B, GEMMA_CALL_REPLY, GEMMA_STOP, record=GCD_RECORD) == (
        None,
        "ended_without_turn_end",
    )
    # A call after an empty thought channel, which the base also writes (BFCL simple_0, same run): the template writes
    # no channel for an empty reasoning, so the row would train other text than the model wrote.
    empty = "<|channel>thought\n<channel|><|tool_call>call:math.gcd{num1:12,num2:18}<tool_call|>"
    assert _tool_row(GEMMA4_26B_A4B, empty, GEMMA_CALL_STOP, record=GCD_RECORD) == (None, "renders_differently")


@pytest.fixture(scope="module")
def ministral_tokenizer():
    try:
        return load_tokenizer(MINISTRAL_3_8B.hub_id, MINISTRAL_3_8B.revision)
    except OSError as error:
        pytest.skip(f"the Ministral 3 tokenizer is neither cached nor downloadable: {error}")


def test_ministral_trains_its_call_text_as_written_and_ends_the_turn(ministral_tokenizer):
    call = '[TOOL_CALLS]area[ARGS]{"side": 4}'
    row, reason = _tool_row(MINISTRAL_3_8B, call, "</s>", ministral_tokenizer)
    assert reason is None
    # The template writes JSON text arguments as stored, so the row keeps the model's text.
    assert row["messages"][-1]["tool_calls"][0]["function"]["arguments"] == '{"side": 4}'
    text = render_row(ministral_tokenizer, MINISTRAL_3_8B, row)
    assert "[AVAILABLE_TOOLS]" in text and text.endswith(f"[/INST]{call}</s>")
    for unfit, why in ((call + call, "not_one_call"), ("Sure. " + call, "renders_differently")):
        assert _tool_row(MINISTRAL_3_8B, unfit, "</s>", ministral_tokenizer) == (None, why)
    # A compact JSON spelling is not the template's: the row would train other text than the model wrote.
    compact = _tool_row(MINISTRAL_3_8B, '[TOOL_CALLS]area[ARGS]{"side":4}', "</s>", ministral_tokenizer)
    assert compact == (None, "renders_differently")


@pytest.mark.parametrize(
    ("profile", "arguments", "written"),
    [
        # Ministral's template writes JSON text arguments as stored: a compact spelling stays compact.
        (MINISTRAL_3_8B, '{"side":4}', '[TOOL_CALLS]area[ARGS]{"side":4}</s>'),
        # Qwen3.5's raises on text and writes a block per argument of the parsed mapping.
        (QWEN3_5_4B, '{"side": 4}', "<parameter=side>\n4\n</parameter>"),
        # Gemma 4's raises on text too, and closes the call's turn with <|tool_response>.
        (GEMMA4_26B_A4B, '{"side": 4}', "<|tool_call>call:area{side:4}<tool_call|><|tool_response>"),
    ],
)
def test_a_tool_row_renders_as_halos_sft_renders_it(request, profile, arguments, written):
    tokenizer = request.getfixturevalue("ministral_tokenizer") if profile is MINISTRAL_3_8B else _tokenizer()
    if profile.chat_template:
        tokenizer.chat_template = profile.template_text
    call = {"type": "function", "function": {"name": "area", "arguments": arguments}}
    messages = [
        {"role": "user", "content": TOOL_RECORD["prompt"]},
        {"role": "assistant", "content": "", "tool_calls": [call]},
    ]
    row = {"messages": messages, "tools": json.dumps(TOOLS)}
    halo = render_conversation(tokenizer, messages, row, conversation_field="messages", tools_field="tools")
    assert render_row(tokenizer, profile, row) == halo and written in halo


def test_uniform_rows_give_one_column_and_key_set_datasets_reads_as_a_struct(tmp_path):
    plain = _row(QWEN3_5_4B, "2, 3 and 5.", QWEN_STOP)[0]
    reasoned = _row(GLIMMER, GLIMMER_REPLY, GLIMMER_STOP)[0]
    call = _tool_row(QWEN3_5_4B, QWEN_CALL, QWEN_STOP)[0]
    # A column or key nothing gives a value is left out.
    assert uniform_rows([plain]) == [{"messages": [{k: m[k] for k in ("role", "content")} for m in plain["messages"]]}]
    rows = uniform_rows([plain, reasoned, call])
    assert {tuple(row) for row in rows} == {("messages", "tools")} and rows[0]["tools"] is None
    keys = {tuple(message) for row in rows for message in row["messages"]}
    assert keys == {("role", "content", "reasoning_content", "tool_calls")}
    write_jsonl(tmp_path / "mixed_keys.jsonl", [plain, reasoned, call])
    write_jsonl(tmp_path / "uniform.jsonl", rows)
    load = lambda name: datasets.load_dataset("json", data_files=str(tmp_path / name), split="train")  # noqa: E731
    assert isinstance(load("mixed_keys.jsonl").features["messages"].feature, datasets.Json)
    features = load("uniform.jsonl").features
    assert features["tools"] == datasets.Value("string")
    assert features["messages"].feature["tool_calls"].feature["function"] == {
        "name": datasets.Value("string"),
        "arguments": datasets.Value("string"),
    }


@pytest.mark.parametrize("profile", [p for p in PROFILES.values() if p.chat_template], ids=lambda p: p.hub_id)
def test_uniform_rows_leave_every_pinned_templates_render_unchanged(profile):
    tokenizer = _tokenizer()
    level = {} if profile.reasoning_effort is None else {"reasoning_effort": profile.reasoning_effort}
    prompt = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    rows = [
        {"messages": [*prompt, {"role": "assistant", "content": "A"}], **level},
        {"messages": [*prompt, {"role": "assistant", "content": "A", "reasoning_content": "R"}], **level},
    ]
    verify_renders(profile, tokenizer, rows, uniform_rows(rows))


def test_verify_renders_names_the_first_row_that_changed():
    tokenizer = _tokenizer()
    row = _row(QWEN3_5_4B, "2, 3 and 5.", QWEN_STOP)[0]
    changed = {"messages": [*row["messages"][:2], {"role": "assistant", "content": "2 and 3."}]}
    with pytest.raises(ValueError, match="row 1 renders differently"):
        verify_renders(QWEN3_5_4B, tokenizer, [row, row], [row, changed])


def test_require_prompts():
    assert require_prompts([RECORD]) == [RECORD]
    for records, message in (
        ([], "no replay prompts"),
        ([{"id": "a", "prompt": " "}], "an id and a prompt text"),
        ([RECORD, dict(RECORD)], "ids repeat, e.g. tulu-1"),
    ):
        with pytest.raises(ValueError, match=message):
            require_prompts(records)
