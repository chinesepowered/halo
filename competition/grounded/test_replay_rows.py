"""Replay rows with a tokenizer built in memory (the pinned templates render text alone): the prompt the general check
sends, each sampled reply's row or drop reason, and message keys `datasets` reads as one struct:
python -m pytest competition/grounded/test_replay_rows.py"""

import datasets
import general_check
import pytest
from grpo_rollouts import build_renderer, turn_shape
from jsonl import write_jsonl
from model_profiles import GLIMMER, GPT_OSS_20B, PROFILES, QWEN3_5_4B, prompt_token_ids
from replay_rows import Sample, prepare, replay_row, require_prompts, uniform_messages, verify_renders
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

RECORD = {"id": "tulu-1", "stratum": "chat", "prompt": "Name three primes."}
QWEN_STOP, GLIMMER_STOP = "<|im_end|>", "<|eot|>"
GLIMMER_REPLY = " to=self<|message|>Small ones.<|eom|><|start|>assistant to=user<|message|>2, 3 and 5."


def _tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")


def _setup(profile):
    tokenizer = _tokenizer()
    level = profile.eval_template_kwargs.get("reasoning_effort")
    render = build_renderer(tokenizer, profile, level)
    return tokenizer, level, render, turn_shape(render, tokenizer), prepare(tokenizer, profile, render, RECORD)


def _row(profile, text: str, stop: str, finish: str = "stop", tokens: int = 7, max_length: int | None = None):
    tokenizer, level, render, shape, prompt = _setup(profile)
    return replay_row(prompt, Sample(text, finish, stop, tokens), shape, render, tokenizer, level, max_length)


@pytest.mark.parametrize(
    ("profile", "opening"),
    [(QWEN3_5_4B, "<|im_start|>assistant\n<think>\n\n</think>\n\n"), (GLIMMER, "<|start|>assistant")],
)
def test_the_prompt_is_the_general_checks_in_eval_mode(profile, opening):
    tokenizer, _, _, _, prompt = _setup(profile)
    text = general_check.render_prompt(tokenizer, profile, RECORD)
    assert prompt.ids == prompt_token_ids(tokenizer, text)
    assert prompt.messages == [
        {"role": "system", "content": general_check.system_prompt(profile.reasoning_strength)},
        {"role": "user", "content": "Name three primes."},
    ]
    # The eval-mode opening: Qwen with thinking off writes its empty think block; Glimmer opens the turn.
    assert prompt.opening == opening and text.endswith(opening)


def test_a_reply_that_renders_back_becomes_a_row_with_its_reasoning_and_level():
    system, user = _setup(QWEN3_5_4B)[4].messages
    assert _row(QWEN3_5_4B, "2, 3 and 5.", QWEN_STOP) == (
        {"messages": [system, user, {"role": "assistant", "content": "2, 3 and 5.", "reasoning_content": None}]},
        None,
    )
    row, reason = _row(GLIMMER, GLIMMER_REPLY, GLIMMER_STOP)
    assert reason is None and "reasoning_effort" not in row
    assert row["messages"][0]["content"].endswith("Reasoning strength: low.")
    assert row["messages"][-1] == {"role": "assistant", "content": "2, 3 and 5.", "reasoning_content": "Small ones."}
    harmony = (
        "<|channel|>analysis<|message|>Small ones.<|end|><|start|>assistant<|channel|>final<|message|>2, 3 and 5."
    )
    row, reason = _row(GPT_OSS_20B, harmony, "<|return|>")
    assert reason is None and row["reasoning_effort"] == "low"
    assert row["messages"][-1]["reasoning_content"] == "Small ones."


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


def test_uniform_messages_give_every_message_the_same_keys_datasets_reads_as_a_struct(tmp_path):
    plain = _row(QWEN3_5_4B, "2, 3 and 5.", QWEN_STOP)[0]
    reasoned = _row(GLIMMER, GLIMMER_REPLY, GLIMMER_STOP)[0]
    # A key no message gives a value is left out; a key one message gives a value goes to every message.
    assert [list(m) for m in uniform_messages([plain])[0]["messages"]] == [["role", "content"]] * 3
    rows = uniform_messages([plain, reasoned])
    assert {tuple(m) for row in rows for m in row["messages"]} == {("role", "content", "reasoning_content")}
    assert (
        rows[1]["messages"][-1]["reasoning_content"] == "Small ones."
        and rows[0]["messages"][0]["reasoning_content"] is None
    )
    write_jsonl(tmp_path / "mixed_keys.jsonl", [plain, reasoned])
    write_jsonl(tmp_path / "uniform.jsonl", rows)
    load = lambda name: datasets.load_dataset("json", data_files=str(tmp_path / name), split="train")  # noqa: E731
    assert isinstance(load("mixed_keys.jsonl").features["messages"].feature, datasets.Json)
    assert load("uniform.jsonl").features["messages"].feature == {
        "role": datasets.Value("string"),
        "content": datasets.Value("string"),
        "reasoning_content": datasets.Value("string"),
    }


@pytest.mark.parametrize("profile", [p for p in PROFILES.values() if p.chat_template], ids=lambda p: p.hub_id)
def test_uniform_keys_leave_every_pinned_templates_render_unchanged(profile):
    tokenizer = _tokenizer()
    level = {} if profile.reasoning_effort is None else {"reasoning_effort": profile.reasoning_effort}
    prompt = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    rows = [
        {"messages": [*prompt, {"role": "assistant", "content": "A"}], **level},
        {"messages": [*prompt, {"role": "assistant", "content": "A", "reasoning_content": "R"}], **level},
    ]
    verify_renders(profile, tokenizer, rows, uniform_messages(rows))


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
