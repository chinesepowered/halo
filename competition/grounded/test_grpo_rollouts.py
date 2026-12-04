"""Rollout parsing and selection against the profiles' pinned templates, with a tokenizer built in memory:
python -m pytest competition/grounded/test_grpo_rollouts.py"""

import json
from collections import Counter

import datasets
import pytest
from grpo_rollouts import (
    TurnShape,
    answer_only,
    build_renderer,
    distinct_completions,
    merge_rollouts,
    renders_back,
    row_level,
    select_items,
    turn_opening,
    turn_shape,
)
from model_profiles import GEMMA4_26B_A4B, GLIMMER, GPT_OSS_20B, INKLING2_MINI, QWEN3_5_4B, ModelProfile
from prompts import build_messages
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

# Each template's special tokens, which a reasoning or an answer may not hold.
_SPECIALS = {
    GLIMMER.hub_id: ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"],
    GPT_OSS_20B.hub_id: ["<|start|>", "<|channel|>", "<|message|>", "<|end|>", "<|return|>", "<|call|>"],
    GEMMA4_26B_A4B.hub_id: ["<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|think|>", "<|tool_response>"],
    QWEN3_5_4B.hub_id: ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>"],
    INKLING2_MINI.hub_id: [
        "<|message_system|>",
        "<|message_user|>",
        "<|message_model|>",
        "<|content_text|>",
        "<|content_thinking|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    ],
}


def _tokenizer(profile: ModelProfile) -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.add_special_tokens({"additional_special_tokens": _SPECIALS[profile.hub_id]})
    return tokenizer


def _item(item_id: str = "x", answerable: bool = True) -> dict:
    passages = [{"pid": "D1.P1", "text": "The council approved a $412 million budget on Nov. 12."}]
    return {
        "id": item_id,
        "split": "train",
        "answerable": answerable,
        "documents": [{"doc_id": "d", "title": "Budget", "published": "2026-11-25", "passages": passages}],
        "question": "How large is the budget?",
    }


def _sampled(profile: ModelProfile, generated: str, stop: str, template_kwargs: dict | None = None) -> tuple:
    """What sample_grpo.py builds for one sample: the renderer, the item's prompt messages, the parsed completion and
    the whole turn (the prompt's opening, ``generated`` and the tail after the stop token)."""
    tokenizer = _tokenizer(profile)
    variables = profile.eval_template_kwargs if template_kwargs is None else template_kwargs
    render = build_renderer(tokenizer, profile, variables.get("reasoning_effort"))
    shape = turn_shape(render, tokenizer)
    prompt = build_messages(_item(), profile.reasoning_strength)
    opening = turn_opening(profile.render_prompt(tokenizer, _item(), template_kwargs=variables), render(prompt))
    turn = opening + generated + shape.tail(stop)
    return render, prompt, shape.completion(turn), turn


def _glimmer(generated: str) -> list[dict] | None:
    return _sampled(GLIMMER, generated, "<|eot|>")[2]


@pytest.mark.parametrize(
    "generated",
    [
        " to=user<|message|>The budget is $412 million [D1.P1].",
        " to=self<|message|>Find the figure.\n\nD1.P1 has it.<|eom|><|start|>assistant to=user<|message|> It is $412 million [D1.P1]. ",
        " to=user<|message|>",
    ],
)
def test_parsed_glimmer_completions_render_back_to_the_sampled_text(generated):
    render, prompt, completion, turn = _sampled(GLIMMER, generated, "<|eot|>")
    assert completion is not None
    assert turn == "<|start|>assistant" + generated + "<|eot|>"
    assert renders_back(render, prompt, completion, turn)


def test_reasoning_goes_to_reasoning_content_and_the_answer_stays_verbatim():
    generated = " to=self<|message|>think<|eom|><|start|>assistant to=user<|message|> A [D1.P1]. "
    assert _glimmer(generated) == [{"role": "assistant", "content": " A [D1.P1]. ", "reasoning_content": "think"}]


def test_rows_load_with_one_message_type_whether_or_not_a_reply_reasons(tmp_path):
    reasoned = _glimmer(" to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>A [D1.P1].")
    plain = _glimmer(" to=user<|message|>B [D1.P1].")
    assert plain[0]["reasoning_content"] is None
    path = tmp_path / "rows.jsonl"
    row = {"prompt": build_messages(_item()), "completions": [reasoned, plain], "rewards": [1.0, 0.0]}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    loaded = datasets.load_dataset("json", data_files=str(path), split="train", cache_dir=str(tmp_path / "cache"))
    message = loaded.features["completions"].feature.feature
    assert set(message) == {"role", "content", "reasoning_content"}
    assert loaded[0]["completions"][1] == plain


@pytest.mark.parametrize(
    "generated",
    [
        " to=self<|message|>out of budget",
        " to=self<|message|><|eom|><|start|>assistant to=user<|message|>A [D1.P1].",
        " to=search<|message|><atem:function_calls>",
        " to=user<|message|>A [D1.P1].<|eom|><|start|>assistant to=user<|message|>B [D1.P1].",
        " to=self<|message|>a<|eom|><|start|>assistant to=self<|message|>b<|eom|><|start|>assistant to=user<|message|>C",
    ],
)
def test_other_shapes_are_refused(generated):
    assert _glimmer(generated) is None


def test_a_reply_that_renders_differently_is_caught():
    render, prompt, completion, _ = _sampled(GLIMMER, " to=user<|message|>A [D1.P1].", "<|eot|>")
    assert not renders_back(render, prompt, completion, "<|start|>assistant to=user<|message|>A  [D1.P1].<|eot|>")


@pytest.mark.parametrize(
    ("profile", "generated", "stop", "template_kwargs", "reasoning"),
    [
        (
            GPT_OSS_20B,
            "<|channel|>analysis<|message|>Find D1.P1.<|end|><|start|>assistant<|channel|>final<|message|>It is $412 "
            "million [D1.P1].",
            "<|return|>",
            None,
            "Find D1.P1.",
        ),
        # Gemma 4 closes its thought channel with no newline before <channel|>.
        (
            GEMMA4_26B_A4B,
            "<|channel>thought\nFind D1.P1.<channel|>It is $412 million [D1.P1].",
            "<turn|>",
            None,
            "Find D1.P1.",
        ),
        # The prompt opened the model's message, so the reply starts on its thinking.
        (
            INKLING2_MINI,
            "<|content_thinking|>Find D1.P1.<|end_message|><|message_model|><|content_text|>It is $412 million "
            "[D1.P1].<|end_message|>",
            "<|content_model_end_sampling|>",
            None,
            "Find D1.P1.",
        ),
        # Thinking off, the profile's pinned render: the prompt closed an empty block, so the reply is all answer.
        (QWEN3_5_4B, "It is $412 million [D1.P1].", "<|im_end|>", None, None),
        # Thinking on at low, as self-distillation samples a thinking model: the prompt opened the block.
        (
            QWEN3_5_4B,
            "Find D1.P1.\n</think>\n\nIt is $412 million [D1.P1].",
            "<|im_end|>",
            {"reasoning_effort": "low"},
            "Find D1.P1.",
        ),
    ],
    ids=["gpt-oss", "gemma4", "inkling2", "qwen3.5-off", "qwen3.5-on-low"],
)
def test_each_profile_reads_its_own_turn_and_renders_it_back(profile, generated, stop, template_kwargs, reasoning):
    render, prompt, completion, turn = _sampled(profile, generated, stop, template_kwargs)
    assert completion == [
        {"role": "assistant", "content": "It is $412 million [D1.P1].", "reasoning_content": reasoning}
    ]
    assert renders_back(render, prompt, completion, turn)


# Gemma 4's own replies with thinking on at low, verbatim from the base's runs (seed 0): grounded eval item
# eval-r2-0084-q2 (run partner-base-gemma4), and GSM8K item 0217 of the general check (run gemma4-general), whose
# reasoning ends in a newline before <channel|>.
GEMMA_REPLIES = (
    '<|channel>thought\nThe user is asking for the end date of the "Hello Again" exhibition at the UC Irvine Langson '
    "Orange County Museum of Art.\n\n    *   D1.P7 says: “'Hello Again' is on view now through April 11, 2027 at the UC "
    'Irvine Langson Orange County Museum of Art, 3333 Avenue of the Arts, Costa Mesa."\n\n"Hello Again" is on view '
    'through April 11, 2027 [D1.P7].<channel|>The "Hello Again" exhibition is on view through April 11, 2027 [D1.P7].',
    "<|channel>thought\n*   Number of roses = 4\n    *   Number of dahlias = roses + 7\n    *   Total flowers = roses + "
    "dahlias\n\n    *   Roses = 4\n    *   Dahlias = 4 + 7 = 11\n    *   Total flowers = 4 + 11 = 15\n\n    *   Roses: 4\n"
    "    *   Dahlias: 7 + 4 = 11\n    *   Total: 4 + 11 = 15\n<channel|>To find the total number of flowers in the vase, "
    "follow these steps:\n\n1.  **Identify the number of roses:** There are 4 roses.\n2.  **Calculate the number of "
    "dahlias:** There are 7 more dahlias than roses. So, $4 + 7 = 11$ dahlias.\n3.  **Calculate the total number of "
    "flowers:** Add the roses and the dahlias together. $4 + 11 = 15$.\n\nAnswer: 15",
)


@pytest.mark.parametrize("generated", GEMMA_REPLIES, ids=["grounded", "reasoning-ends-in-newline"])
def test_gemmas_own_replies_render_back_with_their_reasoning(generated):
    render, prompt, completion, turn = _sampled(GEMMA4_26B_A4B, generated, "<turn|>")
    reasoning, _, answer = generated.removeprefix("<|channel>thought\n").partition("<channel|>")
    assert completion == [{"role": "assistant", "content": answer, "reasoning_content": reasoning}]
    assert renders_back(render, prompt, completion, turn)


def test_an_empty_thought_channel_is_no_turn_gemmas_template_writes():
    # The template writes no channel for a turn without reasoning, so a reply opening with an empty one is refused.
    assert _sampled(GEMMA4_26B_A4B, "<|channel>thought\n<channel|>It is $412 million [D1.P1].", "<turn|>")[2] is None


def test_an_answer_only_sample_keeps_its_answer_alone():
    profile, generated = GEMMA4_26B_A4B, "<|channel>thought\nFind D1.P1.<channel|>It is $412 million [D1.P1]."
    tokenizer = _tokenizer(profile)
    render = build_renderer(tokenizer, profile, profile.eval_template_kwargs.get("reasoning_effort"))
    shape = turn_shape(render, tokenizer)
    prompt = build_messages(_item(), profile.reasoning_strength)
    prompt_text = profile.render_prompt(tokenizer, _item(), template_kwargs=profile.eval_template_kwargs)
    opening, tail = turn_opening(prompt_text, render(prompt)), shape.tail("<turn|>")
    completion, turn = answer_only(shape, profile, prompt_text, opening, generated, tail)
    assert completion == [{"role": "assistant", "content": "It is $412 million [D1.P1].", "reasoning_content": None}]
    assert turn == opening + "It is $412 million [D1.P1]." + tail
    assert renders_back(render, prompt, completion, turn)
    # A thought channel that never closes holds no answer; an answer holding a special token is refused.
    assert answer_only(shape, profile, prompt_text, opening, "<|channel>thought\nFind D1.P1.", tail) is None
    assert answer_only(shape, profile, prompt_text, opening, "It is <|turn> $412 million.", tail) is None


def test_a_turn_ending_on_another_stop_or_holding_a_tool_call_is_refused():
    shape = turn_shape(build_renderer(_tokenizer(GPT_OSS_20B), GPT_OSS_20B, "low"), _tokenizer(GPT_OSS_20B))
    assert shape.tail("<|call|>") is None
    call = "<|start|>assistant<|channel|>analysis<|message|>x<|end|><|start|>assistant to=functions.f<|channel|>"
    assert shape.completion(call + "commentary json<|message|>{}<|call|>") is None


def test_the_tail_starts_at_the_stop_token_inside_the_closer():
    # Inkling 2 writes its message's end itself and stops on the turn's end, which the template appends.
    shape = TurnShape(None, None, "<|end_message|><|content_model_end_sampling|>", None)
    assert shape.tail("<|content_model_end_sampling|>") == "<|content_model_end_sampling|>"
    assert shape.tail("<|eot|>") is None


def test_a_template_that_writes_no_reasoning_has_no_reasoned_shape():
    def render(messages: list[dict]) -> str:
        return "".join(f"[{m['role']}]{m['content']}" + ("</s>" if m["role"] == "assistant" else "") for m in messages)

    shape = turn_shape(render, _tokenizer(GLIMMER))
    assert shape.reasoned is None and shape.closer == "</s>"
    assert shape.completion("[assistant]A [D1.P1].</s>")[0]["content"] == "A [D1.P1]."


def test_the_opening_is_what_the_eval_prompt_adds_to_the_training_render():
    assert turn_opening("prompt<|start|>assistant", "prompt") == "<|start|>assistant"
    with pytest.raises(ValueError, match="does not start with the training render"):
        turn_opening("other<|start|>assistant", "prompt")


def test_a_rollout_row_hands_its_template_level_to_the_training_row():
    assert row_level({"item_id": "x"}) == {}
    assert row_level({"item_id": "x", "reasoning_effort": "low"}) == {"reasoning_effort": "low"}


def test_distinct_completions_count_repeats_in_first_drawn_order():
    a, b = [{"role": "assistant", "content": "A"}], [{"role": "assistant", "content": "B"}]
    assert distinct_completions([a, b, a, a]) == ([a, b], [3, 1])


def test_runs_of_one_model_pool_each_items_samples_in_first_drawn_order():
    a, b, c = ([{"role": "assistant", "content": text}] for text in "ABC")
    prompt = [{"role": "user", "content": "q"}]
    first = [{"item_id": "x", "prompt": prompt, "completions": [a, b], "counts": [2, 1], "reasoning_effort": "low"}]
    second = [
        {"item_id": "x", "prompt": prompt, "completions": [c, a], "counts": [1, 3], "reasoning_effort": "low"},
        {"item_id": "y", "prompt": prompt, "completions": [b], "counts": [4], "reasoning_effort": "low"},
    ]
    merged = merge_rollouts([first, second])
    assert [row["item_id"] for row in merged] == ["x", "y"]
    assert merged[0]["completions"] == [a, b, c] and merged[0]["counts"] == [5, 1, 1]
    assert merged[0]["reasoning_effort"] == "low" and merged[1]["counts"] == [4]
    assert first[0]["completions"] == [a, b] and first[0]["counts"] == [2, 1]
    assert merge_rollouts([first]) == first
    for other in ({"reasoning_effort": "medium"}, {"prompt": [{"role": "user", "content": "other"}]}):
        with pytest.raises(ValueError, match="item x: the runs rendered its prompt differently"):
            merge_rollouts([first, [{**second[0], **other}]])


def test_selection_keeps_the_pool_share_of_unanswerable_items_and_skips_exclusions():
    items = [_item(f"a{n}") for n in range(30)] + [_item(f"u{n}", answerable=False) for n in range(10)]
    chosen = select_items(items, 20, seed=1, exclude=frozenset({"a0", "u0"}))
    assert len(chosen) == 20 and len({item["id"] for item in chosen}) == 20
    assert Counter(item["answerable"] for item in chosen) == {True: 15, False: 5}
    assert not {"a0", "u0"} & {item["id"] for item in chosen}
    assert chosen == select_items(items, 20, seed=1, exclude=frozenset({"a0", "u0"}))
    with pytest.raises(ValueError, match="only 38 remain"):
        select_items(items, 39, seed=1, exclude=frozenset({"a0", "u0"}))
    with pytest.raises(ValueError, match="train items only"):
        select_items([*items, {**_item("e0"), "split": "eval"}], 5, seed=1)
    assert len(select_items([*items, {**_item("h0"), "split": "hard_train"}], 5, seed=1)) == 5
