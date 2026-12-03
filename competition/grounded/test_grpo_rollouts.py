"""Rollout parsing and selection against the pinned Glimmer template: python -m pytest competition/grounded/test_grpo_rollouts.py"""

import json
from collections import Counter
from pathlib import Path

import datasets
import pytest
from grpo_rollouts import completion_messages, distinct_completions, renders_back, select_items
from prompts import build_messages
from transformers.utils.chat_template_utils import render_jinja_template

TEMPLATE = (
    Path(__file__).resolve().parents[2] / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
).read_text(encoding="utf-8")


def _render(messages: list[dict]) -> str:
    rendered, _ = render_jinja_template([messages], chat_template=TEMPLATE, bos_token="<|begin_of_text|>")
    return rendered[0]


def _item(item_id: str = "x", answerable: bool = True) -> dict:
    passages = [{"pid": "D1.P1", "text": "The council approved a $412 million budget on Nov. 12."}]
    return {
        "id": item_id,
        "split": "train",
        "answerable": answerable,
        "documents": [{"doc_id": "d", "title": "Budget", "published": "2026-11-25", "passages": passages}],
        "question": "How large is the budget?",
    }


@pytest.mark.parametrize(
    "generated",
    [
        " to=user<|message|>The budget is $412 million [D1.P1].",
        " to=self<|message|>Find the figure.\n\nD1.P1 has it.<|eom|><|start|>assistant to=user<|message|> It is $412 million [D1.P1]. ",
        " to=user<|message|>",
    ],
)
def test_parsed_completions_render_back_to_the_sampled_text(generated):
    completion = completion_messages(generated)
    assert completion is not None
    assert renders_back(_render, build_messages(_item()), completion, generated)


def test_reasoning_goes_to_reasoning_content_and_the_answer_stays_verbatim():
    generated = " to=self<|message|>think<|eom|><|start|>assistant to=user<|message|> A [D1.P1]. "
    assert completion_messages(generated) == [
        {"role": "assistant", "content": " A [D1.P1]. ", "reasoning_content": "think"}
    ]


def test_rows_load_with_one_message_type_whether_or_not_a_reply_reasons(tmp_path):
    reasoned = completion_messages(" to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>A [D1.P1].")
    plain = completion_messages(" to=user<|message|>B [D1.P1].")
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
    assert completion_messages(generated) is None


def test_a_reply_that_renders_differently_is_caught():
    completion = completion_messages(" to=user<|message|>A [D1.P1].")
    assert not renders_back(_render, build_messages(_item()), completion, " to=user<|message|>A  [D1.P1].")


def test_distinct_completions_count_repeats_in_first_drawn_order():
    a, b = [{"role": "assistant", "content": "A"}], [{"role": "assistant", "content": "B"}]
    assert distinct_completions([a, b, a, a]) == ([a, b], [3, 1])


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
