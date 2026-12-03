"""The rendered prompt shared by SFT and eval: python -m pytest competition/grounded/test_prompts.py"""

import hashlib

import pytest
from prompts import ABSTENTION, build_messages, passage_id, render_documents, system_prompt


def _documents() -> list[dict]:
    return [
        {
            "doc_id": "doc_a",
            "title": "Council adopts budget",
            "published": "2026-11-25",
            "passages": [{"pid": passage_id(1, m), "text": f"first doc passage {m}"} for m in (1, 2)],
        },
        {
            "doc_id": "doc_b",
            "title": "Library expands hours",
            "published": "2026-11-28",
            "passages": [{"pid": passage_id(2, 1), "text": "second doc passage 1"}],
        },
    ]


def test_messages_are_the_pinned_system_prompt_then_documents_and_question():
    messages = build_messages({"documents": _documents(), "question": "When does the budget start?"})
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == system_prompt()
    assert messages[0]["content"].endswith("\n\nReasoning strength: low.")
    assert ABSTENTION in messages[0]["content"]
    user = messages[1]["content"]
    assert user.startswith("Document D1: Council adopts budget\nPublished: 2026-11-25\n\n[D1.P1] first doc passage 1")
    assert "[D1.P2] first doc passage 2\n\nDocument D2: Library expands hours" in user
    assert user.endswith("[D2.P1] second doc passage 1\n\nQuestion: When does the budget start?")


def test_reasoning_strength_is_stated_once_in_the_system_prompt():
    assert system_prompt("high").endswith("Reasoning strength: high.")
    assert system_prompt().count("Reasoning strength") == 1


def test_glimmer_system_prompt_is_pinned_byte_for_byte():
    # Every Glimmer row, eval prompt and rollout renders this text; a change re-renders all of them.
    assert hashlib.sha256(system_prompt().encode()).hexdigest() == (
        "2118f405b4f1879f76663262c2ec60461c2c0a6d1313bf7fc59ef2a9c357be8d"
    )


def test_no_reasoning_strength_leaves_the_rules_alone():
    rules = system_prompt(None)
    assert "Reasoning strength" not in rules
    assert system_prompt("low") == f"{rules}\n\nReasoning strength: low."
    item = {"documents": _documents(), "question": "q"}
    assert build_messages(item, None)[0]["content"] == rules
    assert build_messages(item, None)[1] == build_messages(item)[1]


def test_render_refuses_a_stored_pid_that_is_not_its_position():
    documents = _documents()
    documents[1]["passages"][0]["pid"] = "D1.P3"
    with pytest.raises(ValueError, match="sits at position D2.P1"):
        render_documents(documents)
