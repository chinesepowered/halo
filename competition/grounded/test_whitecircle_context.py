"""The compact context White Circle's judge reads: python -m pytest competition/grounded/test_whitecircle_context.py"""

import pytest
from prompts import ABSTENTION, build_messages, passage_id
from whitecircle_context import (
    COMPACT_SYSTEM,
    QUESTION_MARK,
    RELATED_CHARS,
    RELATED_PASSAGES,
    compact_prompt,
    context_passage_ids,
    related_order,
    split_prompt,
)

TEXTS = [
    [
        "The council met on Tuesday evening.",
        "The council approved a $412 million budget for 2027.",
        "Weather was cold.",
        "Parks reopen in May.",
    ],
    ["The library hired 14 new staff.", "Library hours extend to 9 p.m.", "A bake sale raised $3,000."],
]


def _item(
    texts: list[list[str]] = TEXTS, question: str = "How large is the 2027 budget the council approved?"
) -> dict:
    documents = [
        {
            "title": f"Story {k}",
            "published": "2026-11-25" if k == 1 else None,
            "passages": [{"pid": passage_id(k, m), "text": text} for m, text in enumerate(passages, start=1)],
        }
        for k, passages in enumerate(texts, start=1)
    ]
    return {"documents": documents, "question": question}


def test_a_rendered_prompt_parses_back_into_its_documents_and_question():
    item = _item()
    documents, question = split_prompt(build_messages(item)[1]["content"])
    assert question == item["question"]
    assert [[p["text"] for p in d["passages"]] for d in documents] == TEXTS
    assert [d["published"] for d in documents] == ["2026-11-25", ""]


@pytest.mark.parametrize(
    "content",
    ["No question here.", "Document D2: t\n\n[D2.P1] a" + QUESTION_MARK + "q", "Free text" + QUESTION_MARK + "q"],
)
def test_a_message_that_does_not_render_back_is_refused(content):
    assert split_prompt(content) is None


def test_the_passage_sharing_the_questions_words_ranks_first():
    order = related_order("How large is the 2027 budget?", [t for passages in TEXTS for t in passages])
    assert order[0] == 1


def test_an_answer_shows_only_the_passages_it_cites_that_exist():
    item = _item()
    documents, question = split_prompt(build_messages(item)[1]["content"])
    assert context_passage_ids(documents, question, "It is $412 million [D1.P2][D9.P9].") == ["D1.P2"]


def test_an_abstention_or_an_uncited_reply_adds_the_most_related_passages():
    item = _item()
    documents, question = split_prompt(build_messages(item)[1]["content"])
    shown = context_passage_ids(documents, question, f"{ABSTENTION} They cover the library [D2.P1].")
    assert "D2.P1" in shown and "D1.P2" in shown and len(shown) == 1 + RELATED_PASSAGES
    uncited = context_passage_ids(documents, question, "It is $412 million [D3.P1].")
    assert "D1.P2" in uncited and len(uncited) == RELATED_PASSAGES


def test_related_passages_stop_at_the_budget_but_the_first_always_comes():
    long = "budget " * (RELATED_CHARS // 7 + 1)
    item = _item([[long, long, "budget news"]], question="What budget?")
    documents, question = split_prompt(build_messages(item)[1]["content"])
    assert len(context_passage_ids(documents, question, ABSTENTION)) == 1


def test_the_compact_prompt_holds_the_question_and_the_shown_passages_under_their_titles():
    item = _item()
    system, user = build_messages(item)
    compact = compact_prompt([system, user], "It is $412 million [D1.P2].")
    assert compact[0] == {"role": "system", "content": COMPACT_SYSTEM}
    text = compact[1]["content"]
    assert text == f"Document D1: Story 1\n\n[D1.P2] {TEXTS[0][1]}{QUESTION_MARK}{item['question']}"
    assert compact_prompt([{"role": "user", "content": "Reply with the single word: ready"}], "ready") is None
