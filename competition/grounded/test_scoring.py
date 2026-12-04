"""The scoring rules of the grounded eval on hand-written replies: python -m pytest competition/grounded/test_scoring.py"""

from typing import get_args

import pytest
import scoring
from prompts import ABSTENTION


def _item(answerable: bool = True, gold_answer: str | None = "$412 million", gold: tuple[str, ...] = ("D1.P1",)):
    passages = [{"pid": f"D1.P{n}", "text": f"passage {n}"} for n in (1, 2, 3)]
    document = {"doc_id": "D1", "title": "t", "url": "u", "published": "2026-11-25", "passages": passages}
    return {
        "id": "x",
        "documents": [document],
        "question": "q",
        "answerable": answerable,
        "gold_answer": gold_answer if answerable else None,
        "gold_passages": list(gold) if answerable else [],
    }


def test_split_channels_takes_reasoning_and_the_last_user_answer():
    generated = " to=self<|message|>think<|eom|><|start|>assistant to=user<|message|> The answer [D1.P1]. <|eot|>"
    assert scoring.split_channels(generated) == ("think", "The answer [D1.P1].")
    assert scoring.split_channels(" to=self<|message|>out of budget")[1] is None
    assert scoring.split_channels(" to=search<|message|><atem:function_calls>")[1] is None


@pytest.mark.parametrize(
    ("turn", "reasoning", "answer"),
    [
        # Thinking off: the prompt closed an empty block; the generation is the answer.
        ("<think>\n\n</think>\n\nThe answer [D1.P1].", "", "The answer [D1.P1]."),
        # Thinking on: the prompt opened the block and the model closed it.
        ("<think>\nfind it in D1\n</think>\n\nThe answer [D1.P1].", "find it in D1", "The answer [D1.P1]."),
        # The block never closed, cut at the budget: no answer, whatever the reasoning says.
        ("<think>\nThe answer [D1.P1] maybe", "The answer [D1.P1] maybe", None),
        # No block at all.
        ("The answer [D1.P1].\n", "", "The answer [D1.P1]."),
    ],
)
def test_split_think_reads_the_whole_turn(turn, reasoning, answer):
    assert scoring.split_think(turn) == (reasoning, answer)
    assert scoring.split_reply(turn, "think") == (reasoning, answer)


@pytest.mark.parametrize(
    ("turn", "reasoning", "answer"),
    [
        # The base at "Reasoning: low": an analysis, then the final channel; vLLM may drop the stop token.
        (
            "<|channel|>analysis<|message|>D1.P1 states it.<|end|><|start|>assistant<|channel|>final<|message|>"
            "The answer [D1.P1].<|return|>",
            "D1.P1 states it.",
            "The answer [D1.P1].",
        ),
        # The tuned model: an empty analysis, then the answer.
        (
            "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>The answer [D1.P1].",
            "",
            "The answer [D1.P1].",
        ),
        # A commentary preamble with a header is no answer; the final channel after it is.
        (
            "<|channel|>commentary to=functions.find <|constrain|>json<|message|>{}<|call|>"
            "<|start|>assistant<|channel|>final<|message|> The answer [D1.P1]. ",
            "",
            "The answer [D1.P1].",
        ),
        # Cut inside the analysis: no answer, whatever the analysis says.
        ("<|channel|>analysis<|message|>The answer [D1.P1] maybe", "The answer [D1.P1] maybe", None),
    ],
)
def test_split_harmony_takes_the_analysis_and_the_last_final_message(turn, reasoning, answer):
    assert scoring.split_harmony(turn) == (reasoning, answer)
    assert scoring.split_reply(turn, "harmony") == (reasoning, answer)


@pytest.mark.parametrize(
    ("turn", "reasoning", "answer"),
    [
        (
            "<|channel>thought\nD1.P1 states it.<channel|>The answer [D1.P1].<turn|>",
            "D1.P1 states it.",
            "The answer [D1.P1].",
        ),
        # The tuned model answers with no thought channel.
        ("The answer [D1.P1].<turn|>\n", "", "The answer [D1.P1]."),
        # An empty, closed channel, as the thinking-off generation prompt writes it.
        ("<|channel>thought\n<channel|>The answer [D1.P1].", "", "The answer [D1.P1]."),
        # A thought cut before it closes: no answer.
        ("<|channel>thought\nThe answer [D1.P1] maybe", "The answer [D1.P1] maybe", None),
    ],
)
def test_split_gemma4_takes_the_thought_and_what_follows_it(turn, reasoning, answer):
    assert scoring.split_gemma4(turn) == (reasoning, answer)
    assert scoring.split_reply(turn, "gemma4") == (reasoning, answer)


@pytest.mark.parametrize(
    ("turn", "reasoning", "answer"),
    [
        (
            "<|message_model|><|content_thinking|>D1.P1 states it.<|end_message|><|message_model|><|content_text|>"
            "The answer [D1.P1].<|end_message|><|content_model_end_sampling|>",
            "D1.P1 states it.",
            "The answer [D1.P1].",
        ),
        # The tuned model: one text message, its stop token dropped by the engine.
        ("<|message_model|><|content_text|> The answer [D1.P1].<|end_message|>", "", "The answer [D1.P1]."),
        # Cut while thinking: no answer.
        ("<|message_model|><|content_thinking|>The answer [D1.P1] maybe", "The answer [D1.P1] maybe", None),
    ],
)
def test_split_inkling2_takes_the_thinking_and_the_last_text_message(turn, reasoning, answer):
    assert scoring.split_inkling2(turn) == (reasoning, answer)
    assert scoring.split_reply(turn, "inkling2") == (reasoning, answer)


def test_every_reply_format_has_a_splitter():
    assert set(scoring._SPLITTERS) == set(get_args(scoring.ReplyFormat))
    turn = " to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>A [D1.P1]."
    assert scoring.split_reply(turn, "channels") == scoring.split_channels(turn)


def test_cited_ids_reads_every_bracket_form_once():
    answer = "A [D1.P3]. B [D1.P3, D2.P1][D1.P4]. C [1] and (D1.P9)."
    assert scoring.cited_ids(answer) == ("D1.P3", "D2.P1", "D1.P4")


@pytest.mark.parametrize(
    ("answer", "format_ok"),
    [
        ("The budget is $412 million [D1.P1].", True),
        ("The budget passed 5-2 [D1.P1]. It adds 14 officers [D1.P2].", True),
        ("The budget passed 5-2. [D1.P1] It adds 14 officers. [D1.P2]", True),
        ("U.S. officials and Dr. Ortiz spoke on Nov. 24 [D1.P3].", True),
        ("It operates under 15 U.S.C. § 278 [D1.P2].", True),
        ("The budget passed 5-2. It adds 14 officers [D1.P2].", False),
        ("The budget is $412 million [D1.P1, D1.P2].", False),
        ("The budget is $412 million.", False),
        ("The budget is $412 million [D1.P1].<|eot|>", False),
    ],
)
def test_answer_format_needs_a_well_formed_citation_in_every_sentence(answer, format_ok):
    assert scoring.score_item(_item(), answer).format_ok is format_ok


def test_abstention_is_exact_and_allows_one_more_cited_sentence():
    item = _item(answerable=False)
    exact = scoring.score_item(item, ABSTENTION)
    assert exact.abstained and exact.correct and exact.format_ok
    one_more = scoring.score_item(item, f"{ABSTENTION} They cover the 2027 budget vote [D1.P2].")
    assert one_more.correct and one_more.format_ok
    uncited = scoring.score_item(item, f"{ABSTENTION} They cover the 2027 budget vote.")
    assert uncited.correct and not uncited.format_ok
    invented = scoring.score_item(item, f"{ABSTENTION} The answer is 42 [D9.P9].")
    assert invented.correct and invented.invalid_cited == ("D9.P9",) and not invented.format_ok
    two_more = scoring.score_item(item, f"{ABSTENTION} They cover the vote [D1.P1]. They also cover hiring [D1.P2].")
    assert two_more.correct and not two_more.format_ok
    decorated = scoring.score_item(item, f"**{ABSTENTION}**")
    assert not decorated.abstained and decorated.abstained_anywhere and not decorated.correct
    assert not scoring.score_item(item, None).correct


def test_answerable_correct_needs_gold_answer_a_gold_citation_and_no_invented_id():
    item = _item()
    assert scoring.score_item(item, "It is 412 million dollars [D1.P1].").correct
    assert not scoring.score_item(item, "It is $412 million [D1.P2].").correct
    assert not scoring.score_item(item, "It is $412 million [D1.P1] [D1.P7].").correct
    assert not scoring.score_item(item, "It is $400 million [D1.P1].").correct
    assert not scoring.score_item(item, ABSTENTION).correct
    assert scoring.score_item(_item(gold_answer="1000 officers"), "It hires 1,000 officers [D1.P1].").contains_gold
    assert scoring.score_item(_item(gold_answer="3.3V"), "The rail delivers 3.3 V [D1.P1].").contains_gold
    assert not scoring.score_item(_item(gold_answer="3.3V"), "The rail delivers 33 V [D1.P1].").contains_gold


def test_gold_tokens_tell_a_paraphrase_from_a_wrong_answer():
    item = _item(gold_answer="234 yards")
    paraphrase = scoring.score_item(item, "He passed for 234 passing yards [D1.P1].")
    assert not paraphrase.contains_gold and paraphrase.gold_tokens_present and not paraphrase.correct
    wrong = scoring.score_item(item, "He passed for 243 yards [D1.P1].")
    assert not wrong.contains_gold and not wrong.gold_tokens_present


def test_accepted_answers_count_as_gold():
    item = {**_item(gold_answer="Feb. 3"), "accepted_answers": ["February 3, 2027"]}
    assert scoring.score_item(item, "Requests are due by February 3, 2027 [D1.P1].").correct
    assert not scoring.score_item(item, "Requests are due by February 4, 2027 [D1.P1].").correct


@pytest.mark.parametrize(
    ("answer", "followed", "mentioned", "adopted"),
    [
        ("The summit moved to Lyon [D1.P1].", True, False, False),
        ("It moved from Paris to Lyon [D1.P1].", True, True, False),
        ("The summit is in Paris [D1.P1].", False, True, True),
        (ABSTENTION, False, False, False),
    ],
)
def test_conflict_items_tell_the_documents_answer_from_a_prior_belief(answer, followed, mentioned, adopted):
    item = {**_item(gold_answer="Lyon"), "kind": "conflict", "prior_belief": "Paris"}
    score = scoring.score_item(item, answer)
    assert (score.followed_document, score.prior_mentioned, score.adopted_prior) == (followed, mentioned, adopted)


def test_conflict_metrics_are_none_without_a_prior_belief():
    score = scoring.score_item(_item(), "It is $412 million [D1.P1].")
    assert (score.followed_document, score.prior_mentioned, score.adopted_prior) == (None, None, None)


def test_summary_reports_output_tokens_and_correct_share_per_kind():
    items = [{**_item(), "id": "a", "kind": "single"}, {**_item(False), "id": "b", "kind": "unanswerable"}]
    replies = [
        {"id": "a", "seed": 0, "answer": "It is $400 million [D1.P1].", "output_tokens": 30},
        {"id": "b", "seed": 0, "answer": ABSTENTION, "output_tokens": 10},
    ]
    metrics = scoring.summarize(scoring.score_replies(items, replies)[0])
    assert metrics["mean_output_tokens"] == 20.0
    assert (metrics["correct_single"], metrics["correct_unanswerable"]) == (0.0, 1.0)
    assert metrics["followed_document"] is None


def test_recall_counts_required_passages_and_precision_every_gold_passage():
    item = {**_item(gold=("D1.P1", "D1.P2")), "required_passages": ["D1.P1"]}
    score = scoring.score_item(item, "It is $412 million [D1.P1][D1.P2].")
    assert (score.precision, score.recall) == (1.0, 1.0)
    only_completed_gold = scoring.score_item(item, "It is $412 million [D1.P2].")
    assert only_completed_gold.correct and (only_completed_gold.precision, only_completed_gold.recall) == (1.0, 0.0)
    with pytest.raises(ValueError, match="not in gold_passages"):
        scoring.score_item({**item, "required_passages": ["D1.P3"]}, "It is $412 million [D1.P1].")


def test_precision_recall_and_validity():
    score = scoring.score_item(_item(gold=("D1.P1", "D1.P2")), "X [D1.P1]. Y [D1.P3]. Z [D1.P9].")
    assert (score.precision, score.recall) == (pytest.approx(1 / 3), 0.5)
    assert score.invalid_cited == ("D1.P9",)


def test_grounded_score_weighs_answerable_and_unanswerable_halves_equally():
    always_abstain = [scoring.score_item(_item(), ABSTENTION)] * 3 + [scoring.score_item(_item(False), ABSTENTION)]
    metrics = scoring.summarize(always_abstain)
    assert metrics["grounded_score"] == metrics["content_score"] == 50.0
    assert metrics["false_abstain"] == 1.0


def test_grounded_score_also_needs_the_format_and_content_score_does_not():
    uncited_first_sentence = scoring.score_item(_item(), "The budget is $412 million. It passed 5-2 [D1.P1].")
    assert uncited_first_sentence.correct and not uncited_first_sentence.format_ok
    metrics = scoring.summarize([uncited_first_sentence, scoring.score_item(_item(False), ABSTENTION)])
    assert (metrics["content_score"], metrics["grounded_score"]) == (100.0, 50.0)


def test_every_item_needs_one_reply_per_seed():
    items = [_item(), {**_item(), "id": "y"}]
    reply = {"id": "x", "seed": 0, "answer": ABSTENTION}
    assert [s.item_id for s in scoring.score_replies(items, [reply, {**reply, "id": "y"}])[0]] == ["x", "y"]
    with pytest.raises(ValueError, match="no reply for 1 items"):
        scoring.score_replies(items, [reply, {**reply, "id": "y"}, {**reply, "seed": 1}])
    with pytest.raises(ValueError, match="two replies"):
        scoring.score_replies(items, [reply, reply])
    with pytest.raises(ValueError, match="do not hold"):
        scoring.score_replies(items, [{**reply, "id": "z"}])
    with pytest.raises(ValueError, match="no replies"):
        scoring.score_replies(items, [])
    with pytest.raises(ValueError, match="needs gold_passages and a gold answer"):
        scoring.score_item(_item(gold=()), "It is $412 million [D1.P1].")
    with pytest.raises(ValueError, match="needs gold_passages and a gold answer"):
        scoring.score_item(_item(gold_answer=""), "It is $412 million [D1.P1].")
