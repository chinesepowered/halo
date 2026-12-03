"""Train/held-out overlap audit: python -m pytest competition/grounded/test_check_overlap.py"""

import json
import sys

import check_overlap
import pytest


def _item(item_id: str, question: str, doc_id: str, text: str) -> dict:
    passages = [{"pid": "D1.P1", "text": text}]
    return {
        "id": item_id,
        "question": question,
        "documents": [
            {"doc_id": doc_id, "url": f"https://example.com/{doc_id}", "title": doc_id, "passages": passages}
        ],
    }


TRAIN = [
    _item("t1", "How many measles cases were reported in the United States in 2026?", "a", "Measles rose in Texas."),
    _item("t2", "Which company opened the new chip plant in Ohio?", "b", "A plant opened near Columbus."),
    _item("t3", "What did the council vote on in March?", "c", "The council voted on parking rules."),
]
HELD = [
    _item("e1", "How many measles cases were reported in the United States overall in 2026?", "x", "A new count."),
    _item("e2", "When does the comment period on the river permit close?", "y", "Comments close in May."),
    _item("e3", "What did the council vote on in March?", "z", "Another council and vote."),
]


def test_a_reworded_question_is_similar_and_an_unrelated_one_is_not():
    pairs = check_overlap.similar_questions(TRAIN, HELD, threshold=0.6)

    assert [(pair["train"], pair["heldout"]) for pair in pairs] == [("t3", "e3"), ("t1", "e1")]
    assert pairs[0]["cosine"] == 1.0 and 0.6 <= pairs[1]["cosine"] < 1.0


def test_the_report_fails_on_similar_questions_and_lists_their_train_items(monkeypatch, tmp_path):
    files = {}
    for name, items in (("train", TRAIN), ("held", HELD)):
        files[name] = tmp_path / f"{name}.jsonl"
        files[name].write_text("".join(json.dumps(item) + "\n" for item in items), encoding="utf-8")
    out, similar = tmp_path / "report.json", tmp_path / "similar.jsonl"
    argv = ["check_overlap.py", "--train", str(files["train"]), "--heldout", str(files["held"]), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", [*argv, "--similar-out", str(similar)])

    with pytest.raises(SystemExit) as exit_info:
        check_overlap.main()

    assert exit_info.value.code == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["repeated_questions"] == ["What did the council vote on in March?"]
    assert {pair["train"] for pair in report["similar_questions"]} == {"t1", "t3"}
    assert [json.loads(line)["id"] for line in similar.read_text(encoding="utf-8").splitlines()] == ["t1", "t3"]


def test_items_without_questions_compare_nothing():
    bundles = [{key: value for key, value in item.items() if key != "question"} for item in TRAIN]
    assert check_overlap.similar_questions(bundles, HELD, threshold=0.0) == []
