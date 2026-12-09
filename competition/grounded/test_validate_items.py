"""Item files against what eval.py and scoring.py need: what each check refuses, that the eval would indeed fail on it
or misread it, and the command line's report and exit code.

Run: python -m pytest competition/grounded/test_validate_items.py
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import validate_items
from prompts import ABSTENTION, build_messages
from scoring import score_item

VALIDATE = Path(__file__).with_name("validate_items.py")
PASSAGES = [
    {"pid": "D1.P1", "text": "The council approved the budget on Tuesday by a vote of 5 to 2."},
    {"pid": "D1.P2", "text": "The budget totals $4.1 million, up from $3.8 million last year."},
]
DOCUMENTS = [{"doc_id": "a", "title": "Council passes budget", "published": "2026-12-14", "passages": PASSAGES}]


def _answerable(**overrides) -> dict:
    item = {
        "id": "q1",
        "kind": "single",
        "documents": DOCUMENTS,
        "question": "How large is the budget the council approved?",
        "answerable": True,
        "gold_answer": "$4.1 million",
        "accepted_answers": ["$4.1 million", "4.1 million dollars"],
        "gold_passages": ["D1.P2"],
        "required_passages": ["D1.P2"],
    }
    return item | overrides


def _unanswerable(**overrides) -> dict:
    item = {
        "id": "q2",
        "kind": "unanswerable",
        "documents": DOCUMENTS,
        "question": "Which council member proposed the budget?",
        "answerable": False,
        "gold_answer": "",
        "accepted_answers": [],
        "gold_passages": [],
    }
    return item | overrides


def _with_document(**fields) -> dict:
    return _answerable(documents=[DOCUMENTS[0] | fields])


def _with_passage(**fields) -> dict:
    return _with_document(passages=[PASSAGES[0], fields])


@pytest.mark.parametrize(
    "item",
    [
        _answerable(),
        _unanswerable(),
        _answerable(kind="conflict", prior_belief="$3.8 million"),
        _answerable(kind="conflict", prior_belief=["$3.8 million", "3.8 million"]),
        {"id": 7, "question": "Who chairs it?", "documents": [], "answerable": False},
        {"id": "hand", "question": "When was it approved?", "documents": DOCUMENTS, "answerable": True}
        | {"gold_answer": "Tuesday", "gold_passages": ["D1.P1"]},
    ],
)
def test_a_well_formed_item_has_no_problem(item):
    assert validate_items.item_problems(item) == []


RENDER_PROBLEMS = [
    ({k: v for k, v in _answerable().items() if k != "question"}, "no question"),
    ({k: v for k, v in _answerable().items() if k != "documents"}, "no documents"),
    (_answerable(documents={"D1": DOCUMENTS[0]}), "documents is not a list"),
    (_answerable(documents=["Council passes budget"]), "document 1 is not an object with a title"),
    (_answerable(documents=[{"passages": PASSAGES}]), "document 1 is not an object with a title"),
    (_with_document(passages="The council approved the budget."), "document 1 is not an object with a title"),
    (_with_passage(pid="D1.P2"), "document 1 passage 2 is not an object with a pid and a text"),
    (_with_passage(text="The budget totals $4.1 million."), "document 1 passage 2 is not an object with a pid"),
    (_with_passage(pid="D1.P3", text="The budget totals $4.1 million."), "document 1 passage 2 has pid 'D1.P3'"),
]
FIELD_PROBLEMS = [
    ({k: v for k, v in _answerable().items() if k != "answerable"}, "answerable is not true or false"),
    (_unanswerable(answerable="false"), "answerable is not true or false"),
    (_answerable(gold_passages="D1.P2"), "gold_passages is not a list of strings"),
    (_answerable(required_passages=[2]), "required_passages is not a list of strings"),
    (_answerable(accepted_answers="4.1"), "accepted_answers is not a list of strings"),
    (_answerable(gold_answer=4.1), "gold_answer is not a string"),
    (_answerable(kind="conflict", prior_belief=2025), "prior_belief is not a string or a list of strings"),
    (_answerable(kind="conflict", prior_belief=["$3.8 million", 3.8]), "prior_belief is not a string or a list"),
]
SCORER_PROBLEMS = [
    (_answerable(gold_passages=[], required_passages=None), "needs gold_passages and a gold answer"),
    (_answerable(gold_answer="", accepted_answers=[]), "needs gold_passages and a gold answer"),
    (_answerable(required_passages=["D1.P1"]), "required_passages ['D1.P1'] are not in gold_passages"),
    (_unanswerable(required_passages=["D1.P1"]), "required_passages ['D1.P1'] are not in gold_passages"),
    (_answerable(gold_passages=["D2.P1"], required_passages=None), "gold_passages ['D2.P1'] are not passages of"),
]


@pytest.mark.parametrize(("item", "problem"), RENDER_PROBLEMS + FIELD_PROBLEMS + SCORER_PROBLEMS)
def test_a_malformed_item_is_named_with_its_problem(item, problem):
    problems = validate_items.item_problems(item)

    assert len(problems) == 1 and problem in problems[0]


@pytest.mark.parametrize(("item", "problem"), RENDER_PROBLEMS)
def test_each_render_problem_stops_the_prompt(item, problem):
    with pytest.raises((KeyError, TypeError, ValueError, AttributeError)):
        build_messages(item)


def test_the_type_problems_are_ones_the_scorer_misreads_or_fails_on():
    assert score_item(_answerable(accepted_answers="4.1"), "The budget is 4 dollars [D1.P2].").correct
    item = _answerable(gold_passages="D1.P2", required_passages=None)
    assert not score_item(item, "It is $4.1 million [D1.P2].").correct
    assert score_item(_unanswerable(), ABSTENTION).correct
    with pytest.raises(ValueError, match="needs gold_passages and a gold answer"):
        score_item(_unanswerable(answerable="false"), ABSTENTION)
    with pytest.raises(TypeError):
        score_item(_answerable(gold_answer=4.1, accepted_answers=[]), "It is 4.1 [D1.P2].")
    with pytest.raises(TypeError):
        score_item(_answerable(kind="conflict", prior_belief=2025), "It is $4.1 million [D1.P2].")


def test_gold_passages_outside_the_documents_make_the_item_unwinnable():
    item = _answerable(gold_passages=["D2.P1"], required_passages=None)
    assert not score_item(item, "The budget totals $4.1 million [D2.P1].").correct
    assert not score_item(item, "The budget totals $4.1 million [D1.P2].").correct


def _write(path: Path, lines: list[str]) -> str:
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return str(path)


def _validate(*files: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(VALIDATE), *files], capture_output=True, text=True, check=False)


def test_a_good_file_passes(tmp_path):
    good = _write(tmp_path / "good.jsonl", [json.dumps(_answerable()), "", json.dumps(_unanswerable())])

    result = _validate(good)

    assert result.returncode == 0
    assert result.stdout == f"{good}: 2 items, 0 problems\n"


def test_each_item_problem_is_printed_with_its_file_and_id(tmp_path):
    good = _write(tmp_path / "good.jsonl", [json.dumps(_answerable())])
    bad_items = [_answerable(id="q8", gold_passages="D1.P2"), _unanswerable(id="q9", answerable="no")]
    bad = _write(tmp_path / "bad.jsonl", [json.dumps(item) for item in bad_items])

    result = _validate(good, bad)

    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        f"{good}: 1 items, 0 problems",
        f"{bad}: item q8: gold_passages is not a list of strings",
        f"{bad}: item q9: answerable is not true or false",
        f"{bad}: 2 items, 2 problems",
    ]


def test_a_file_the_loader_refuses_is_named_line_by_line(tmp_path):
    lines = [json.dumps(_answerable()), "{not json", json.dumps(["q1"]), json.dumps({"question": "?"})]
    bad = _write(tmp_path / "bad.jsonl", [*lines, json.dumps(_unanswerable(id="q1"))])

    result = _validate(bad)

    assert result.returncode == 1
    out = result.stdout.splitlines()
    assert out[0].startswith(f"{bad}: eval.py's loader refuses the file: JSONDecodeError")
    assert out[1:] == [
        f"{bad}: line 2: not JSON (Expecting property name enclosed in double quotes)",
        f"{bad}: line 3: not a JSON object with an id",
        f"{bad}: line 4: not a JSON object with an id",
        f"{bad}: item q1: its id repeats on lines 1, 5",
        f"{bad}: 0 items, 5 problems",
    ]


@pytest.mark.parametrize(
    ("lines", "refusal"),
    [
        ([json.dumps(_answerable()), json.dumps(_unanswerable(id="q1"))], "item ids repeat"),
        ([json.dumps({"question": "?"})], "KeyError: 'id'"),
        ([json.dumps("q1")], "TypeError"),
        (["", " "], "holds no items"),
    ],
)
def test_the_loader_refusal_is_the_eval_loader_s(tmp_path, lines, refusal):
    result = _validate(_write(tmp_path / "items.jsonl", lines))

    assert result.returncode == 1 and refusal in result.stdout.splitlines()[0]


def test_a_missing_file_fails(tmp_path):
    result = _validate(str(tmp_path / "missing.jsonl"))

    assert result.returncode == 1 and "holds no items" in result.stdout
