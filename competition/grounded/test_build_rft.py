"""Rejection-sampled self-distillation rows: python -m pytest competition/grounded/test_build_rft.py"""

import json
import sys
from types import SimpleNamespace

import build_rft
import pytest
from prompts import ABSTENTION, build_messages
from scoring import score_item


def _item(item_id: str, kind: str, gold: tuple[str, ...] = ("D1.P1",), required: tuple[str, ...] | None = None):
    passages = [{"pid": f"D1.P{n}", "text": f"passage {n}"} for n in (1, 2, 3)]
    answerable = kind != "unanswerable"
    return {
        "id": item_id,
        "split": "train",
        "kind": kind,
        "documents": [{"doc_id": "D1", "title": "t", "url": "u", "published": "2026-11-25", "passages": passages}],
        "question": f"What about {item_id}?",
        "answerable": answerable,
        "gold_answer": "42 tons" if answerable else None,
        "gold_passages": list(gold) if answerable else [],
        "required_passages": list(required or gold) if answerable else [],
    }


def _reply(content: str, reasoning: str = "I read the passages.") -> list[dict]:
    return [{"role": "assistant", "content": content, "reasoning_content": reasoning}]


# Qualifying, by length and then draw: 2, 3, 0. Reply 1 is the shortest of all, but wrong.
COMPLETIONS = [
    _reply("It carried 42 tons [D1.P1].", reasoning="A long look at every passage before answering."),
    _reply("The documents do not answer this question.", reasoning="x"),
    _reply("It carried 42 tons [D1.P1].", reasoning="Passage 1 says it."),
    _reply("It carried 42 tons [D1.P1].", reasoning="Passage 1 says so."),  # as long as the one before it
]


def _row(item: dict, completions: list[list[dict]]) -> dict:
    return {
        "item_id": item["id"],
        "prompt": build_messages(item),
        "completions": completions,
        "counts": [1] * len(completions),
    }


def _write(path, rows) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize(
    ("kind", "content", "gold", "required", "expected"),
    [
        ("single", "It carried 42 tons [D1.P1].", ("D1.P1",), None, True),
        ("single", "It carried 42 tons [D1.P1]. More [D1.P2].", ("D1.P1",), None, False),  # a non-gold citation
        (
            "multi",
            "It carried 42 tons [D1.P1].",
            ("D1.P1", "D1.P2"),
            ("D1.P1", "D1.P2"),
            False,
        ),  # a required one missed
        ("multi", "It carried 42 tons [D1.P1]. Then [D1.P2].", ("D1.P1", "D1.P2"), None, True),
        ("single", "It carried 42 tons [D1.P1]. Also [D9.P9].", ("D1.P1",), None, False),  # an id the documents lack
        (
            "single",
            "It carried 42 tons [D1.P1]. It was late.",
            ("D1.P1",),
            None,
            False,
        ),  # a sentence without a citation
        ("unanswerable", f"{ABSTENTION} They cover the launch [D1.P2].", (), None, True),
        ("unanswerable", "It carried 42 tons [D1.P1].", (), None, False),
    ],
)
def test_a_reply_qualifies_only_when_correct_well_formed_and_precisely_cited(kind, content, gold, required, expected):
    assert build_rft.qualifies(score_item(_item("x", kind, gold, required), content)) is expected


def test_the_median_length_qualifying_reply_is_chosen():
    item = _item("a", "single")
    # The middle one is 3, not the shortest.
    assert build_rft.choose(item, COMPLETIONS, "median") == (3, 3)
    # Of two, the shorter; of none, nothing.
    assert build_rft.choose(item, [COMPLETIONS[0], COMPLETIONS[2]], "median") == (1, 2)
    assert build_rft.choose(item, COMPLETIONS[1:2], "median") == (None, 0)


def test_the_shortest_pick_takes_the_shortest_qualifying_reply_first_drawn_on_a_tie():
    item = _item("a", "single")
    # 2 and 3 are as long as each other, and 2 was drawn first; 1 is shorter but wrong.
    assert build_rft.choose(item, COMPLETIONS, "shortest") == (2, 3)
    assert build_rft.choose(item, [COMPLETIONS[0], COMPLETIONS[3]], "shortest") == (1, 2)
    assert build_rft.choose(item, COMPLETIONS[1:2], "shortest") == (None, 0)


def test_the_rows_hold_the_chosen_reply_and_white_circle_drops_a_flagged_one(monkeypatch, tmp_path):
    answerable, trap, unanswerable = _item("a", "single"), _item("b", "unanswerable"), _item("c", "unanswerable")
    short, long_ = _reply("It carried 42 tons [D1.P1].", "P1."), _reply("It carried 42 tons [D1.P1].", "P1 says it.")
    rollouts = [
        _row(answerable, [long_, short]),
        _row(trap, [_reply("It carried 42 tons [D1.P1].")]),
        _row(unanswerable, [_reply(ABSTENTION)]),
    ]
    files = {
        "rollouts": _write(tmp_path / "rollouts.jsonl", rollouts),
        "items": _write(tmp_path / "items.jsonl", [answerable, trap, unanswerable]),
        "out": tmp_path / "sft.jsonl",
    }

    def run(*extra: str) -> tuple[list[dict], dict]:
        argv = ["build_rft.py", "--rollouts", files["rollouts"], "--items", files["items"], "--out", str(files["out"])]
        monkeypatch.setattr(sys, "argv", argv + list(extra))
        build_rft.main()
        rows = [json.loads(line) for line in files["out"].read_text(encoding="utf-8").splitlines()]
        return rows, json.loads((tmp_path / "sft.jsonl.report.json").read_text(encoding="utf-8"))

    rows, report = run()
    assert rows == [
        {"messages": [*build_messages(answerable), *short]},
        {"messages": [*build_messages(unanswerable), *_reply(ABSTENTION)]},
    ]
    assert report["no_qualifying_reply"] == {"unanswerable": 1} and report["with_reasoning"] == 2
    chosen = [json.loads(line) for line in (tmp_path / "sft.jsonl.chosen.jsonl").read_text().splitlines()]
    assert [row["completions"] for row in chosen] == [[short], [_reply(ABSTENTION)]]

    # White Circle scored the abstention 2 of 3 policies clean (0.2 at weight 0.3): it is dropped.
    scored = [{**chosen[0], "rewards": [0.3]}, {**chosen[1], "rewards": [0.2]}]
    monkeypatch.setattr(build_rft, "term_from_config", lambda path, name: SimpleNamespace(weight=0.3))
    rows, report = run("--whitecircle", _write(tmp_path / "scored.jsonl", scored), "--rewards-config", "r.yaml")
    assert rows == [{"messages": [*build_messages(answerable), *short]}]
    assert report["whitecircle"] == {"chosen": 2, "clean": 1, "dropped": 1}

    # Answer-only rows keep each chosen reply without its reasoning.
    rows, report = run("--answer-only")
    assert rows == [
        {"messages": [*build_messages(answerable), {"role": "assistant", "content": short[0]["content"]}]},
        {"messages": [*build_messages(unanswerable), {"role": "assistant", "content": ABSTENTION}]},
    ]
    assert report["with_reasoning"] == 0

    # An excluded item (its question is like a held-out one) gets no row, though its reply qualifies.
    rows, report = run("--exclude", _write(tmp_path / "similar.jsonl", [answerable]))
    assert rows == [{"messages": [*build_messages(unanswerable), *_reply(ABSTENTION)]}]
    assert report["excluded"] == 1 and report["rollout_rows"] == 3


def test_the_pick_decides_which_reply_the_row_trains(monkeypatch, tmp_path):
    item = _item("a", "single")
    replies = [
        _reply("It carried 42 tons [D1.P1].", reasoning) for reasoning in ("P1, read twice.", "P1.", "P1 says.")
    ]
    rollouts, items = _write(tmp_path / "r.jsonl", [_row(item, replies)]), _write(tmp_path / "i.jsonl", [item])
    out = tmp_path / "sft.jsonl"

    def reasoning(*extra: str) -> tuple[str, str]:
        argv = ["build_rft.py", "--rollouts", rollouts, "--items", items, "--out", str(out), *extra]
        monkeypatch.setattr(sys, "argv", argv)
        build_rft.main()
        (row,) = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        report = json.loads((tmp_path / "sft.jsonl.report.json").read_text(encoding="utf-8"))
        return row["messages"][-1]["reasoning_content"], report["pick"]

    # By length: 1, 2, 0. The median stays the default; the shortest keeps its reasoning.
    assert reasoning() == ("P1 says.", "median")
    assert reasoning("--pick", "shortest") == ("P1.", "shortest")


def test_white_circle_needs_its_rewards_config(monkeypatch, tmp_path):
    argv = ["build_rft.py", "--rollouts", "r", "--items", "i", "--out", str(tmp_path / "o"), "--whitecircle", "w"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="go together"):
        build_rft.main()


def test_rounds_pool_an_items_completions_and_a_changed_prompt_is_refused(monkeypatch, tmp_path):
    item, other = _item("a", "multi", ("D1.P1", "D1.P2")), _item("b", "single")
    missed, cited = _reply("It carried 42 tons [D1.P1]."), _reply("It carried 42 tons [D1.P1]. Then [D1.P2].")
    first = _write(tmp_path / "r1.jsonl", [_row(item, [missed]), _row(other, [_reply("It carried 42 tons [D1.P1].")])])
    second = _write(tmp_path / "r2.jsonl", [_row(item, [missed, cited])])
    items, out = _write(tmp_path / "items.jsonl", [item, other]), tmp_path / "sft.jsonl"
    argv = ["build_rft.py", "--rollouts", first, second, "--items", items, "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    build_rft.main()
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    # Round 1 alone has no qualifying reply for the multi item; round 2's second draw qualifies.
    assert [row["messages"][-1]["content"] for row in rows] == [cited[0]["content"], "It carried 42 tons [D1.P1]."]
    report = json.loads((tmp_path / "sft.jsonl.report.json").read_text(encoding="utf-8"))
    assert report["rollout_rows"] == 2 and report["qualifying_replies_per_item"] == {"1": 2}

    changed = _write(tmp_path / "r3.jsonl", [{**_row(item, [cited]), "prompt": [{"role": "user", "content": "x"}]}])
    monkeypatch.setattr(sys, "argv", [*argv[:2], first, changed, *argv[4:]])
    with pytest.raises(SystemExit, match="rendered its prompt differently"):
        build_rft.main()
