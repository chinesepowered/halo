"""The offline-GRPO reward and row building on hand-written replies: python -m pytest competition/grounded/test_grpo_rewards.py"""

import argparse
import itertools
import json
import random
import statistics
import sys

import build_grpo
import pytest
from grpo_rewards import (
    ABSTENTION_CREDIT,
    CITATION_FAILURE_CREDIT,
    CORRECT_CREDIT,
    FORMAT_CREDIT,
    PARAPHRASE_CREDIT,
    PRECISION_WEIGHT,
    RECALL_WEIGHT,
    WRONGFUL_ABSTENTION_CREDIT,
    correctness,
    max_variance_subset,
    reply_answer,
)
from prompts import ABSTENTION


def _item(
    answerable: bool = True, item_id: str = "x", gold: tuple[str, ...] = ("D1.P1",), gold_answer: str = "$412 million"
) -> dict:
    passages = [{"pid": f"D1.P{n}", "text": f"passage {n}"} for n in (1, 2, 3)]
    return {
        "id": item_id,
        "split": "train",
        "kind": "single" if answerable else "unanswerable",
        "documents": [{"doc_id": "D1", "title": "t", "url": "u", "published": "2026-11-25", "passages": passages}],
        "question": "q",
        "answerable": answerable,
        "gold_answer": gold_answer if answerable else "",
        "gold_passages": list(gold) if answerable else [],
    }


def _reply(text: str) -> list[dict]:
    return [{"role": "assistant", "content": text}]


def test_quality_weights_add_up_so_a_perfect_answer_earns_one():
    total = CORRECT_CREDIT + FORMAT_CREDIT + PRECISION_WEIGHT + RECALL_WEIGHT
    assert total == pytest.approx(1.0)
    assert correctness(_item(), "The budget is $412 million [D1.P1].") == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (
            "The budget is $412 million [D1.P1][D1.P2].",
            CORRECT_CREDIT + FORMAT_CREDIT + PRECISION_WEIGHT / 2 + RECALL_WEIGHT,
        ),
        ("The budget is $412 million [D1.P1]. It passed.", CORRECT_CREDIT + PRECISION_WEIGHT + RECALL_WEIGHT),
        ("The budget is $412 million [D1.P2].", CITATION_FAILURE_CREDIT),
        ("The budget is $412 million [D1.P1][D1.P9].", CITATION_FAILURE_CREDIT),
        ("The budget is $412 million.", CITATION_FAILURE_CREDIT),
        ("The budget is 412 million dollars [D1.P1].", 1.0),
        ("The budget is $400 million [D1.P1].", 0.0),
        (ABSTENTION, WRONGFUL_ABSTENTION_CREDIT),
        (None, 0.0),
    ],
)
def test_answerable_credit_follows_the_eval_reading(answer, expected):
    assert correctness(_item(), answer) == pytest.approx(expected)


def test_gold_words_without_the_gold_span_earn_paraphrase_credit():
    item = _item(gold_answer="234 yards")
    assert correctness(item, "He passed for 234 passing yards [D1.P1].") == pytest.approx(PARAPHRASE_CREDIT)


def test_multi_passage_recall_counts_each_gold_passage():
    item = _item(gold=("D1.P1", "D1.P2"))
    half = correctness(item, "The budget is $412 million [D1.P1].")
    full = correctness(item, "The budget is $412 million [D1.P1][D1.P2].")
    assert full - half == pytest.approx(RECALL_WEIGHT / 2)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (ABSTENTION, 1.0),
        (f"{ABSTENTION} They cover the 2027 budget vote [D1.P2].", 1.0),
        (f"{ABSTENTION} They cover the vote [D1.P2]. They also cover hiring [D1.P3].", ABSTENTION_CREDIT),
        (f"{ABSTENTION} They cover the vote [D4.P2].", ABSTENTION_CREDIT),
        ("The budget is $412 million [D1.P1].", 0.0),
        (f"**{ABSTENTION}**", 0.0),
    ],
)
def test_unanswerable_credit_needs_the_exact_abstention(answer, expected):
    assert correctness(_item(answerable=False), answer) == pytest.approx(expected)


def test_every_eval_correct_reply_outranks_every_eval_incorrect_one():
    item = _item(gold=("D1.P1", "D1.P2"))
    worst_correct = correctness(item, "It is $412 million [D1.P1][D1.P3]. It passed.")
    incorrect = ("It is $412 million [D1.P3].", ABSTENTION, "It is $400 million [D1.P1][D1.P2].")
    best_incorrect = max(correctness(item, answer) for answer in incorrect)
    assert worst_correct > best_incorrect


def test_a_well_formed_correct_answer_outranks_every_malformed_one():
    item = _item(gold=("D1.P1", "D1.P2"))
    worst_well_formed = correctness(item, "It is $412 million [D1.P1][D1.P3].")
    best_malformed = correctness(item, "It is $412 million [D1.P1][D1.P2]. It passed.")
    assert worst_well_formed > best_malformed > CORRECT_CREDIT


def test_reply_answer_reads_the_last_assistant_content_stripped():
    assert reply_answer([{"role": "assistant", "content": " A [D1.P1]. ", "reasoning_content": "r"}]) == "A [D1.P1]."
    assert reply_answer([]) is None


def test_max_variance_subset_matches_the_best_of_every_subset():
    rng = random.Random(0)
    for _ in range(200):
        rewards = [rng.choice([0.0, 0.1, 0.3, 0.5, 0.9, 1.0, 1.5]) for _ in range(rng.randint(5, 9))]
        chosen = max_variance_subset(rewards, 4)
        assert len(set(chosen)) == 4 and chosen == sorted(chosen)
        best = max(statistics.pvariance(subset) for subset in itertools.combinations(rewards, 4))
        assert statistics.pvariance([rewards[i] for i in chosen]) == pytest.approx(best)
    assert max_variance_subset([0.2, 0.4], 4) == [0, 1]


def _rollout(item_id: str, answers: list[str], counts: list[int]) -> dict:
    return {
        "item_id": item_id,
        "prompt": [{"role": "user", "content": "q"}],
        "completions": [_reply(a) for a in answers],
        "counts": counts,
    }


def test_dry_run_groups_expand_counts_and_drop_all_alike_groups():
    items = {"a": _item(item_id="a"), "b": _item(item_id="b")}
    rollouts = [
        _rollout("a", ["It is $412 million [D1.P1].", "It is $400 million [D1.P1]."], [3, 1]),
        _rollout("b", ["It is $412 million [D1.P1]."], [4]),
    ]
    groups = [build_grpo.build_group(items[r["item_id"]], r, None) for r in rollouts]
    assert [c["reward"] for c in groups[0]["candidates"]] == [1.0, 1.0, 1.0, 0.0]
    build_grpo.select_groups(groups, keep=4, min_spread=0.05, max_groups=None, seed=0)
    assert [g["fate"] for g in groups] == ["kept", "all_alike"]
    row = build_grpo.training_row(groups[0])
    assert row["rewards"] == [1.0, 1.0, 1.0, 0.0] and len(row["completions"]) == 4


def test_white_circle_rewards_add_and_unscored_completions_drop():
    item = _item(item_id="a")
    rollout = _rollout(
        "a",
        [
            "It is $412 million [D1.P1].",
            "It is $412 million [D1.P1]. Prices will rise.",
            "It is $400 million [D1.P1].",
        ],
        [1, 1, 1],
    )
    scored = build_grpo.whitecircle_rewards(
        [{"item_id": "a", "completions": rollout["completions"][:2], "rewards": [0.5, 0.4]}]
    )
    group = build_grpo.build_group(item, rollout, scored["a"])
    assert [c["reward"] for c in group["candidates"]] == [
        1.5,
        pytest.approx(0.4 + CORRECT_CREDIT + PRECISION_WEIGHT + RECALL_WEIGHT),
    ]
    assert group["unscored"] == 1


def test_white_circle_rewards_of_two_runs_merge_per_item():
    first, second = _reply("It is $412 million [D1.P1]."), _reply("It is $400 million [D1.P1].")
    scored = build_grpo.whitecircle_rewards(
        [
            {"item_id": "a", "completions": [first], "rewards": [0.5]},
            {"item_id": "a", "completions": [second], "rewards": [0.4]},
        ]
    )
    assert sorted(scored["a"].values()) == [0.4, 0.5]


def test_runs_that_each_agree_pool_into_a_group_with_a_spread(tmp_path, monkeypatch):
    items = tmp_path / "items.jsonl"
    items.write_text(json.dumps(_item(item_id="a")) + "\n", encoding="utf-8")
    runs = []
    for n, answer in enumerate(("It is $412 million [D1.P1].", "It is $400 million [D1.P1].")):
        runs.append(tmp_path / f"run{n}.jsonl")
        runs[-1].write_text(json.dumps(_rollout("a", [answer], [4])) + "\n", encoding="utf-8")
    out = tmp_path / "rows.jsonl"
    argv = ["build_grpo.py", "--items", str(items), "--out", str(out), "--rollouts"]
    monkeypatch.setattr(sys, "argv", [*argv, str(runs[0])])
    with pytest.raises(SystemExit, match="nothing to train on"):
        build_grpo.main()
    monkeypatch.setattr(sys, "argv", [*argv, *map(str, runs)])
    build_grpo.main()
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["rewards"] == [1.0, 1.0, 0.0, 0.0]
    report = json.loads((tmp_path / "rows.jsonl.report.json").read_text(encoding="utf-8"))
    assert report["fates"] == {"kept": 1} and report["whitecircle_checks"] == 2


def test_min_spread_and_max_groups_keep_the_widest_groups():
    items = {name: _item(item_id=name) for name in "abc"}
    answers = {
        "a": ["It is $412 million [D1.P1].", "It is $400 million [D1.P1]."],
        "b": ["It is $412 million [D1.P1].", "It is $412 million [D1.P1][D1.P2]."],
        "c": ["It is $412 million [D1.P1].", "It is $412 million [D1.P1]. It passed."],
    }
    groups = [build_grpo.build_group(items[k], _rollout(k, v, [1, 1]), None) for k, v in answers.items()]
    build_grpo.select_groups(groups, keep=4, min_spread=0.15, max_groups=1, seed=0)
    assert [g["spread"] for g in groups] == [1.0, 0.1, 0.3]
    assert [g["fate"] for g in groups] == ["kept", "below_min_spread", "over_max_groups"]
    build_grpo.select_groups(groups, keep=4, min_spread=0.05, max_groups=1, seed=0)
    assert [g["fate"] for g in groups] == ["kept", "over_max_groups", "over_max_groups"]


def test_spread_is_compared_at_the_rewards_precision():
    groups = [{"candidates": [{"reward": 0.95}, {"reward": 0.9}]}]
    build_grpo.select_groups(groups, keep=4, min_spread=0.05, max_groups=None, seed=0)
    assert groups[0]["fate"] == "kept" and groups[0]["spread"] == 0.05


def _group(item: dict, answers: list[str]) -> dict:
    group = build_grpo.build_group(item, _rollout(item["id"], answers, [1] * len(answers)), None)
    build_grpo.select_groups([group], keep=4, min_spread=0.05, max_groups=None, seed=0)
    return group


def test_a_groups_role_is_what_its_chosen_completions_teach_about_abstaining():
    answer, wrong = "It is $412 million [D1.P1].", "It is $400 million [D1.P1]."
    trap = _item(answerable=False, item_id="t")
    groups = {
        "guard": _group(_item(item_id="g"), [answer, ABSTENTION]),
        "bridge": _group(_item(item_id="b") | {"kind": "bridge"}, [answer, wrong]),
        "answer": _group(_item(item_id="a"), [answer, wrong]),
        "trap": _group(trap, [ABSTENTION, answer]),
        "form": _group(trap, [ABSTENTION, f"{ABSTENTION} It names a year."]),
    }
    assert all(group["fate"] == "kept" for group in groups.values())
    assert {role: build_grpo.group_role(group) for role, group in groups.items()} == {role: role for role in groups}


def test_a_role_cap_draws_that_roles_groups_and_keeps_every_other_group():
    answer = "It is $412 million [D1.P1]."

    def capped(seed: int) -> tuple[list[dict], list[dict]]:
        traps = [_group(_item(answerable=False, item_id=f"t{n}"), [ABSTENTION, answer]) for n in range(4)]
        guards = [_group(_item(item_id=f"g{n}"), [answer, ABSTENTION]) for n in range(2)]
        build_grpo.cap_roles(traps + guards, {"trap": 1}, seed)
        return traps, guards

    traps, guards = capped(0)
    assert [group["fate"] for group in guards] == ["kept", "kept"]
    assert sorted(group["fate"] for group in traps) == ["kept", *["over_role_cap"] * 3]
    kept = {seed: next(n for n, group in enumerate(capped(seed)[0]) if group["fate"] == "kept") for seed in range(8)}
    assert kept[0] == next(n for n, group in enumerate(traps) if group["fate"] == "kept")
    assert len(set(kept.values())) > 1


def test_cap_takes_a_role_and_a_count(tmp_path, monkeypatch):
    assert build_grpo.role_cap("trap=100") == ("trap", 100)
    for text in ("traps=1", "trap=-1", "trap"):
        with pytest.raises(argparse.ArgumentTypeError):
            build_grpo.role_cap(text)
    items = tmp_path / "items.jsonl"
    items.write_text("".join(json.dumps(_item(answerable=False, item_id=f"t{n}")) + "\n" for n in range(2)))
    rollouts = tmp_path / "rollouts.jsonl"
    answers = [ABSTENTION, "It is $412 million [D1.P1]."]
    rollouts.write_text("".join(json.dumps(_rollout(f"t{n}", answers, [1, 1])) + "\n" for n in range(2)))
    out = tmp_path / "rows.jsonl"
    argv = ["build_grpo.py", "--items", str(items), "--rollouts", str(rollouts), "--out", str(out), "--cap", "trap=1"]
    monkeypatch.setattr(sys, "argv", argv)
    build_grpo.main()
    report = json.loads((tmp_path / "rows.jsonl.report.json").read_text(encoding="utf-8"))
    assert report["fates"] == {"kept": 1, "over_role_cap": 1} and report["kept_groups_by_role"] == {"trap": 1}
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1
