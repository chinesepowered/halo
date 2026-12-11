"""White Circle's counterfactual on hand-built groups: python -m pytest competition/grounded/test_whitecircle_counterfactual.py"""

from pathlib import Path

import pytest
from whitecircle_counterfactual import compare_verdicts, pairs, report, reselect, whitecircle_weight

SETTINGS = {"keep": 4, "min_spread": 0.05, "max_groups": 500, "seed": 0}
WEIGHT = 0.3


def _groups(*specs: tuple[str, bool, list[tuple[float, float, str]]]) -> list[dict]:
    """Groups as build_grpo.py writes them: each candidate's correctness, White Circle reward and answer, with the
    fate and replies the run's selection (the White Circle term included) gives them."""
    groups = [
        {
            "item_id": item_id,
            "answerable": answerable,
            "candidates": [
                {"correctness": c, "whitecircle": w, "reward": round(c + w, 6), "answer": a} for c, w, a in candidates
            ],
        }
        for item_id, answerable, candidates in specs
    ]
    for group, chosen in zip(groups, reselect(groups, SETTINGS, with_whitecircle=True), strict=True):
        group["fate"], group["chosen"] = chosen["fate"], chosen["chosen"]
    return groups


def test_correctness_alone_pushes_up_a_flagged_correct_reply_the_term_pushes_down():
    # Reply a is right and well cited, so the scorer gives it full correctness, but every policy flags it.
    groups = _groups(
        ("x", True, [(1.0, 0.0, "a"), (1.0, WEIGHT, "b"), (1.0, WEIGHT, "c"), (0.7, WEIGHT, "d")]),
    )
    result = report(groups, SETTINGS, WEIGHT)
    alone, with_term = result["correctness_only"], result["with_whitecircle"]
    assert alone["flagged_pushed_up"] == 1
    assert alone["flagged_fully_correct_pushed_up"] == 1
    assert alone["flagged_on_top"] == 1
    assert with_term["flagged_pushed_down"] == 1
    assert with_term.get("flagged_pushed_up", 0) == 0
    assert with_term["flagged_advantage_net"] < 0 < alone["flagged_advantage_net"]


def test_a_group_only_white_circle_separates_trains_only_with_the_term():
    groups = _groups(("x", True, [(1.0, WEIGHT, "a"), (1.0, 0.1, "b"), (1.0, WEIGHT, "c")]))
    result = report(groups, SETTINGS, WEIGHT)
    assert result["kept_only_with_whitecircle"] == 1
    assert result["correctness_only"]["fates"] == {"all_alike": 1}
    assert result["with_whitecircle"]["flagged_pushed_down"] == 1


def test_report_refuses_groups_the_settings_do_not_select_the_same_way():
    groups = _groups(("x", True, [(1.0, 0.0, "a"), (1.0, WEIGHT, "b"), (0.0, WEIGHT, "c")]))
    groups[0]["chosen"] = [0]
    with pytest.raises(SystemExit, match="select differently"):
        report(groups, SETTINGS, WEIGHT)


def test_pairs_take_one_flagged_and_one_passed_full_reply_per_answerable_item():
    groups = _groups(
        (
            "paired",
            True,
            [(0.7, 0.0, "partial"), (1.0, 0.2, "flagged"), (1.0, WEIGHT, "flagged"), (1.0, WEIGHT, "ok")],
        ),
        ("no-pass", True, [(1.0, 0.1, "flagged"), (0.0, WEIGHT, "wrong")]),
        ("same-answer", True, [(1.0, 0.2, "same"), (1.0, WEIGHT, "same")]),
        ("unanswerable", False, [(1.0, 0.2, "abstain plus"), (1.0, WEIGHT, "abstain")]),
    )
    flagged, passed = pairs(groups, WEIGHT)
    assert flagged == [{"id": "paired", "seed": 0, "answer": "flagged"}]
    assert passed == [{"id": "paired", "seed": 0, "answer": "ok"}]


def test_the_term_weight_comes_from_the_rewards_yaml():
    assert whitecircle_weight(Path(__file__).with_name("grpo-rewards-whitecircle.yaml")) == pytest.approx(WEIGHT)


def _verdicts(*rows: tuple[str, list[str]]) -> list[dict]:
    return [{"id": item_id, "verdicts": verdicts} for item_id, verdicts in rows]


def test_verdicts_count_the_pairs_where_only_one_side_falls_short():
    flagged = _verdicts(*[(f"i{n}", ["supported", "unsupported"]) for n in range(5)], ("ok", ["supported"]))
    passing = _verdicts(*[(f"i{n}", ["supported"]) for n in range(5)], ("ok", ["partial"]), ("unpaired", ["partial"]))
    result = compare_verdicts(flagged, passing)
    assert result["pairs"] == 6
    assert (result["only_flagged_short"], result["only_passing_short"]) == (5, 1)
    assert (result["flagged_not_fully_supported"], result["passing_not_fully_supported"]) == (5, 1)
    # Five against one of six discordant pairs: 2 * (1 + 6) / 2**6.
    assert result["sign_test_p"] == pytest.approx(14 / 64)


def test_verdicts_refuse_an_item_judged_twice_on_one_side():
    with pytest.raises(ValueError, match="judged twice"):
        compare_verdicts(_verdicts(("a", ["supported"]), ("a", ["partial"])), _verdicts(("a", ["supported"])))
