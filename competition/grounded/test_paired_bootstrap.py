"""The paired bundle bootstrap on hand-made items and replies, against scoring.py's own metrics:
python -m pytest competition/grounded/test_paired_bootstrap.py"""

import json
import logging
import math
import sys

import numpy as np
import paired_bootstrap
import pytest
import scoring
from jsonl import write_jsonl
from paired_bootstrap import METRICS, bootstrap, bundle_weights, load_run, run_metrics, seed_metrics
from prompts import ABSTENTION

DOCUMENT = {"title": "Budget", "passages": [{"pid": f"D1.P{n}", "text": f"passage {n}"} for n in (1, 2, 3)]}
GOOD = "It raised $412 million [D1.P1]."
HALF = "It raised $412 million [D1.P1][D1.P2]."
UNCITED = "It raised $412 million."
WRONG = "It raised $9 million [D1.P2]."
# Correct on an unanswerable item but not well formed: two sentences after the abstention.
RAMBLING = f"{ABSTENTION} They cover a budget. They cover a vote."


def _item(item_id: str, bundle: str, answerable: bool) -> dict:
    item = {
        "id": item_id,
        "bundle_id": bundle,
        "kind": "single" if answerable else "unanswerable",
        "answerable": answerable,
        "documents": [DOCUMENT],
        "question": "How much did it raise?",
    }
    return item | ({"gold_answer": "$412 million", "gold_passages": ["D1.P1"]} if answerable else {})


def _items(bundles: int = 12) -> list[dict]:
    """Per bundle two answerable questions and one unanswerable one."""
    return [_item(f"q{b}-{suffix}", f"b{b}", suffix != "u") for b in range(bundles) for suffix in ("a", "b", "u")]


def _answer(run: str, item: dict, seed: int) -> str:
    """Base misses one answerable bundle in three, by seed; ours cites an extra passage on odd bundles, drops the
    citation of one item at seed 1 (its precision is undefined there only), and rambles on every fourth abstention."""
    bundle = int(item["bundle_id"][1:])
    if not item["answerable"]:
        return RAMBLING if run == "ours" and bundle % 4 == 0 else ABSTENTION
    if run == "base":
        return WRONG if (bundle + seed) % 3 == 0 else GOOD
    if bundle % 2:
        return HALF
    return UNCITED if seed == 1 and item["id"].endswith("a") and bundle % 4 == 0 else GOOD


def _replies(run: str, items: list[dict], seeds: tuple[int, ...] = (0, 1)) -> list[dict]:
    return [
        {
            "id": item["id"],
            "seed": seed,
            "answer": _answer(run, item, seed),
            "output_tokens": (
                100 + int(item["bundle_id"][1:]) if run == "base" else 40 + 3 * int(item["bundle_id"][1:])
            )
            + seed,
        }
        for seed in seeds
        for item in items
    ]


def _scores(run: str, items: list[dict]) -> dict[int, list[scoring.ItemScore]]:
    return scoring.score_replies(items, _replies(run, items))


def _same(expected: float | None, found: float) -> bool:
    return math.isnan(found) if expected is None else found == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_point_estimates_are_the_seed_means_eval_py_reports():
    items = _items()
    base, ours = _scores("base", items), _scores("ours", items)
    report = bootstrap(items, base, ours, draws=200)
    for name, scores in (("base", base), ("ours", ours)):
        summary = scoring.report(scores)["summary"]
        unresampled = run_metrics(scores, np.ones((1, len(items))))
        for metric in METRICS:
            assert report["metrics"][metric][name] == summary[metric]["mean"]
            assert _same(summary[metric]["mean"], float(unresampled[metric][0]))
    # Citation precision is a mean of per-seed means over the items that cite, which an item averaged over seeds first
    # would not reproduce: the hand-made data has such an item, and the two disagree on it.
    precision = [[s.precision for s in seed_scores] for seed_scores in ours.values()]
    defined = [[p for p in values if p is not None] for values in zip(*precision, strict=True)]
    by_item = [np.mean(values) for values in defined if values]
    assert not math.isclose(np.mean(by_item), report["metrics"]["citation_precision"]["ours"])


def test_seed_metrics_equal_summarize_on_the_resampled_items():
    scores = _scores("ours", _items())[1]
    answerable = np.array([s.answerable for s in scores])
    rng = np.random.default_rng(0)
    weights = [rng.integers(0, 4, size=len(scores)) for _ in range(20)]
    weights += [np.where(answerable, 1, 0), np.where(answerable, 0, 2)]  # a draw holding one class only
    for row in weights:
        expected = scoring.summarize([s for s, count in zip(scores, row, strict=True) for _ in range(count)])
        found = seed_metrics(scores, row[None, :].astype(float))
        for metric in METRICS:
            assert _same(expected[metric], float(found[metric][0])), metric


def test_the_interval_is_that_of_resampled_lists_scored_by_summarize():
    """Each draw's items, repeated as often as their bundle was picked and scored seed by seed with
    scoring.summarize and scoring.aggregate, give the paired differences whose 2.5th-97.5th percentiles the report
    gives."""
    items = _items()
    base, ours = _scores("base", items), _scores("ours", items)
    weights = bundle_weights([item["bundle_id"] for item in items], draws=300, seed=5)

    def means(scores: dict[int, list[scoring.ItemScore]], row: np.ndarray) -> dict[str, dict]:
        drawn = [
            [s for s, count in zip(seed_scores, row, strict=True) for _ in range(int(count))]
            for seed_scores in scores.values()
        ]
        return scoring.aggregate([scoring.summarize(seed_scores) for seed_scores in drawn])

    differences = {metric: [] for metric in METRICS}
    for row in weights:
        before, after = means(base, row), means(ours, row)
        for metric in METRICS:
            differences[metric].append(after[metric]["mean"] - before[metric]["mean"])
    report = bootstrap(items, base, ours, draws=300, seed=5)
    for metric in METRICS:
        expected = np.quantile(differences[metric], [0.025, 0.975])
        assert report["metrics"][metric]["difference_ci"] == pytest.approx(list(expected), rel=1e-9, abs=1e-9)


def test_identical_runs_differ_by_zero_with_a_zero_interval():
    items = _items()
    base = _scores("base", items)
    report = bootstrap(items, base, base, draws=500)
    for row in report["metrics"].values():
        assert row["difference"] == 0 and row["difference_ci"] == [0.0, 0.0] and row["draws"] == 500


def test_a_fixed_seed_gives_the_same_report():
    items = _items()
    base, ours = _scores("base", items), _scores("ours", items)
    assert bootstrap(items, base, ours, draws=500, seed=7) == bootstrap(items, base, ours, draws=500, seed=7)
    other = bootstrap(items, base, ours, draws=500, seed=8)
    assert other["metrics"] != bootstrap(items, base, ours, draws=500, seed=7)["metrics"]


def test_each_point_estimate_lies_inside_its_interval():
    items = _items()
    report = bootstrap(items, _scores("base", items), _scores("ours", items), draws=2000)
    for metric, row in report["metrics"].items():
        assert row["difference"] != 0, metric
        for value, interval in (
            (row["difference"], "difference_ci"),
            (row["base"], "base_ci"),
            (row["ours"], "ours_ci"),
        ):
            low, high = row[interval]
            assert low <= value <= high, (metric, interval)


def test_a_draw_keeps_each_bundle_whole():
    bundle_ids = [f"b{i % 7}" for i in range(30)]
    weights = bundle_weights(bundle_ids, draws=1000, seed=3)
    assert weights.shape == (1000, 30)
    for i, bundle in enumerate(bundle_ids):
        assert (weights[:, i] == weights[:, bundle_ids.index(bundle)]).all()
    per_bundle = weights[:, [bundle_ids.index(f"b{b}") for b in range(7)]]
    # Each draw picks seven bundles with replacement, each one picked once per draw on average.
    assert (per_bundle.sum(axis=1) == 7).all()
    assert per_bundle.mean() == pytest.approx(1.0, abs=0.05)


def test_failures_shared_within_bundles_widen_the_interval():
    """Ours misses every question of three bundles in ten: resampled by bundle the interval is wider than it would be
    with every question its own bundle (about the square root of the bundle size, 10)."""
    grouped = [_item(f"q{b}-{n}", f"b{b}", True) for b in range(10) for n in range(10)]
    alone = [item | {"bundle_id": item["id"]} for item in grouped]
    base = scoring.score_replies(grouped, [{"id": i["id"], "seed": 0, "answer": GOOD} for i in grouped])
    ours_replies = [
        {"id": i["id"], "seed": 0, "answer": WRONG if i["bundle_id"] in {"b0", "b1", "b2"} else GOOD} for i in grouped
    ]
    ours = scoring.score_replies(grouped, ours_replies)

    def width(items: list[dict]) -> float:
        low, high = bootstrap(items, base, ours, draws=2000)["metrics"]["content_score"]["difference_ci"]
        return high - low

    assert bootstrap(grouped, base, ours, draws=10)["metrics"]["content_score"]["difference"] == pytest.approx(-30)
    assert width(grouped) > 2 * width(alone)


def test_missing_bundles_and_seeds_are_refused(tmp_path):
    items = _items(2)
    scores = _scores("base", items)
    with pytest.raises(ValueError, match="have no bundle_id"):
        bootstrap([items[0] | {"bundle_id": None}, *items[1:]], scores, scores, draws=10)
    with pytest.raises(ValueError, match="base seed 0 scores other items or another order"):
        bootstrap(items[::-1], scores, scores, draws=10)
    write_jsonl(tmp_path / "replies_seed0.jsonl", _replies("base", items, seeds=(0,)))
    with pytest.raises(ValueError, match=r"no replies for seeds \[1\]"):
        load_run(tmp_path, items, seeds=[0, 1])


def test_load_run_reads_every_seed_present_or_those_asked(tmp_path):
    items = _items(3)
    for seed in (0, 1, 2):
        write_jsonl(tmp_path / f"replies_seed{seed}.jsonl", _replies("base", items, seeds=(seed,)))
    assert sorted(load_run(tmp_path, items)) == [0, 1, 2]
    assert sorted(load_run(tmp_path, items, seeds=[0, 2])) == [0, 2]


def test_the_command_writes_the_report_and_names_a_rescored_metric(tmp_path, monkeypatch, caplog):
    items = _items()
    write_jsonl(tmp_path / "items.jsonl", items)
    for run in ("base", "ours"):
        (tmp_path / run).mkdir()
        for seed in (0, 1):
            write_jsonl(tmp_path / run / f"replies_seed{seed}.jsonl", _replies(run, items, seeds=(seed,)))
    # The base run's metrics.json reports another grounded_score, as one scored against older items would.
    reported = scoring.report(_scores("base", items))
    reported["summary"]["grounded_score"]["mean"] += 1
    (tmp_path / "base" / "metrics.json").write_text(json.dumps(reported), encoding="utf-8")
    argv = ["paired_bootstrap.py", "--items", str(tmp_path / "items.jsonl"), "--draws", "300", "--out"]
    argv += [str(tmp_path / "report.json"), "--base", str(tmp_path / "base"), "--ours", str(tmp_path / "ours")]
    monkeypatch.setattr(sys, "argv", argv)
    with caplog.at_level(logging.INFO):
        paired_bootstrap.main()
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert set(report["metrics"]) == set(METRICS) and report["bundles"] == 12 and report["base_seeds"] == [0, 1]
    assert [r.getMessage().split(":")[0] for r in caplog.records if r.levelno == logging.WARNING] == [
        "base grounded_score"
    ]
    table = caplog.records[-1].getMessage()
    assert "ours - base [95% CI]" in table and table.count("\n") == len(METRICS) + 2
