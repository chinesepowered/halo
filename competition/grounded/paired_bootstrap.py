"""A paired cluster bootstrap of the grounded eval's headline metrics: two eval.py runs on the same items, each run's
value and the difference (ours - base) with percentile confidence intervals. A draw resamples the items' bundles with
replacement, so the questions written from one bundle's documents move together, and scores both runs on the same draw.
  python competition/grounded/paired_bootstrap.py --items <items.jsonl> --base <run dir> --ours <run dir> \\
      [--seeds 0,1,2] [--draws 10000] [--seed 0] [--out <report.json>]"""

import argparse
import json
import logging
import math
import pathlib
from collections.abc import Sequence

import numpy as np
import scoring
from jsonl import read_jsonl
from scoring import ItemScore

logger = logging.getLogger(__name__)

# The headline metrics, as scoring.summarize defines them.
METRICS = ("grounded_score", "content_score", "citation_precision", "mean_output_tokens")
CONFIDENCE = 0.95
DRAWS = 10_000


def load_run(run: pathlib.Path, items: list[dict], seeds: Sequence[int] | None = None) -> dict[int, list[ItemScore]]:
    """A run's item scores per seed, in item order, as eval.py scores them (scoring.score_replies on each reply's
    stored answer): every replies_seed<N>.jsonl of ``run``, or the ``seeds`` asked for; raises on a missing one."""
    present = sorted(int(path.stem.removeprefix("replies_seed")) for path in run.glob("replies_seed*.jsonl"))
    chosen = list(seeds or present)
    missing = sorted(set(chosen) - set(present))
    if not chosen or missing:
        raise ValueError(f"{run} holds no replies for seeds {missing or 'any'} (it has {present})")
    return scoring.score_replies(
        items, [reply for s in chosen for reply in read_jsonl(run / f"replies_seed{s}.jsonl")]
    )


def bundle_weights(bundle_ids: Sequence[str], draws: int, seed: int) -> np.ndarray:
    """Item weights of ``draws`` cluster-bootstrap draws (draws × items): each draw picks as many bundles as there are,
    uniformly with replacement, and every item counts as often as its bundle was picked."""
    bundles, index = np.unique(np.asarray(bundle_ids), return_inverse=True)
    uniform = np.full(len(bundles), 1 / len(bundles))
    return np.random.default_rng(seed).multinomial(len(bundles), uniform, size=draws)[:, index].astype(float)


def _weighted_mean(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Per row of ``weights`` (draws × items), the weighted mean of ``values`` (one per item, NaN where undefined) over
    the items where it is defined; NaN for a row that weighs none of them."""
    defined = ~np.isnan(values)
    count = weights @ defined
    total = weights @ np.where(defined, values, 0.0)
    return np.divide(total, count, out=np.full(len(weights), np.nan), where=count > 0)


def _defined_mean(rows: Sequence[np.ndarray]) -> np.ndarray:
    """The elementwise mean of the rows' defined (not NaN) entries; NaN where no row defines one."""
    stacked = np.stack(rows)
    count = (~np.isnan(stacked)).sum(axis=0)
    return np.divide(np.nansum(stacked, axis=0), count, out=np.full(stacked.shape[1], np.nan), where=count > 0)


def seed_metrics(scores: Sequence[ItemScore], weights: np.ndarray) -> dict[str, np.ndarray]:
    """The headline metrics scoring.summarize gives one seed's item scores, each item counted as often as ``weights``
    says (one row per draw): grounded_score and content_score average the answerable and unanswerable classes' shares
    (the one present when a draw holds a single class), citation_precision averages the answerable items whose reply
    cites, and mean_output_tokens every item with a count."""
    answerable = np.array([s.answerable for s in scores])
    strict = np.array([s.correct and s.format_ok for s in scores], dtype=float)
    correct = np.array([s.correct for s in scores], dtype=float)
    precision = np.array([np.nan if s.precision is None else s.precision for s in scores])
    tokens = np.array([np.nan if s.output_tokens is None else s.output_tokens for s in scores], dtype=float)

    def balanced(values: np.ndarray) -> np.ndarray:
        shares = [_weighted_mean(weights, np.where(cls, values, np.nan)) for cls in (answerable, ~answerable)]
        return 100 * _defined_mean(shares)

    return {
        "grounded_score": balanced(strict),
        "content_score": balanced(correct),
        "citation_precision": _weighted_mean(weights, np.where(answerable, precision, np.nan)),
        "mean_output_tokens": _weighted_mean(weights, tokens),
    }


def run_metrics(scores: dict[int, list[ItemScore]], weights: np.ndarray) -> dict[str, np.ndarray]:
    """Each headline metric of a run under each row of ``weights``: every seed scored on the weighted items, then
    averaged over the seeds where it is defined, as eval.py's mean over seeds averages them. Averaging each item over
    seeds first gives the same scores and token mean, but not citation precision, whose citing items vary by seed."""
    per_seed = [seed_metrics(seed_scores, weights) for seed_scores in scores.values()]
    return {metric: _defined_mean([values[metric] for values in per_seed]) for metric in METRICS}


def _same(a: float | None, b: float | None) -> bool:
    if a is None or b is None or math.isnan(a) or math.isnan(b):
        return (a is None or math.isnan(a)) and (b is None or math.isnan(b))
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def reported_means(scores: dict[int, list[ItemScore]]) -> dict[str, float | None]:
    """Each headline metric's mean over seeds as eval.py reports it for these scores (scoring.report's summary); raises
    when the bootstrap's statistic on the unresampled items differs, which means scoring.summarize changed the
    metric's definition and seed_metrics must follow it."""
    summary = scoring.report(scores)["summary"]
    unweighted = run_metrics(scores, np.ones((1, len(next(iter(scores.values()))))))
    for metric in METRICS:
        if not _same(summary[metric]["mean"], float(unweighted[metric][0])):
            raise ValueError(
                f"{metric} is {summary[metric]['mean']} in scoring.report but {unweighted[metric][0]} in the bootstrap: "
                "scoring.summarize no longer defines it as seed_metrics computes it"
            )
    return {metric: summary[metric]["mean"] for metric in METRICS}


def _interval(values: np.ndarray, confidence: float) -> list[float] | None:
    defined = values[~np.isnan(values)]
    if not len(defined):
        return None
    tail = (1 - confidence) / 2
    return [float(q) for q in np.quantile(defined, [tail, 1 - tail])]


def bootstrap(
    items: list[dict],
    base: dict[int, list[ItemScore]],
    ours: dict[int, list[ItemScore]],
    draws: int = DRAWS,
    seed: int = 0,
    confidence: float = CONFIDENCE,
) -> dict:
    """Per headline metric: each run's value (the seed mean eval.py reports) with its percentile interval, and the
    paired difference (ours - base) with its percentile interval, over ``draws`` bundle resamples that score both runs
    on the same draw. An interval spans the draws where its metric is defined, and ``draws`` counts those for the
    difference. Raises when an item has no bundle_id, or when a seed's scores do not follow the items' order."""
    missing = [str(item["id"]) for item in items if not item.get("bundle_id")]
    if missing:
        raise ValueError(f"{len(missing)} items have no bundle_id, e.g. {missing[:3]}")
    ids = [str(item["id"]) for item in items]
    for name, scores in (("base", base), ("ours", ours)):
        for sampling_seed, seed_scores in scores.items():
            if [s.item_id for s in seed_scores] != ids:
                raise ValueError(
                    f"{name} seed {sampling_seed} scores other items or another order: score it on these items"
                )
    bundle_ids = [str(item["bundle_id"]) for item in items]
    weights = bundle_weights(bundle_ids, draws, seed)
    point = {"base": reported_means(base), "ours": reported_means(ours)}
    resampled = {"base": run_metrics(base, weights), "ours": run_metrics(ours, weights)}
    metrics = {}
    for metric in METRICS:
        before, after = point["base"][metric], point["ours"][metric]
        differences = resampled["ours"][metric] - resampled["base"][metric]
        metrics[metric] = {
            "base": before,
            "ours": after,
            "difference": None if before is None or after is None else after - before,
            "difference_ci": _interval(differences, confidence),
            "base_ci": _interval(resampled["base"][metric], confidence),
            "ours_ci": _interval(resampled["ours"][metric], confidence),
            "draws": int((~np.isnan(differences)).sum()),
        }
    return {
        "items": len(items),
        "bundles": len(set(bundle_ids)),
        "draws": draws,
        "seed": seed,
        "confidence": confidence,
        "base_seeds": sorted(base),
        "ours_seeds": sorted(ours),
        "metrics": metrics,
    }


def format_report(report: dict) -> str:
    """The report as a plain-text table: the scores in points, citation precision in percent, tokens in tokens."""

    def cell(value: float | None, interval: list[float] | None, scale: float, sign: str = "") -> str:
        number = "-" if value is None else f"{scale * value:{sign}.1f}"
        low, high = ("-", "-") if interval is None else (f"{scale * v:{sign}.1f}" for v in interval)
        return f"{number} [{low}, {high}]"

    level = f"{100 * report['confidence']:.0f}% CI"
    header = f"{'metric':<20}{f'base [{level}]':>24}{f'ours [{level}]':>24}{f'ours - base [{level}]':>28}"
    lines = [
        f"{report['items']} items in {report['bundles']} bundles, {report['draws']} bundle draws (seed {report['seed']});"
        f" base seeds {report['base_seeds']}, ours seeds {report['ours_seeds']}",
        header,
        "-" * len(header),
    ]
    for metric, row in report["metrics"].items():
        scale = 1.0 if metric.endswith(("_score", "_tokens")) else 100.0
        lines.append(
            f"{metric:<20}{cell(row['base'], row['base_ci'], scale):>24}{cell(row['ours'], row['ours_ci'], scale):>24}"
            f"{cell(row['difference'], row['difference_ci'], scale, '+'):>28}"
        )
    return "\n".join(lines)


def _warn_on_other_metrics(name: str, run: pathlib.Path, report: dict) -> None:
    """Logs each metric whose value here differs from the run's own metrics.json: eval.py scored other items there."""
    metrics = run / "metrics.json"
    if not metrics.exists():
        return
    summary = json.loads(metrics.read_text(encoding="utf-8"))["summary"]
    for metric, row in report["metrics"].items():
        recorded = summary.get(metric, {}).get("mean")
        if recorded is not None and row[name] is not None and not _same(recorded, row[name]):
            logger.warning("%s %s: %.4f on these items, %.4f in %s", name, metric, row[name], recorded, metrics)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", required=True, help="the eval items both runs answered (JSONL with bundle_id)")
    parser.add_argument("--base", required=True, help="the base run's directory (replies_seed<N>.jsonl)")
    parser.add_argument("--ours", required=True, help="the tuned run's directory (replies_seed<N>.jsonl)")
    parser.add_argument("--seeds", help="comma-separated seeds (default: every replies_seed<N>.jsonl of each run)")
    parser.add_argument("--draws", type=int, default=DRAWS, help=f"bundle resamples (default {DRAWS})")
    parser.add_argument("--seed", type=int, default=0, help="the resampling seed (default 0)")
    parser.add_argument("--out", help="write the report here as JSON")
    args = parser.parse_args()
    items = read_jsonl(args.items)
    if not items:
        raise SystemExit(f"{args.items} holds no items")
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    runs = {"base": pathlib.Path(args.base), "ours": pathlib.Path(args.ours)}
    scores = {name: load_run(run, items, seeds) for name, run in runs.items()}
    report = bootstrap(items, scores["base"], scores["ours"], args.draws, args.seed)
    report |= {"items_file": args.items, "base_run": args.base, "ours_run": args.ours}
    for name, run in runs.items():
        _warn_on_other_metrics(name, run, report)
    logger.info("%s", format_report(report))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
