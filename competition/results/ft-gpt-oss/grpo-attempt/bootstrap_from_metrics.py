"""Recompute the paired bundle bootstraps of the GRPO passes that did not ship, whose replies are not staged, from
the staged metrics.json files: scoring.report writes each reply's ItemScore there with dataclasses.asdict, so each
side's scores are rebuilt from them and run through paired_bootstrap.bootstrap as its CLI runs them (10,000 draws,
seed 0, every seed). Prints each staged report's grounded-score difference and whether the recompute equals it.
  python3 competition/results/ft-gpt-oss/grpo-attempt/bootstrap_from_metrics.py \\
      --eval-items eval_items_v2.jsonl --fresh-items fresh_items_dec3-4.jsonl [--write]"""

import argparse
import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "grounded"))

import paired_bootstrap  # noqa: E402
from jsonl import read_jsonl  # noqa: E402
from scoring import ItemScore  # noqa: E402

# Each staged report: the items it covers, and the base and tuned steps' folders under grpo-attempt/.
REPORTS = {
    "bootstrap_p2_vs_p3.json": ("eval", "gptoss-grpo-p3-eval/p2", "gptoss-grpo-p3-eval/p3"),
    "bootstrap_p2_vs_p3_fresh.json": ("fresh", "gptoss-grpo-p3-fresh/p2", "gptoss-grpo-p3-fresh/p3"),
    "bootstrap_p2_vs_p3b2.json": ("eval", "eval-gptoss-p3b2-main/p2", "eval-gptoss-p3b2-main/p3b2"),
    "bootstrap_p2_vs_p3b2_fresh.json": ("fresh", "eval-gptoss-p3b2-fresh/p2", "eval-gptoss-p3b2-fresh/p3b2"),
}


def load_scores(run: Path, ids: list[str]) -> dict[int, list[ItemScore]]:
    """The run's ItemScores per seed, in the items' order, from its metrics.json; raises when a seed covers other items."""
    scores = {}
    for seed, records in json.loads((run / "metrics.json").read_text(encoding="utf-8"))["items"].items():
        by_id = {
            str(r["item_id"]): ItemScore(**{k: tuple(v) if isinstance(v, list) else v for k, v in r.items()})
            for r in records
        }
        if len(records) != len(ids) or by_id.keys() != set(ids):
            raise SystemExit(f"{run} seed {seed} scores other items than the items file holds")
        scores[int(seed)] = [by_id[i] for i in ids]
    return dict(sorted(scores.items()))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-items", required=True, help="eval_items_v2.jsonl, the 581 items")
    parser.add_argument("--fresh-items", required=True, help="fresh_items_dec3-4.jsonl, the 199 fresh items")
    parser.add_argument("--write", action="store_true", help="write the reports instead of checking them")
    args = parser.parse_args()
    items_files = {"eval": args.eval_items, "fresh": args.fresh_items}
    for name, (subset, base, ours) in REPORTS.items():
        items = read_jsonl(items_files[subset])
        ids = [str(item["id"]) for item in items]
        report = paired_bootstrap.bootstrap(items, load_scores(HERE / base, ids), load_scores(HERE / ours, ids))
        path = HERE / "bootstrap" / name
        staged = json.loads(path.read_text(encoding="utf-8"))
        if args.write:
            path.write_text(json.dumps(staged | report, indent=1), encoding="utf-8")
        grounded = report["metrics"]["grounded_score"]
        same = all(staged[key] == report[key] for key in report)
        logger.info(
            "%s: %+.4f %s, staged report equal: %s", name, grounded["difference"], grounded["difference_ci"], same
        )


if __name__ == "__main__":
    main()
