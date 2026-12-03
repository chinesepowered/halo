"""The tables of one eval run (an eval.py output directory: replies_seed<N>.jsonl and metrics.json): its timing and
latency, then for every item and for each named items file each metric per seed with its mean ± std, and per kind the
correct, format_ok, strict and output-token shares. Answers are split from the raw generations again with each
reply's recorded format, so the tables follow scoring.py as it stands.
  python competition/grounded/eval_report.py --run <out>/<model or adapter> \\
      --items standard=items_eval_final_variants.jsonl hard=items_hard_eval.jsonl [--json <summary.json>]
"""

import argparse
import json
import logging
import pathlib
import statistics
import sys

import scoring
from jsonl import read_jsonl

logger = logging.getLogger(__name__)

# The metrics a table shows, in order; a metric with no value at any seed is left out.
METRICS = (
    "grounded_score",
    "content_score",
    "answerable_correct",
    "abstain_exact",
    "false_abstain",
    "cited_id_validity",
    "citation_precision",
    "citation_recall",
    "gold_containment",
    "sentence_citation_rate",
    "format_ok",
    "followed_document",
    "prior_mentioned",
    "adopted_prior",
    "mean_output_tokens",
)


def _scale(name: str) -> float:
    return 1.0 if name.endswith(("_score", "_tokens")) else 100.0


def _spread(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": statistics.fmean(values) if values else None,
        "std": statistics.stdev(values) if len(values) > 1 else None,
    }


def load_replies(run: pathlib.Path) -> list[dict]:
    """Every seed's replies of a run, each answer split again from its turn with the reply's format."""
    replies = [reply for path in sorted(run.glob("replies_seed*.jsonl")) for reply in read_jsonl(path)]
    if not replies:
        raise SystemExit(f"{run} holds no replies_seed*.jsonl")
    for reply in replies:
        turn = reply.get("turn_prefix", "") + reply["generated"]
        reply["answer"] = scoring.split_reply(turn, reply.get("reply_format", "channels"))[1]
    return replies


def subset_summary(items: list[dict], replies: list[dict]) -> dict:
    """One subset's metrics per seed with their spread, and per kind the shares over seeds."""
    ids = {str(item["id"]) for item in items}
    result = scoring.report(scoring.score_replies(items, [r for r in replies if str(r["id"]) in ids]))
    kinds = {}
    for kind in sorted({str(item.get("kind")) for item in items}):
        shares: dict[str, list[float]] = {"correct": [], "format_ok": [], "strict": [], "output_tokens": []}
        for scores in result["items"].values():
            chosen = [s for s in scores if str(s["kind"]) == kind]
            shares["correct"].append(statistics.fmean(s["correct"] for s in chosen))
            shares["format_ok"].append(statistics.fmean(s["format_ok"] for s in chosen))
            shares["strict"].append(statistics.fmean(s["correct"] and s["format_ok"] for s in chosen))
            shares["output_tokens"].append(statistics.fmean(s["output_tokens"] or 0 for s in chosen))
        kinds[kind] = {"items": sum(str(item.get("kind")) == kind for item in items)} | {
            name: _spread(values) for name, values in shares.items()
        }
    return {"items": len(items), "per_seed": result["per_seed"], "summary": result["summary"], "kinds": kinds}


def _cell(stats: dict, scale: float) -> str:
    if stats["mean"] is None:
        return "-"
    return f"{scale * stats['mean']:.1f} ± {scale * (stats['std'] or 0.0):.1f}"


def format_subset(name: str, subset: dict) -> list[str]:
    seeds = sorted(subset["per_seed"])
    lines = [
        f"== {name} ({subset['items']} items)",
        f"{'metric':<24}" + "".join(f"{'seed ' + str(s):>9}" for s in seeds) + f"{'mean ± std':>16}",
    ]
    for metric in METRICS:
        values = [subset["per_seed"][s].get(metric) for s in seeds]
        if all(v is None for v in values):
            continue
        cells = "".join(f"{'-' if v is None else f'{_scale(metric) * v:.1f}':>9}" for v in values)
        lines.append(f"{metric:<24}{cells}{_cell(subset['summary'][metric], _scale(metric)):>16}")
    lines.append(f"   {'kind':<13}{'n':>4}{'correct':>15}{'format_ok':>15}{'strict':>15}{'out tokens':>15}")
    for kind, shares in subset["kinds"].items():
        cells = "".join(f"{_cell(shares[k], 100.0):>15}" for k in ("correct", "format_ok", "strict"))
        lines.append(f"   {kind:<13}{shares['items']:>4}{cells}{_cell(shares['output_tokens'], 1.0):>15}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="an eval.py output directory")
    parser.add_argument("--items", nargs="+", required=True, help="name=items.jsonl, one per subset")
    parser.add_argument("--json", help="also write the summary here")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    run = pathlib.Path(args.run)
    named = dict(entry.split("=", 1) for entry in args.items)
    replies = load_replies(run)
    # A --limit run answered only some items: each subset is the items the run answered.
    answered = {str(reply["id"]) for reply in replies}
    subsets = {
        name: [item for item in read_jsonl(path) if str(item["id"]) in answered] for name, path in named.items()
    }
    meta = json.loads((run / "metrics.json").read_text(encoding="utf-8"))["run"]
    report = {"run": meta, "subsets": {"all": subset_summary([i for s in subsets.values() for i in s], replies)}}
    report["subsets"] |= {name: subset_summary(items, replies) for name, items in subsets.items() if items}
    lines = [
        f"{meta['model']} adapter={meta['adapter']} template_kwargs={meta.get('template_kwargs')} "
        f"sampling={meta['sampling']} gpu={meta['gpu']}",
        f"load {meta['load_seconds']:.0f} s, generate {meta['generate_seconds']:.0f} s for {len(replies)} replies "
        f"({meta['output_tokens_per_second']:.0f} output tok/s), truncated {meta['truncated_replies']}",
    ]
    if "latency" in meta:
        lines.append("latency: " + json.dumps({k: round(v, 2) for k, v in meta["latency"].items()}))
    for name, subset in report["subsets"].items():
        lines += ["", *format_subset(name, subset)]
    logger.info("%s", "\n".join(lines))
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
