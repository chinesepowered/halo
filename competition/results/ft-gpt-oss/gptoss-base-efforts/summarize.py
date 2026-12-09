"""Summarize one fetched gpu-dec9 job: per step the grounded score, content score, output tokens per reply and probe
latency (unrounded, and rounded as the branch's manifests round: a tuned side's scores down and tokens and latency up, a
baseline the other way), then each paired bootstrap's difference and 95% interval (a score difference and its bounds
rounded down, a token difference and its bounds up). Float noise below 1e-9 is cleared before rounding.
  python3 summarize.py <job dir> --steps base=baseline tuned=tuned [--bootstrap base:tuned ...]"""
import argparse
import json
import pathlib
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal


def rnd(value, places, up):
    if value is None:
        return None
    quantum = Decimal(1).scaleb(-places)
    return float(Decimal(repr(round(value, 9))).quantize(quantum, rounding=ROUND_CEILING if up else ROUND_FLOOR))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job")
    parser.add_argument("--steps", nargs="+", required=True, help="step=role, role baseline or tuned")
    parser.add_argument("--bootstrap", nargs="*", default=[], help="base:ours step pairs; file bootstrap_<base>_vs_<ours>.json")
    args = parser.parse_args()
    job = pathlib.Path(args.job)
    meta = json.loads((job / "meta.json").read_text())
    seconds = {s["name"]: s["seconds"] for s in meta["steps"]}
    out = {"label": meta["label"], "image": meta["image"], "gpu": meta["gpu"], "job_seconds": meta.get("seconds"),
           "model_revisions": meta.get("model_revisions"), "items_sha256": meta.get("items_sha256"), "steps": {}, "bootstrap": {}}
    for entry in args.steps:
        step, role = entry.split("=")
        tuned = role == "tuned"
        summary = json.loads((job / f"{step}.summary.json").read_text())
        run = summary["run"]
        s = summary["subsets"]["all"]["summary"]
        row = {
            "role": role,
            "model": run["model"], "adapter": run["adapter"], "template_kwargs": run.get("template_kwargs"),
            "items": run.get("items"), "item_count": run.get("item_count"), "seeds": run.get("seeds"),
            "sampling": run.get("sampling"), "vllm": run.get("vllm"),
            "step_seconds": seconds.get(step), "load_seconds": run["load_seconds"], "generate_seconds": run["generate_seconds"],
            "truncated_replies": run["truncated_replies"],
            "grounded_score": s["grounded_score"]["mean"], "grounded_std": s["grounded_score"]["std"],
            "content_score": s["content_score"]["mean"], "mean_output_tokens": s["mean_output_tokens"]["mean"],
            "latency_mean_seconds": run.get("latency", {}).get("mean_seconds"),
            "latency": run.get("latency"),
            "per_seed_grounded": {k: v["grounded_score"] for k, v in summary["subsets"]["all"]["per_seed"].items()},
        }
        row["rounded"] = {
            "grounded_score": rnd(row["grounded_score"], 1, up=not tuned),
            "content_score": rnd(row["content_score"], 1, up=not tuned),
            "mean_output_tokens": rnd(row["mean_output_tokens"], 1, up=tuned),
            "latency_mean_seconds": rnd(row["latency_mean_seconds"], 2, up=tuned),
        }
        out["steps"][step] = row
    for pair in args.bootstrap:
        base, ours = pair.split(":")
        report = json.loads((job / f"bootstrap_{base}_vs_{ours}.json").read_text())
        rows = {}
        for metric in ("grounded_score", "content_score", "mean_output_tokens"):
            m = report["metrics"][metric]
            up = metric == "mean_output_tokens"
            rows[metric] = {
                "base": m["base"], "ours": m["ours"], "difference": m["difference"], "difference_ci": m["difference_ci"],
                "rounded": [rnd(m["difference"], 1, up)] + [rnd(v, 1, up) for v in m["difference_ci"]],
            }
        out["bootstrap"][pair] = {"items": report["items"], "bundles": report["bundles"], "draws": report["draws"],
                                  "seed": report["seed"], "base_seeds": report["base_seeds"],
                                  "ours_seeds": report["ours_seeds"], "metrics": rows}
    (job / "gpu-dec9-summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
