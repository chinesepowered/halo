"""Gather the four runs' seed-0 replies into one file and add the pipeline's deterministic reading of each
(scoring.py): whether it abstains, the ids it cites, the ids its documents lack, its sentences and how many carry a
citation, and the scorer's format check. No gold answer is used.

Usage: python collect_replies.py <grounded code dir> <trial dir> <ft-meta run dir> <ft-hf run dir>
A run dir is what hf_runs.py fetch wrote for one job (base/<model>/replies_seed0.jsonl, tuned/<adapter>/...).
Writes <trial dir>/replies.jsonl (one line per reply, verbatim generations included) and prints a count table."""

import json
import sys
from collections import Counter
from pathlib import Path

code_dir, trial, meta_run, hf_run = sys.argv[1:5]
sys.path.insert(0, code_dir)

from scoring import score_item, sentences  # noqa: E402

RUNS = {
    "ft-meta": {
        "dir": Path(meta_run),
        "base": ("meta-models/Muse-Glimmer-30B", None, None),
        "tuned": (
            "meta-models/Muse-Glimmer-30B",
            "chinesepowered-halo/glimmer-30b-cite-or-abstain",
            "7511728b1bbeb1c71900253762185243b10c3b7c",
        ),
    },
    "ft-hf": {
        "dir": Path(hf_run),
        "base": ("Qwen/Qwen3.5-4B", None, None),
        "tuned": (
            "Qwen/Qwen3.5-4B",
            "chinesepowered-halo/qwen3.5-4b-cite-or-abstain",
            "256c116ebf5f6017cef7c14a9c144131070a0bac",
        ),
    },
}

root = Path(trial)
items = {json.loads(line)["id"]: json.loads(line) for line in (root / "items.jsonl").open(encoding="utf-8")}
rows = []
for entry, spec in RUNS.items():
    for side in ("base", "tuned"):
        model, adapter, adapter_revision = spec[side]
        name = Path(adapter or model).name
        path = spec["dir"] / side / name / "replies_seed0.jsonl"
        replies = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
        if sorted(r["id"] for r in replies) != sorted(items):
            raise SystemExit(f"{path} does not hold one reply per item")
        for reply in replies:
            item = items[reply["id"]]
            score = score_item(item, reply["answer"], reply.get("output_tokens"))
            units = [] if score.abstained else sentences(reply["answer"] or "")
            rows.append(
                {
                    "id": reply["id"],
                    "entry": entry,
                    "side": side,
                    "model": model,
                    "adapter": adapter,
                    "adapter_revision": adapter_revision,
                    "bundle": "fallback" if item.get("fallback") else "registered",
                    "question": item["question"],
                    "answer": reply["answer"],
                    "reasoning": reply["reasoning"],
                    "generated": reply["generated"],
                    "turn_prefix": reply["turn_prefix"],
                    "finish_reason": reply["finish_reason"],
                    "prompt_tokens": reply["prompt_tokens"],
                    "output_tokens": reply["output_tokens"],
                    "check": {
                        "answered": score.answered,
                        "abstained": score.abstained,
                        "abstained_anywhere": score.abstained_anywhere,
                        "cited": list(score.cited),
                        "invalid_cited": list(score.invalid_cited),
                        "sentences": len(units),
                        "cited_sentences": score.cited_sentences,
                        "every_sentence_cited": bool(units) and score.cited_sentences == len(units),
                        "format_ok": score.format_ok,
                    },
                }
            )
order = {qid: n for n, qid in enumerate(items)}
rows.sort(key=lambda r: (r["entry"] != "ft-meta", r["side"] != "base", order[r["id"]]))
with (root / "replies.jsonl").open("w", encoding="utf-8") as handle:
    handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

table = Counter()
for r in rows:
    key = (r["entry"], r["side"])
    c = r["check"]
    table[key, "replies"] += 1
    table[key, "abstained"] += c["abstained"]
    table[key, "answered"] += c["answered"] and not c["abstained"]
    table[key, "no answer text"] += not c["answered"]
    table[key, "every sentence cited, ids real"] += (
        c["answered"] and not c["abstained"] and c["every_sentence_cited"] and not c["invalid_cited"]
    )
    table[key, "invalid ids"] += bool(c["invalid_cited"])
    table[key, "format_ok"] += c["format_ok"]
    table[key, "truncated"] += r["finish_reason"] == "length"
keys = sorted({k for k, _ in table}, key=lambda k: (k[0] != "ft-meta", k[1] != "base"))
names = ["replies", "answered", "abstained", "no answer text", "every sentence cited, ids real", "invalid ids", "format_ok", "truncated"]
print(f"{'':32}" + "".join(f"{e + ' ' + s:>16}" for e, s in keys))
for name in names:
    print(f"{name:32}" + "".join(f"{table[k, name]:>16}" for k in keys))
