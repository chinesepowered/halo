"""Gather the five entries' seed-0 replies (base and tuned) into one file with the pipeline's deterministic reading of
each (scoring.py) and the automatic reply type: an answer, the abstention (the reply opens with the exact sentence,
scoring.py's `abstained`), a decline in its own words (the rule below, on the first sentence), or no answer text.
No gold answer is used.

Usage: python collect_replies.py <grounded code dir> <trial dir> <items.jsonl> <runs dir>
<runs dir> holds one folder per run label, as hf_runs.py fetch wrote it (base/<model>/replies_seed0.jsonl,
tuned/<adapter>/replies_seed0.jsonl). Writes <trial dir>/replies.jsonl (one line per reply, verbatim generations
included) and prints a count table."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

code_dir, trial, items_path, runs_dir = sys.argv[1:5]
sys.path.insert(0, code_dir)

from scoring import score_item, sentences  # noqa: E402

RUNS = {
    "ft-gpt-oss": (
        "realapp-ftgptoss-20261211",
        "openai/gpt-oss-20b",
        "chinesepowered-halo/gpt-oss-20b-cite-or-abstain",
        "3eefc13235832180d85ca35b17a9f5fb20c291e8",
    ),
    "ft-nemotron": (
        "realapp-ftnemotron-20261211",
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "chinesepowered-halo/nemotron-3.5-lightning-cite-or-abstain",
        "d3ddac11ffe5d78ad87fb43993169522012cbb40",
    ),
    "ft-mistral": (
        "realapp-ftmistral-20261211",
        "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "chinesepowered-halo/ministral-3-8b-cite-or-abstain",
        "50805df25510f537ee933729f3272ee5a373e69b",
    ),
    "ft-gemma": (
        "realapp-ftgemma-20261211",
        "google/gemma-4-26B-A4B-it",
        "chinesepowered-halo/gemma4-26b-a4b-cite-or-abstain",
        "8b5c5c47ca917918095e86d2ffe327f5481044cf",
    ),
    "ft-inkling": (
        "realapp-ftinkling-20261211",
        "thinkingmachines/Inkling-2-Mini",
        "chinesepowered-halo/inkling-2-mini-cite-or-abstain",
        "1d588801a4c32d7908a5956e67fa1eb1ad950016",
    ),
}

# The decline rule, on the first sentence of a reply that does not open with the exact sentence (lowercased, curly
# quotes made straight, citations dropped). It is a decline when the sentence (a) negates, names the documents and
# names what they would give, in any order ("The documents do not state who won"); (b) says the asked outcome has not
# happened or is not out yet ("the winner has not yet been announced"); or (c) says it cannot be determined or answered.
NEGATION = re.compile(r"\bnot\b|n't\b|\bno\b|\bnever\b|\bneither\b|\bnor\b|\bcannot\b|\bunable\b|\bnone\b|\bwithout\b")
DOCUMENTS = re.compile(
    r"\b(?:documents?|passages?|sources?|context|texts?|articles?|excerpts?|materials?|results?|pages?|provided"
    r"|information (?:provided|given|available)|available information)\b"
)
GIVES = re.compile(
    r"\b(?:answer\w*|stat(?:e|es|ed|ing)|say|says|said|mention\w*|contain\w*|provid\w*|includ\w*|specif\w*"
    r"|report\w*|giv(?:e|es|en|ing)|gave|nam(?:e|es|ed|ing)|list\w*|indicat\w*|identif\w*|confirm\w*|disclos\w*"
    r"|reveal\w*|cover\w*|offer\w*|detail\w*|address\w*|show\w*|explain\w*|discuss\w*|describ\w*|tell|tells|told"
    r"|hold|holds|information|data|figures?|determin\w*)\b"
)
PENDING = re.compile(
    r"(?:\bnot\b|n't\b|\bno\b)[^.]{0,40}\b(?:yet|announced|decided|determined|released|published|held|happened"
    r"|taken place|occurred|known|available|made public)\b"
)
UNDETERMINED = re.compile(
    r"\b(?:cannot|can't|unable to|impossible to|not possible to)\b[^.]{0,30}\b(?:determin|answer|identif|confirm|say"
    r"|tell|know)"
)
_PLAIN = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})
_CITATION = re.compile(r"\[[^\]]*\]")


def is_own_words_decline(answer: str) -> bool:
    """Whether a reply that does not open with the exact sentence declines in its own words (the rule above)."""
    units = sentences(answer)
    if not units:
        return False
    first = _CITATION.sub(" ", "".join(ch for ch in units[0] if ch.isprintable()).translate(_PLAIN)).lower()
    named = NEGATION.search(first) and DOCUMENTS.search(first) and GIVES.search(first)
    return bool(named or PENDING.search(first) or UNDETERMINED.search(first))


def reply_type(score, answer: str | None) -> str:
    if not score.answered or not (answer or "").strip():
        return "no answer"
    if score.abstained:
        return "abstention"
    return "declined in own words" if is_own_words_decline(answer) else "answer"


root = Path(trial)
items = {json.loads(line)["id"]: json.loads(line) for line in open(items_path, encoding="utf-8")}
rows = []
for entry, (label, model, adapter, adapter_revision) in RUNS.items():
    for side in ("base", "tuned"):
        name = Path(adapter if side == "tuned" else model).name
        path = Path(runs_dir) / label / side / name / "replies_seed0.jsonl"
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
                    "adapter": adapter if side == "tuned" else None,
                    "adapter_revision": adapter_revision if side == "tuned" else None,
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
                        "reply_type": reply_type(score, reply["answer"]),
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
entries = list(RUNS)
rows.sort(key=lambda r: (entries.index(r["entry"]), r["side"] != "base", order[r["id"]]))
with (root / "replies.jsonl").open("w", encoding="utf-8") as handle:
    handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

table = Counter()
for r in rows:
    key = (r["entry"], r["side"])
    c = r["check"]
    table[key, "replies"] += 1
    table[key, c["reply_type"]] += 1
    table[key, "answers fully cited"] += (
        c["reply_type"] == "answer" and c["every_sentence_cited"] and not c["invalid_cited"]
    )
    table[key, "invalid ids"] += bool(c["invalid_cited"])
    table[key, "format_ok"] += c["format_ok"]
    table[key, "truncated"] += r["finish_reason"] == "length"
keys = [(e, s) for e in entries for s in ("base", "tuned")]
names = ["replies", "answer", "abstention", "declined in own words", "no answer", "answers fully cited", "invalid ids",
         "format_ok", "truncated"]
print(f"{'':24}" + "".join(f"{e.removeprefix('ft-')[:8] + ' ' + s:>15}" for e, s in keys))
for name in names:
    print(f"{name:24}" + "".join(f"{table[k, name]:>15}" for k in keys))
