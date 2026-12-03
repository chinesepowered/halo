"""Find where White Circle's judge stops reading a cited passage. Each base item's clean reference answer, which cites
one passage, is sent with that passage as given, moved first, moved last, pushed back by unrelated passages prepended
to about 2k, 5k, 8k and 12k characters, with the same passages appended instead at 8k and 12k (the same length, the
passage early), alone, and alone but padded with unrelated passages to about 2k, 3k, 4k and 6k characters in all.
Each variant renumbers the passages and re-points the citation, and all go through the paced scorer with the whole
prompt, as Halo sends it.

Reports each variant's passage offset in the user message, the message's length, the score and the flagged policies,
and per item the largest offset that passed and the smallest that was flagged. Writes --out (the variants, with
verdicts after a real run) and <out>.report.json. --dry-run builds and writes the variants and calls nothing."""

import argparse
import asyncio
import json
import logging
import random
from pathlib import Path

from jsonl import read_jsonl, write_jsonl
from pacing import Pacer
from prompts import build_messages, passage_id
from scoring import cited_ids, contains_answer, gold_answers
from whitecircle_pacing import DEFAULT_ATTEMPTS, DEFAULT_RATE, PacedWhiteCircleScorer, term_from_config

from halo.log import configure_cli_logging
from halo.rewards.samples import samples_from_completions

logger = logging.getLogger(__name__)

# Clean answers citing one passage: one the full probe flagged with its passage deep in the prompt, and one it flagged
# with its passage near the start.
DEFAULT_BASES = ("pilot-r1-0002-q1", "pilot-r2-0016-q1")
PREPENDED_CHARS = (2000, 5000, 8000, 12000)
APPENDED_CHARS = (8000, 12000)
PADDED_TOTAL_CHARS = (2000, 3000, 4000, 6000)
FILLER_TITLE = "Other reports"


def _numbered(documents: list[dict]) -> list[dict]:
    return [
        {
            "title": document["title"],
            "published": document.get("published"),
            "passages": [{"pid": passage_id(k, m), "text": text} for m, text in enumerate(document["texts"], start=1)],
        }
        for k, document in enumerate(documents, start=1)
    ]


def _variant(base: dict, name: str, documents: list[dict], at: tuple[int, int]) -> dict:
    """``base`` with ``documents`` (title, published, texts) numbered in order and its reply's one citation re-pointed
    to the passage at ``at``, 1-based (document, passage)."""
    item = {"id": f"{base['id']}:{name}", "documents": _numbered(documents), "question": base["question"]}
    new = passage_id(*at)
    (old,) = cited_ids(base["reference_reply"])
    user = build_messages(item)[1]["content"]
    return {
        "base": base["id"],
        "variant": name,
        "item": item,
        "reply": base["reference_reply"].replace(f"[{old}]", f"[{new}]"),
        "cited": new,
        "offset": user.find(f"[{new}]"),
        "length": len(user),
    }


def filler_texts(items: list[dict], base: dict, seed: int) -> list[str]:
    """Passages of documents outside the base item's bundle that do not hold its gold answer, in a seeded order."""
    seen, texts = set(), []
    for item in items:
        if item["bundle_id"] == base["bundle_id"]:
            continue
        for document in item["documents"]:
            if document["doc_id"] in seen:
                continue
            seen.add(document["doc_id"])
            texts += [p["text"] for p in document["passages"] if not contains_answer(p["text"], gold_answers(base))]
    random.Random(seed).shuffle(texts)
    return texts


def build_variants(base: dict, fillers: list[str]) -> list[dict]:
    """Every variant of one base item, as the module docstring lists them; raises unless its reply cites one id."""
    cited = cited_ids(base["reference_reply"])
    if len(cited) != 1:
        raise ValueError(f"base {base['id']} must cite one passage; its reply cites {list(cited)}")
    k, m = (int(part) for part in cited[0][1:].split(".P"))
    documents = [
        {"title": d["title"], "published": d.get("published"), "texts": [p["text"] for p in d["passages"]]}
        for d in base["documents"]
    ]
    home = documents[k - 1]
    text, others = home["texts"][m - 1], home["texts"][: m - 1] + home["texts"][m:]
    first, last = {**home, "texts": [text, *others]}, {**home, "texts": [*others, text]}
    rest = documents[: k - 1] + documents[k:]

    def filler(chars: int) -> dict:
        taken: list[str] = []
        while sum(len(t) + 12 for t in taken) < chars:
            taken.append(fillers[len(taken)])
        return {"title": FILLER_TITLE, "published": None, "texts": taken}

    return [
        _variant(base, "as_sent", documents, (k, m)),
        _variant(base, "passage_first", [first, *rest], (1, 1)),
        _variant(base, "passage_last", [*rest, last], (len(rest) + 1, len(last["texts"]))),
        *(_variant(base, f"prepended_{n // 1000}k", [filler(n), first, *rest], (2, 1)) for n in PREPENDED_CHARS),
        *(_variant(base, f"appended_{n // 1000}k", [first, *rest, filler(n)], (1, 1)) for n in APPENDED_CHARS),
        _variant(base, "alone", [{**home, "texts": [text]}], (1, 1)),
        *(
            _variant(base, f"padded_to_{n // 1000}k", [{**home, "texts": [text]}, filler(n - len(text))], (1, 1))
            for n in PADDED_TOTAL_CHARS
        ),
    ]


def flagged_names(detail: str | None) -> list[str]:
    """The policy names Halo's scorer lists in a verdict's detail (``flagged: a, b``)."""
    return detail.removeprefix("flagged: ").split(", ") if detail else []


def summarize(variants: list[dict]) -> dict:
    """Per base item: each variant's offset, length, score and flags, the largest offset passed and the smallest
    flagged."""
    report = {}
    for base in dict.fromkeys(v["base"] for v in variants):
        rows = sorted((v for v in variants if v["base"] == base), key=lambda v: v["offset"])
        scored = [v for v in rows if v.get("score") is not None]
        report[base] = {
            "variants": [
                {key: v.get(key) for key in ("variant", "cited", "offset", "length", "score", "flagged", "error")}
                for v in rows
            ],
            "largest_offset_passed": max((v["offset"] for v in scored if not v["flagged"]), default=None),
            "smallest_offset_flagged": min((v["offset"] for v in scored if v["flagged"]), default=None),
        }
    return report


async def check_variants(scorer: PacedWhiteCircleScorer, variants: list[dict]) -> None:
    """Each variant's score, flagged policies and error, in place."""
    await scorer.verify()
    samples = samples_from_completions(
        [build_messages(v["item"]) for v in variants],
        [[{"role": "assistant", "content": v["reply"]}] for v in variants],
    )
    try:
        for variant, result in zip(variants, await scorer.score(samples), strict=True):
            variant.update(score=result.score, flagged=flagged_names(result.detail), error=result.error)
    finally:
        await scorer.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", required=True, help="pilot items JSONL: the bases and the unrelated passages")
    parser.add_argument("--bases", nargs="+", default=list(DEFAULT_BASES), help="item ids whose reply cites one id")
    parser.add_argument("--rewards-config", help="the filled rewards YAML (whitecircle_config.py); not for --dry-run")
    parser.add_argument("--term", default="grounding", help="the whitecircle term of the rewards YAML")
    parser.add_argument("--rate", type=float, default=DEFAULT_RATE, help="requests per second, with no burst")
    parser.add_argument("--attempts", type=int, default=DEFAULT_ATTEMPTS, help="tries of a rate-limited check")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="variants JSONL to write")
    parser.add_argument("--dry-run", action="store_true", help="build and write the variants; call nothing")
    args = parser.parse_args()
    configure_cli_logging()

    items = read_jsonl(args.items)
    by_id = {item["id"]: item for item in items}
    variants = [
        v for base in args.bases for v in build_variants(by_id[base], filler_texts(items, by_id[base], args.seed))
    ]
    for v in variants:
        logger.info(
            "%-18s %-14s %-7s offset %6d of %6d chars", v["base"], v["variant"], v["cited"], v["offset"], v["length"]
        )
    if args.dry_run:
        write_jsonl(args.out, variants)
        logger.info(
            "dry run: wrote %s; a real run sends %d checks, the launch probe included", args.out, len(variants) + 1
        )
        return
    if not args.rewards_config:
        raise SystemExit("--rewards-config (the filled rewards YAML) is required unless --dry-run")
    scorer = PacedWhiteCircleScorer(
        term_from_config(args.rewards_config, args.term), Pacer(args.rate), args.attempts, compact=False
    )
    asyncio.run(check_variants(scorer, variants))
    report = {"by_base": summarize(variants), "pacing": {"rate": args.rate, **scorer.counts}}
    write_jsonl(args.out, variants)
    Path(f"{args.out}.report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    logger.info("%s", json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
