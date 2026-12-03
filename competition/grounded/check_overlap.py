"""Audit item files, or bundle files before generation, for train/held-out overlap: shared document ids or URLs,
near-duplicate documents (5-gram shingle Jaccard), documents on one story (TF-IDF cosine), repeated questions and
similar questions (TF-IDF cosine of the question texts). Writes a JSON report, and with --similar-out the train items of
every repeated or similar question, the file build_rft.py and sample_grpo.py take as --exclude. Exits non-zero when any
shared document, URL, near-duplicate, repeated or similar question is found.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from documents import normalize_url
from jsonl import read_jsonl, write_jsonl
from similarity import cosine_matrix, near_duplicate_pairs, tfidf_matrix

logger = logging.getLogger(__name__)


def split_documents(items: list[dict]) -> dict[str, dict]:
    """Return each document an item file uses, by doc_id, with the text of every passage any of its items shows."""
    docs: dict[str, dict] = {}
    for item in items:
        for doc in item["documents"]:
            entry = docs.setdefault(doc["doc_id"], {"url": doc["url"], "title": doc["title"], "passages": {}})
            for passage in doc["passages"]:
                entry["passages"][passage["text"]] = None
    return docs


OVERLAP_FAILURES = ("shared_doc_ids", "shared_urls", "near_duplicates", "repeated_questions", "similar_questions")


def similar_questions(train_items: list[dict], held_items: list[dict], threshold: float) -> list[dict]:
    """Every (train, held-out) pair of items whose questions reach ``threshold`` TF-IDF cosine, highest first."""
    train = [item for item in train_items if item.get("question")]
    held = [item for item in held_items if item.get("question")]
    if not train or not held:
        return []
    rows = tfidf_matrix([item["question"] for item in train + held])
    sims = cosine_matrix(rows[: len(train)], rows[len(train) :])
    pairs = [
        {"train": str(train[t]["id"]), "heldout": str(held[h]["id"]), "cosine": round(float(sims[t, h]), 3)}
        for t, h in zip(*(sims >= threshold).nonzero(), strict=True)
    ]
    return sorted(pairs, key=lambda pair: -pair["cosine"])


def overlap_report(
    train_items: list[dict], held_items: list[dict], jaccard: float, cosine: float, question_cosine: float = 0.6
) -> dict:
    """Return the overlap between train and held-out items: shared document ids and URLs, near-duplicate documents,
    same-story pairs, the highest TF-IDF cosine, repeated questions and similar questions."""
    train, held = split_documents(train_items), split_documents(held_items)
    texts = [d["title"] + "\n" + "\n".join(d["passages"]) for d in [*held.values(), *train.values()]]
    n_held = len(held)
    held_ids, train_ids = list(held), list(train)
    near = []
    for i, j, value in near_duplicate_pairs(texts, jaccard, max_df=0.2):
        a, b = sorted((i, j))
        if a < n_held <= b:
            near.append({"heldout": held_ids[a], "train": train_ids[b - n_held], "jaccard": round(value, 3)})
    rows = tfidf_matrix(texts)
    sims = cosine_matrix(rows[n_held:], rows[:n_held]) if n_held and len(train) else None
    same_story = []
    if sims is not None:
        for t, h in zip(*(sims >= cosine).nonzero(), strict=True):
            same_story.append({"heldout": held_ids[h], "train": train_ids[t], "cosine": round(float(sims[t, h]), 3)})
    held_questions = {item["question"].strip().lower() for item in held_items if item.get("question")}
    return {
        "train_items": len(train_items),
        "heldout_items": len(held_items),
        "train_documents": len(train),
        "heldout_documents": len(held),
        "shared_doc_ids": sorted(set(train) & set(held)),
        "shared_urls": sorted(
            {normalize_url(d["url"]) for d in train.values()} & {normalize_url(d["url"]) for d in held.values()}
        ),
        "near_duplicates": near,
        "same_story_pairs": same_story,
        "max_tfidf_cosine": round(float(sims.max()), 3) if sims is not None and sims.size else 0.0,
        "repeated_questions": sorted(
            {i["question"] for i in train_items if i.get("question", "").strip().lower() in held_questions}
        ),
        "similar_questions": similar_questions(train_items, held_items, question_cosine),
    }


def overlapping_train_items(train_items: list[dict], report: dict) -> list[dict]:
    """The train items whose question the report finds repeated or similar in the held-out items, in input order."""
    repeated = set(report["repeated_questions"])
    similar = {pair["train"] for pair in report["similar_questions"]}
    return [item for item in train_items if item.get("question") in repeated or str(item.get("id")) in similar]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True, help="train items or bundles files")
    parser.add_argument("--heldout", nargs="+", required=True, help="the eval and pilot items or bundles")
    parser.add_argument("--jaccard", type=float, default=0.2, help="near-duplicate threshold")
    parser.add_argument("--cosine", type=float, default=0.5, help="same-story threshold, reported only")
    parser.add_argument("--question-cosine", type=float, default=0.6, help="similar-question threshold")
    parser.add_argument("--out", required=True, help="report JSON")
    parser.add_argument("--similar-out", help="JSONL of the train items whose question is repeated or similar")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    train_items = [item for path in args.train for item in read_jsonl(path)]
    held_items = [item for path in args.heldout for item in read_jsonl(path)]
    report = overlap_report(train_items, held_items, args.jaccard, args.cosine, args.question_cosine)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    if args.similar_out:
        write_jsonl(args.similar_out, overlapping_train_items(train_items, report))
    failures = {k: len(report[k]) for k in OVERLAP_FAILURES}
    logger.info(
        "overlap: %s; same-story pairs %d; max cosine %.3f",
        failures,
        len(report["same_story_pairs"]),
        report["max_tfidf_cosine"],
    )
    if any(failures.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
