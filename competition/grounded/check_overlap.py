"""Audit item files, or bundle files before generation, for train/held-out overlap: shared document ids or URLs,
near-duplicate documents (5-gram shingle Jaccard), documents on one story (TF-IDF cosine) and repeated questions.
Writes a JSON report and exits non-zero when any shared document, URL, near-duplicate or repeated question is found.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

from documents import normalize_url
from jsonl import read_jsonl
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


OVERLAP_FAILURES = ("shared_doc_ids", "shared_urls", "near_duplicates", "repeated_questions")


def overlap_report(train_items: list[dict], held_items: list[dict], jaccard: float, cosine: float) -> dict:
    """Return the overlap between train and held-out items: shared document ids and URLs, near-duplicate documents,
    same-story pairs, the highest TF-IDF cosine and repeated questions."""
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", required=True, help="train items or bundles files")
    parser.add_argument("--heldout", nargs="+", required=True, help="the eval and pilot items or bundles")
    parser.add_argument("--jaccard", type=float, default=0.2, help="near-duplicate threshold")
    parser.add_argument("--cosine", type=float, default=0.5, help="same-story threshold, reported only")
    parser.add_argument("--out", required=True, help="report JSON")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    train_items = [item for path in args.train for item in read_jsonl(path)]
    held_items = [item for path in args.heldout for item in read_jsonl(path)]
    report = overlap_report(train_items, held_items, args.jaccard, args.cosine)
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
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
