"""Assign crawled documents to the pilot, eval and train splits and group each split's documents into bundles.

Pilot and eval documents come only from the eval crawl pass, train documents only from the train pass. Each split is
built in its own step, pilot, then eval, then train, and drops any document that repeats (shingle Jaccard), retells
(TF-IDF cosine) or shares a title or URL with a document of a split built before it.
A bundle holds 1-3 documents, preferring documents on a shared topic, and renders under --budget tokens; a document
longer than that enters as contiguous excerpts. Each round uses every document of the split once, so a split built
in two rounds shows each document in two bundles with different companions or excerpt boundaries.
Documents whose own words name only years before 2026 (documents.is_fresh) are dropped first. Writes documents_<split>.jsonl,
bundles_<split>.jsonl and split_report_<split>.json; an existing split is kept unless --force, and --append adds the
train documents crawled since the last train run as new bundles after the existing ones.
"""

import argparse
import json
import logging
import math
import random
import re
from pathlib import Path

import numpy as np
from documents import is_fresh
from jsonl import read_jsonl, write_jsonl
from prompts import passage_id, render_documents
from similarity import cosine_matrix, named_entities, near_duplicate_pairs, shared_rare_entities, tfidf_matrix
from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

GLIMMER = "meta-models/Muse-Glimmer-30B"
GLIMMER_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
QUESTION_ALLOWANCE = 80
# Hard splits: the split whose documents are the focus and the bridge partners, and the splits that supply
# distractors.
HARD_SOURCES = {
    "hard_pilot": ("pilot", ["pilot", "eval"]),
    "hard_eval": ("eval", ["pilot", "eval"]),
    "hard_train": ("train", ["train"]),
}


def load_tokenizer(spec: str) -> Tokenizer:
    """Return the tokenizer at a local tokenizer.json path, else the pinned Glimmer release's from the hub."""
    path = Path(spec)
    if path.is_dir():
        path = path / "tokenizer.json"
    if path.is_file():
        return Tokenizer.from_file(str(path))
    return Tokenizer.from_pretrained(spec, revision=GLIMMER_REVISION)


def doc_text(doc: dict) -> str:
    return f"{doc['title']}\n" + "\n".join(doc["passages"])


def _title_key(title: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", title.lower()))


def drop_stale(docs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Drop documents whose own words name only years before the freshness year (documents.is_fresh); return
    (kept, dropped)."""
    fresh = [is_fresh(d["title"], d["passages"], d["url"]) for d in docs]
    kept = [d for d, ok in zip(docs, fresh, strict=True) if ok]
    dropped = [
        {"doc_id": d["doc_id"], "url": d["url"], "reason": "stale_content"}
        for d, ok in zip(docs, fresh, strict=True)
        if not ok
    ]
    return kept, dropped


def dedupe_within(docs: list[dict], threshold: float) -> tuple[list[dict], list[dict]]:
    """Drop the later of every near-duplicate pair or repeated title; return (kept, dropped with reasons)."""
    drop: dict[int, str] = {}
    for i, j, jaccard in near_duplicate_pairs([doc_text(d) for d in docs], threshold):
        drop.setdefault(max(i, j), f"near_duplicate_of:{docs[min(i, j)]['doc_id']}:{jaccard:.2f}")
    seen: dict[str, int] = {}
    for i, doc in enumerate(docs):
        key = _title_key(doc["title"])
        if key in seen and i not in drop:
            drop[i] = f"same_title_as:{docs[seen[key]]['doc_id']}"
        seen.setdefault(key, i)
    kept = [d for i, d in enumerate(docs) if i not in drop]
    dropped = [{"doc_id": docs[i]["doc_id"], "url": docs[i]["url"], "reason": r} for i, r in sorted(drop.items())]
    return kept, dropped


def drop_overlap_with_heldout(train: list[dict], heldout: list[dict], jaccard: float, cosine: float):
    """Drop train documents that repeat, retell, or share a title or URL with a held-out document."""
    texts = [doc_text(d) for d in heldout + train]
    n_held = len(heldout)
    drop: dict[int, str] = {}
    for i, j, value in near_duplicate_pairs(texts, jaccard, max_df=0.2):
        a, b = sorted((i, j))
        if a < n_held <= b:
            drop.setdefault(b - n_held, f"repeats_heldout:{heldout[a]['doc_id']}:{value:.2f}")
    rows = tfidf_matrix(texts)
    sims = cosine_matrix(rows[n_held:], rows[:n_held])
    for t, h in zip(*np.nonzero(sims >= cosine), strict=True):
        drop.setdefault(int(t), f"retells_heldout:{heldout[h]['doc_id']}:{sims[t, h]:.2f}")
    held_titles = {_title_key(d["title"]): d["doc_id"] for d in heldout}
    held_urls = {d["url"]: d["doc_id"] for d in heldout}
    for t, doc in enumerate(train):
        if _title_key(doc["title"]) in held_titles:
            drop.setdefault(t, f"same_title_as:{held_titles[_title_key(doc['title'])]}")
        if doc["url"] in held_urls:
            drop.setdefault(t, f"same_url_as:{held_urls[doc['url']]}")
    kept = [d for i, d in enumerate(train) if i not in drop]
    dropped = [{"doc_id": train[i]["doc_id"], "url": train[i]["url"], "reason": r} for i, r in sorted(drop.items())]
    return kept, dropped, sims


class Units:
    """A split's documents cut into units: whole documents, or contiguous excerpts of those over the budget."""

    def __init__(self, docs: list[dict], tokenizer: Tokenizer, budget: int):
        self.docs = {d["doc_id"]: d for d in docs}
        self.tokenizer = tokenizer
        self.budget = budget
        self.passage_tokens = {
            d["doc_id"]: [len(tokenizer.encode(f"[D1.P{m}] {p}").ids) + 2 for m, p in enumerate(d["passages"], 1)]
            for d in docs
        }

    def header_tokens(self, doc: dict) -> int:
        return len(self.tokenizer.encode(f"Document D1: {doc['title']}\nPublished: {doc['published']}").ids) + 2

    def leading(self, doc_id: str, cap: int) -> dict:
        """Return the unit of a document's leading passages within `cap` tokens, its first three at least."""
        tokens, used, end = self.passage_tokens[doc_id], self.header_tokens(self.docs[doc_id]), 0
        while end < len(tokens) and (end < 3 or used + tokens[end] <= cap):
            used += tokens[end]
            end += 1
        return {"doc_id": doc_id, "start": 0, "end": end, "tokens": used}

    def cut(self, offset: float) -> list[dict]:
        """Return units for one round; `offset` in [0, 1) shifts where an over-budget document's excerpts start."""
        units = []
        for doc_id, doc in self.docs.items():
            tokens = self.passage_tokens[doc_id]
            head = self.header_tokens(doc)
            if head + sum(tokens) <= self.budget:
                units.append({"doc_id": doc_id, "start": 0, "end": len(tokens), "tokens": head + sum(tokens)})
                continue
            pieces = math.ceil((head + sum(tokens)) / (0.8 * self.budget))
            target = sum(tokens) / pieces
            # A shifted first cut leaves a remainder, so an offset round may take one excerpt more.
            cuts = pieces - 1 if offset == 0 else pieces
            bounds, acc, start = [], 0.0, 0
            shift = offset * target
            for m, t in enumerate(tokens):
                acc += t
                if acc >= target - shift and m + 1 < len(tokens) and len(bounds) < cuts:
                    bounds.append((start, m + 1))
                    start, acc, shift = m + 1, 0.0, 0.0
            bounds.append((start, len(tokens)))
            for a, b in bounds:
                if b - a >= 3:
                    units.append({"doc_id": doc_id, "start": a, "end": b, "tokens": head + sum(tokens[a:b])})
        return units


def bundle_documents(units_used: list[dict], docs: dict[str, dict]) -> list[dict]:
    """Return a bundle's documents with passages renumbered D{k}.P{m} by their position in the bundle."""
    documents = []
    for k, unit in enumerate(units_used, start=1):
        doc = docs[unit["doc_id"]]
        passages = doc["passages"][unit["start"] : unit["end"]]
        documents.append(
            {
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "url": doc["url"],
                "published": doc["published"],
                "category": doc["category"],
                "source_passages": [unit["start"], unit["end"]],
                "passages": [{"pid": passage_id(k, m), "text": t} for m, t in enumerate(passages, start=1)],
            }
        )
    return documents


def build_round(units: list[dict], docs: dict[str, dict], tokenizer, budget, rng, sizes, avoid_pairs) -> list[list]:
    """Group units into bundles of 1-3 from different documents, most-similar first, within the token budget."""
    texts = [
        docs[u["doc_id"]]["title"] + "\n" + " ".join(docs[u["doc_id"]]["passages"][u["start"] : u["end"]])
        for u in units
    ]
    rows = tfidf_matrix(texts) if len(units) > 1 else None
    sims = cosine_matrix(rows, rows) if rows is not None else np.ones((1, 1))
    order = sorted(range(len(units)), key=lambda i: (-units[i]["tokens"], rng.random()))
    free = set(range(len(units)))
    bundles = []
    for seed in order:
        if seed not in free:
            continue
        free.discard(seed)
        members = [seed]
        want = rng.choices([1, 2, 3], weights=sizes)[0]
        while len(members) < want:
            used = sum(units[i]["tokens"] for i in members)
            member_docs = {units[i]["doc_id"] for i in members}
            options = [
                c
                for c in free
                if units[c]["doc_id"] not in member_docs
                and used + units[c]["tokens"] <= budget
                and not any(frozenset((units[c]["doc_id"], d)) in avoid_pairs for d in member_docs)
            ]
            if not options:
                break
            same_category = {docs[units[i]["doc_id"]]["category"] for i in members}
            best = max(
                options,
                key=lambda c: sims[members, c].mean() + 0.1 * (docs[units[c]["doc_id"]]["category"] in same_category),
            )
            members.append(best)
            free.discard(best)
        bundle_units = [units[i] for i in members]
        documents = bundle_documents(bundle_units, docs)
        tokens = len(tokenizer.encode(render_documents(documents)).ids)
        while tokens > budget and len(bundle_units) > 1:
            bundle_units.pop()
            documents = bundle_documents(bundle_units, docs)
            tokens = len(tokenizer.encode(render_documents(documents)).ids)
        while tokens > budget and bundle_units[0]["end"] - bundle_units[0]["start"] > 3:
            bundle_units[0] = bundle_units[0] | {"end": bundle_units[0]["end"] - 1}
            documents = bundle_documents(bundle_units, docs)
            tokens = len(tokenizer.encode(render_documents(documents)).ids)
        bundles.append([bundle_units, documents, tokens])
    return bundles


def build_bundles(
    docs: list[dict], split: str, rounds: int, tokenizer, budget: int, seed: int, sizes, first_index: int = 0
) -> list[dict]:
    """Build `rounds` rounds of bundles numbered from `first_index`; a later round avoids earlier rounds' pairs."""
    rng = random.Random(f"{seed}-{split}-{first_index}")
    by_id = {d["doc_id"]: d for d in docs}
    cutter = Units(docs, tokenizer, budget)
    avoid_pairs: set[frozenset] = set()
    records = []
    for r in range(1, rounds + 1):
        units = cutter.cut(offset=0.0 if r == 1 else 0.5)
        for bundle_units, documents, tokens in build_round(units, by_id, tokenizer, budget, rng, sizes, avoid_pairs):
            ids = [u["doc_id"] for u in bundle_units]
            avoid_pairs.update(frozenset((a, b)) for a in ids for b in ids if a != b)
            records.append(
                {
                    "bundle_id": f"{split}-r{r}-{first_index + len(records):04d}",
                    "split": split,
                    "round": r,
                    "tokens": tokens,
                    "documents": documents,
                }
            )
    return records


def build_hard_bundles(
    focus: list[dict],
    partners: list[dict],
    pool: list[dict],
    split: str,
    tokenizer,
    budget: int,
    seed: int,
    first_index=0,
) -> list[dict]:
    """Build one hard bundle per focus document, numbered from `first_index`: the document; as bridge partner, the
    `partners` document sharing the most rare named entities with it (the most similar one if none shares any); and
    the most similar `pool` documents (same domain first) as distractors, 4-5 documents within `budget` tokens in
    shuffled order. A document that retells the focus story (TF-IDF cosine 0.5 or more) is left out, since it could
    answer a near-miss question. Each bundle names the focus and partner positions and the entities they share."""
    rng = random.Random(f"{seed}-{split}-{first_index}")
    by_id = {d["doc_id"]: d for d in [*pool, *partners, *focus]}
    ids = list(by_id)
    rows = tfidf_matrix([doc_text(by_id[i]) for i in ids])
    sims = cosine_matrix(rows, rows)
    shared = shared_rare_entities([named_entities(doc_text(by_id[i])) for i in ids])
    partner_ids = {d["doc_id"] for d in partners}
    pool_ids = {d["doc_id"] for d in pool}
    cutter = Units(list(by_id.values()), tokenizer, budget)
    records = []
    for doc in sorted(focus, key=lambda d: d["doc_id"]):
        k = ids.index(doc["doc_id"])
        usable = [j for j in range(len(ids)) if j != k and sims[k, j] < 0.5]
        candidates = [j for j in usable if ids[j] in partner_ids]
        if not candidates:
            continue
        partner = max(candidates, key=lambda j: (len(shared[k][j]), sims[k, j]))
        distractors = sorted(
            (j for j in usable if j != partner and ids[j] in pool_ids),
            key=lambda j: (by_id[ids[j]]["category"] != doc["category"], -sims[k, j]),
        )
        units, used = [], 0
        for n, j in enumerate([k, partner, *distractors]):
            unit = cutter.leading(ids[j], 2400 if n == 0 else 1400)
            if used + unit["tokens"] <= budget:
                units.append(unit)
                used += unit["tokens"]
            if len(units) == 5:
                break
        if len(units) < 4 or units[1]["doc_id"] != ids[partner]:
            continue
        order = list(range(len(units)))
        rng.shuffle(order)
        documents = bundle_documents([units[i] for i in order], by_id)
        records.append(
            {
                "bundle_id": f"{split}-{first_index + len(records):04d}",
                "split": split,
                "round": 1,
                "hard": True,
                "focus": [f"D{order.index(0) + 1}", f"D{order.index(1) + 1}"],
                "shared_entities": sorted(shared[k][partner]),
                "tokens": len(tokenizer.encode(render_documents(documents)).ids),
                "documents": documents,
            }
        )
    return records


def pick_pilot(docs: list[dict], count: int, seed: int) -> set[str]:
    """Return `count` document ids spread round-robin over the domain categories."""
    rng = random.Random(f"{seed}-pilot")
    by_category: dict[str, list[str]] = {}
    for doc in sorted(docs, key=lambda d: d["doc_id"]):
        by_category.setdefault(doc["category"], []).append(doc["doc_id"])
    for ids in by_category.values():
        rng.shuffle(ids)
    chosen: list[str] = []
    while len(chosen) < count and any(by_category.values()):
        for ids in by_category.values():
            if ids and len(chosen) < count:
                chosen.append(ids.pop())
    return set(chosen)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crawl-dir", required=True, help="directory holding docs_eval.jsonl and docs_train.jsonl")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--splits", nargs="+", choices=["pilot", "eval", "train", *HARD_SOURCES], required=True)
    parser.add_argument("--tokenizer", default=GLIMMER, help="tokenizer.json path or directory, or a hub id")
    parser.add_argument("--budget", type=int, default=2600 - QUESTION_ALLOWANCE, help="document tokens per bundle")
    parser.add_argument("--hard-budget", type=int, default=6000 - QUESTION_ALLOWANCE, help="tokens per hard bundle")
    parser.add_argument("--stale", help="stale_documents.json: its flagged documents stay out of hard bundles")
    parser.add_argument("--pilot-docs", type=int, default=20)
    parser.add_argument("--rounds", type=json.loads, default={"pilot": 2, "eval": 2, "train": 2})
    parser.add_argument("--sizes", type=float, nargs=3, default=[0.3, 0.45, 0.25], help="weights of 1, 2, 3 docs")
    parser.add_argument("--within-jaccard", type=float, default=0.5)
    parser.add_argument("--cross-jaccard", type=float, default=0.2)
    parser.add_argument("--cross-cosine", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="rebuild a split whose files already exist")
    parser.add_argument(
        "--append", action="store_true", help="train: bundle only documents crawled since the last run"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    crawl, out = Path(args.crawl_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = load_tokenizer(args.tokenizer)

    if "pilot" in args.splits:
        docs, stale = drop_stale(read_jsonl(crawl / "docs_eval.jsonl"))
        docs, dropped = dedupe_within(docs, args.within_jaccard)
        pilot_ids = pick_pilot(docs, args.pilot_docs, args.seed)
        write_split(args, out, tokenizer, "pilot", [d for d in docs if d["doc_id"] in pilot_ids], stale)
    if "eval" in args.splits:
        pilot = read_jsonl(out / "documents_pilot.jsonl")
        docs, stale = drop_stale(read_jsonl(crawl / "docs_eval.jsonl"))
        docs, dropped = dedupe_within(docs, args.within_jaccard)
        docs = [d for d in docs if d["doc_id"] not in {p["doc_id"] for p in pilot}]
        docs, overlap, _ = drop_overlap_with_heldout(docs, pilot, args.cross_jaccard, args.cross_cosine)
        write_split(args, out, tokenizer, "eval", docs, stale + dropped + overlap)
    if "train" in args.splits:
        if not (out / "documents_eval.jsonl").exists():
            raise SystemExit("build the eval split first, so train can be deduplicated against it")
        heldout = read_jsonl(out / "documents_pilot.jsonl") + read_jsonl(out / "documents_eval.jsonl")
        existing = read_jsonl(out / "documents_train.jsonl") if args.append else None
        known = {d["doc_id"] for d in existing or []}
        docs, stale = drop_stale([d for d in read_jsonl(crawl / "docs_train.jsonl") if d["doc_id"] not in known])
        docs, dropped = dedupe_within([*(existing or []), *docs], args.within_jaccard)
        docs = [d for d in docs if d["doc_id"] not in known]
        docs, overlap, sims = drop_overlap_with_heldout(docs, heldout, args.cross_jaccard, args.cross_cosine)
        extra = {"max_tfidf_cosine_to_heldout_kept": round(float(sims[sims < args.cross_cosine].max(initial=0.0)), 3)}
        write_split(args, out, tokenizer, "train", docs, stale + dropped + overlap, extra, existing)
    for split in [s for s in args.splits if s in HARD_SOURCES]:
        path = out / f"bundles_{split}.jsonl"
        if path.exists() and not (args.force or args.append):
            raise SystemExit(f"the {split} split exists; pass --force to rebuild it, or --append to add documents")
        earlier = read_jsonl(path) if args.append else []
        focused = {b["documents"][int(b["focus"][0][1:]) - 1]["doc_id"] for b in earlier}
        flagged = {f["url"] for f in json.loads(Path(args.stale).read_text())["flagged"]} if args.stale else set()
        focus_split, pool_splits = HARD_SOURCES[split]
        partners = [d for d in read_jsonl(out / f"documents_{focus_split}.jsonl") if d["url"] not in flagged]
        focus = [d for d in partners if d["doc_id"] not in focused]
        pool = [d for s in pool_splits for d in read_jsonl(out / f"documents_{s}.jsonl") if d["url"] not in flagged]
        bundles = build_hard_bundles(
            focus, partners, pool, split, tokenizer, args.hard_budget, args.seed, first_index=len(earlier)
        )
        write_jsonl(path, earlier + bundles)
        with_shared = sum(bool(b["shared_entities"]) for b in earlier + bundles)
        report(out, split, partners, earlier + bundles, [], {"bundles_with_shared_entities": with_shared})


def write_split(args, out: Path, tokenizer, split: str, docs, dropped, extra=None, existing=None) -> None:
    """Write a split's documents, bundles and report. Refuses to replace an existing split without --force; with
    `existing` documents (--append) it keeps the split's bundles and numbers the new documents' bundles after them."""
    bundles_path, report_path = out / f"bundles_{split}.jsonl", out / f"split_report_{split}.json"
    if bundles_path.exists() and existing is None and not args.force:
        raise SystemExit(f"the {split} split exists; pass --force to rebuild it, or --append to add documents")
    earlier = read_jsonl(bundles_path) if existing is not None else []
    if existing is not None and report_path.exists():
        dropped = json.loads(report_path.read_text())["dropped_documents"] + dropped
    bundles = build_bundles(
        docs, split, args.rounds[split], tokenizer, args.budget, args.seed, args.sizes, first_index=len(earlier)
    )
    write_jsonl(out / f"documents_{split}.jsonl", [*(existing or []), *docs])
    write_jsonl(bundles_path, earlier + bundles)
    report(out, split, [*(existing or []), *docs], earlier + bundles, dropped, extra)


def report(out: Path, split: str, docs: list[dict], bundles: list[dict], dropped: list[dict], extra=None) -> None:
    """Write a split's counts: documents per category, bundle sizes and token range, and dropped documents."""
    sizes: dict[int, int] = {}
    for bundle in bundles:
        n = len(bundle["documents"])
        sizes[n] = sizes.get(n, 0) + 1
    categories: dict[str, int] = {}
    for doc in docs:
        categories[doc["category"]] = categories.get(doc["category"], 0) + 1
    tokens = [b["tokens"] for b in bundles]
    summary = {
        "split": split,
        "documents": len(docs),
        "documents_by_category": categories,
        "bundles": len(bundles),
        "bundle_sizes": sizes,
        "bundle_tokens": {
            "min": min(tokens, default=0),
            "mean": round(float(np.mean(tokens or [0]))),
            "max": max(tokens, default=0),
        },
        "dropped_documents": dropped,
    } | (extra or {})
    (out / f"split_report_{split}.json").write_text(json.dumps(summary, indent=1) + "\n")
    logger.info(
        "%s: %d documents, %d bundles, sizes %s, tokens %s",
        split,
        len(docs),
        len(bundles),
        sizes,
        summary["bundle_tokens"],
    )


if __name__ == "__main__":
    main()
