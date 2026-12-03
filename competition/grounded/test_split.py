"""Split assignment, deduplication and bundling of documents.

Run: python -m pytest competition/grounded/test_split.py
"""

from types import SimpleNamespace

from prompts import passage_id
from split import Units, build_bundles, build_hard_bundles, dedupe_within, drop_overlap_with_heldout, drop_stale

BUDGET = 400
WORDS = "council budget transit library school water housing park road clinic museum harbor".split()


class WordTokenizer:
    """One token per whitespace-separated word."""

    def encode(self, text: str) -> SimpleNamespace:
        return SimpleNamespace(ids=text.split())


def _doc(n: int, passages: int, words: int = 40, topic: int | None = None) -> dict:
    vocab = WORDS[(topic if topic is not None else n) % len(WORDS)]
    text = [" ".join(f"{vocab}{n}x{m}w{i}" for i in range(words)) for m in range(passages)]
    return {
        "doc_id": f"doc{n}",
        "title": f"Title {n}",
        "url": f"https://e.com/{n}",
        "published": "2026-11-20",
        "category": "local",
        "passages": text,
    }


def test_units_fit_the_budget_in_every_round():
    docs = [_doc(0, 4), _doc(1, 9), _doc(2, 14), _doc(3, 20)]
    units = Units(docs, WordTokenizer(), BUDGET)
    for offset in (0.0, 0.5):
        cut = units.cut(offset)
        assert all(u["tokens"] <= BUDGET for u in cut)
        for doc in docs:
            spans = sorted((u["start"], u["end"]) for u in cut if u["doc_id"] == doc["doc_id"])
            assert spans[0][0] == 0 and all(a[1] == b[0] for a, b in zip(spans, spans[1:], strict=False))


def test_bundles_renumber_passages_and_pair_documents_differently_each_round():
    docs = [_doc(n, 3, words=30) for n in range(8)]
    bundles = build_bundles(docs, "train", 2, WordTokenizer(), BUDGET, seed=0, sizes=[0.0, 1.0, 0.0])
    pairs_by_round: dict[int, set] = {1: set(), 2: set()}
    for bundle in bundles:
        assert bundle["tokens"] <= BUDGET
        ids = [d["doc_id"] for d in bundle["documents"]]
        assert len(ids) == len(set(ids))
        for k, doc in enumerate(bundle["documents"], 1):
            assert [p["pid"] for p in doc["passages"]] == [
                passage_id(k, m) for m in range(1, len(doc["passages"]) + 1)
            ]
        if len(ids) == 2:
            pairs_by_round[bundle["round"]].add(frozenset(ids))
    assert pairs_by_round[1] and not pairs_by_round[1] & pairs_by_round[2]


def test_dedupe_within_drops_the_later_copy_and_repeated_titles():
    original = _doc(0, 5)
    copy = original | {"doc_id": "copy", "url": "https://other.com/0", "title": "Copy title"}
    retitled = _doc(1, 5) | {"title": "Title 0"}
    kept, dropped = dedupe_within([original, copy, retitled, _doc(2, 5)], threshold=0.5)
    assert [d["doc_id"] for d in kept] == ["doc0", "doc2"]
    assert [d["reason"].split(":")[0] for d in dropped] == ["near_duplicate_of", "same_title_as"]


def test_train_drops_documents_that_repeat_or_retell_a_heldout_document():
    held = [_doc(0, 5), _doc(1, 5)]
    repeat = held[0] | {"doc_id": "t0", "url": "https://mirror.com/0", "title": "Mirror"}
    retell = _doc(7, 5, topic=1) | {"doc_id": "t1", "title": "Other angle"}
    retell["passages"] = [p.replace("doc7", "doc1") for p in held[1]["passages"][:3]] + retell["passages"][3:]
    fresh = _doc(5, 5) | {"doc_id": "t2"}
    kept, dropped, _ = drop_overlap_with_heldout([repeat, retell, fresh], held, jaccard=0.2, cosine=0.5)
    assert [d["doc_id"] for d in kept] == ["t2"]
    assert {d["doc_id"] for d in dropped} == {"t0", "t1"}


def test_drop_stale_keeps_only_documents_with_recent_dates_and_appended_bundles_number_on():
    fresh = _doc(0, 4) | {"passages": ["Approved on Nov. 20, 2026.", *_doc(0, 3)["passages"]]}
    stale = _doc(1, 4) | {"passages": ["The 2024 survey found more.", *_doc(1, 3)["passages"]]}
    kept, dropped = drop_stale([fresh, stale])
    assert [d["doc_id"] for d in kept] == ["doc0"] and dropped[0]["reason"] == "stale_content"
    bundles = build_bundles(kept, "train", 1, WordTokenizer(), BUDGET, seed=0, sizes=[1.0, 0.0, 0.0], first_index=7)
    assert [b["bundle_id"] for b in bundles] == ["train-r1-0007"]


def test_hard_bundle_partner_shares_a_rare_entity_and_distractors_fill_the_bundle():
    docs = [_doc(n, 4) for n in range(7)]
    docs[1]["passages"] = docs[0]["passages"][1:3] + docs[1]["passages"][2:]  # close in words, no shared entity
    docs[0]["passages"][0] += " The plant was built by Acme Robotics in Ohio, a deal Acme Robotics confirmed."
    docs[5]["passages"][1] += " Shares of Acme Robotics rose after the Ohio deal with Acme Robotics."
    bundles = build_hard_bundles(docs[:1], docs, docs, "hard_train", WordTokenizer(), budget=3000, seed=0)
    (bundle,) = bundles
    position = {d["doc_id"]: f"D{k}" for k, d in enumerate(bundle["documents"], 1)}
    assert bundle["focus"] == [position["doc0"], position["doc5"]]
    assert "acme robotics" in bundle["shared_entities"] and 4 <= len(bundle["documents"]) <= 5
