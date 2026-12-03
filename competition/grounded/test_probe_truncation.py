"""The truncation probe's variants and summary, offline: python -m pytest competition/grounded/test_probe_truncation.py"""

import probe_truncation as truncation
from prompts import passage_id
from scoring import cited_ids


def _item(item_id: str, bundle: str, texts: list[list[str]], reply: str = "", gold: str = "") -> dict:
    documents = [
        {
            "doc_id": f"{item_id}-{k}",
            "title": f"{bundle} story {k}",
            "passages": [{"pid": passage_id(k, m), "text": text} for m, text in enumerate(passages, start=1)],
        }
        for k, passages in enumerate(texts, start=1)
    ]
    return {
        "id": item_id,
        "bundle_id": bundle,
        "documents": documents,
        "question": "q",
        "gold_answer": gold,
        "reference_reply": reply,
    }


BASE = _item(
    "base",
    "b0",
    [[f"first {n}" for n in range(3)], ["warm", "The fall hunt grows by 14 permits.", "cold"]],
    reply="The fall hunt grows by 14 permits [D2.P2].",
    gold="14 permits",
)
OTHERS = [_item(f"o{n}", f"b{n + 1}", [[f"unrelated text {n}.{m} " * 30 for m in range(20)]]) for n in range(3)]


def _cited_text(variant: dict) -> str:
    (pid,) = cited_ids(variant["reply"])
    return next(p["text"] for d in variant["item"]["documents"] for p in d["passages"] if p["pid"] == pid)


def test_every_variant_cites_the_same_passage_under_its_new_id():
    variants = truncation.build_variants(BASE, truncation.filler_texts([BASE, *OTHERS], BASE, seed=0))
    names = [v["variant"] for v in variants]
    assert names == [
        "as_sent",
        "passage_first",
        "passage_last",
        "prepended_2k",
        "prepended_5k",
        "prepended_8k",
        "prepended_12k",
        "appended_8k",
        "appended_12k",
        "alone",
        "padded_to_2k",
        "padded_to_3k",
        "padded_to_4k",
        "padded_to_6k",
    ]
    assert all(_cited_text(v) == "The fall hunt grows by 14 permits." for v in variants)
    by_name = {v["variant"]: v for v in variants}
    prepended = [by_name[f"prepended_{n}k"]["offset"] for n in (2, 5, 8, 12)]
    assert prepended == sorted(prepended) and prepended[0] >= 2000 and prepended[-1] >= 12000
    assert by_name["appended_12k"]["offset"] == by_name["passage_first"]["offset"]
    assert by_name["appended_12k"]["length"] == by_name["prepended_12k"]["length"]
    assert by_name["passage_last"]["offset"] > by_name["as_sent"]["offset"]
    assert len(by_name["alone"]["item"]["documents"][0]["passages"]) == 1
    padded = [by_name[f"padded_to_{n}k"] for n in (2, 3, 4, 6)]
    assert all(v["offset"] == by_name["alone"]["offset"] for v in padded)
    assert all(abs(v["length"] - n * 1000) < 1000 for v, n in zip(padded, (2, 3, 4, 6), strict=True))


def test_fillers_leave_out_the_base_bundle_and_its_gold_answer():
    gold_holder = _item("g", "b9", [["The fall hunt grows by 14 permits again."]])
    texts = truncation.filler_texts([BASE, gold_holder, *OTHERS], BASE, seed=0)
    assert not any("permits" in text or text.startswith("first") for text in texts)


def test_the_summary_finds_where_flags_begin():
    variants = [
        {"base": "b", "variant": "near", "cited": "D1.P1", "offset": 100, "length": 900, "score": 1.0, "flagged": []},
        {"base": "b", "variant": "mid", "cited": "D2.P1", "offset": 4000, "length": 9000, "score": 1.0, "flagged": []},
        {
            "base": "b",
            "variant": "far",
            "cited": "D2.P1",
            "offset": 9000,
            "length": 15000,
            "score": 0.2,
            "flagged": ["Claim the cited passage does not support"],
        },
    ]
    summary = truncation.summarize(variants)["b"]
    assert (summary["largest_offset_passed"], summary["smallest_offset_flagged"]) == (4000, 9000)
    assert truncation.flagged_names("flagged: a, b") == ["a", "b"] and truncation.flagged_names(None) == []
