"""Merging the teacher's short answers and variants into items.

Run: python -m pytest competition/grounded/test_add_answer_variants.py
"""

from add_answer_variants import apply_variants, needs_variants

ITEM = {"answerable": True, "gold_answer": "approximately one-half hour", "accepted_answers": []}


def test_an_item_whose_accepted_answers_hold_only_its_gold_still_needs_variants():
    gold_only = ITEM | {"accepted_answers": ["approximately one-half hour"]}
    assert needs_variants(gold_only) and needs_variants(ITEM)
    assert not needs_variants(gold_only | {"accepted_answers": ["one-half hour", "half an hour"]})
    assert not needs_variants(ITEM | {"answerable": False})


def test_a_short_answer_inside_the_gold_replaces_it_and_the_old_gold_becomes_a_variant():
    updated = apply_variants(ITEM, {"short_answer": "one-half hour", "variants": ["half an hour", "30 minutes"]})
    assert updated["gold_answer"] == "one-half hour"
    assert updated["accepted_answers"] == ["one-half hour", "approximately one-half hour", "half an hour"]


def test_a_rephrased_short_answer_is_refused_and_unrelated_variants_dropped():
    updated = apply_variants(ITEM, {"short_answer": "30 minutes", "variants": ["half an hour", "Lucas Oil Stadium"]})
    assert updated["gold_answer"] == "approximately one-half hour"
    assert updated["accepted_answers"] == ["approximately one-half hour", "half an hour"]
