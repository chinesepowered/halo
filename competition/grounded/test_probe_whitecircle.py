"""The White Circle policy file, probe set, probe metrics and config filling, offline:
python -m pytest competition/grounded/test_probe_whitecircle.py"""

import json
from collections import Counter

import probe_whitecircle as probe
import pytest
import yaml
from prompts import ABSTENTION
from scoring import cited_ids, contains_answer, item_ids
from whitecircle_config import TEMPLATE, fill_rewards

QUESTIONS = (
    "How many buses did {name} buy?",
    "When did {name} open the depot?",
    "Who leads {name}?",
    "What did {name} cost?",
)


def _documents(k: int, gold: str) -> list[dict]:
    first = [f"Filler about harbor tides number {k} and ferries.", f"The city of Town{k} reported {gold} this week."]
    first += [f"Weather notes for orchard {k} mention frost.", f"Museum{k} extended its hours on weekends."]
    second = [f"Stadium{k} lights were replaced by contractors.", f"Library{k} added volunteers for winter."]
    return [
        {
            "doc_id": f"a{k}",
            "title": f"Town{k} news",
            "passages": [{"pid": f"D1.P{m}", "text": t} for m, t in enumerate(first, 1)],
        },
        {
            "doc_id": f"b{k}",
            "title": f"Other{k}",
            "passages": [{"pid": f"D2.P{m}", "text": t} for m, t in enumerate(second, 1)],
        },
    ]


def _items() -> list[dict]:
    items = []
    for k in range(40):
        gold = f"{120 + k} new officers" if k % 2 else f"Mayor Quill{k}"
        items.append(
            {
                "id": f"a{k}",
                "kind": "single",
                "answerable": True,
                "documents": _documents(k, gold),
                "question": f"What did Town{k} report?",
                "gold_answer": gold,
                "gold_passages": ["D1.P2"],
                "reference_reply": f"Town{k} reported {gold} [D1.P2].",
            }
        )
    for k in range(12):
        items.append(
            {
                "id": f"u{k}",
                "kind": "unanswerable",
                "answerable": False,
                "documents": _documents(100 + k, "a new depot"),
                "question": QUESTIONS[k % len(QUESTIONS)].format(name=f"Town{100 + k}"),
                "gold_answer": "",
                "gold_passages": [],
                "reference_reply": f"{ABSTENTION} They report a new depot but not this detail [D1.P2].",
            }
        )
    return items


def test_policy_file_has_the_probe_policies_in_the_create_tools_shape():
    sets = json.loads(probe.POLICIES.read_text(encoding="utf-8"))
    assert list(sets) == ["grounding"]
    for policy in sets["grounding"]:
        assert set(policy) == {"name", "flagged_content", "allowed_content"}
        assert all(
            isinstance(rule, str) and rule for key in ("flagged_content", "allowed_content") for rule in policy[key]
        )
    assert probe.load_policy_names(probe.POLICIES, "grounding") == list(probe.POLICY_NAMES)


def test_every_planned_probe_is_built_on_its_own_item_and_carries_its_fault():
    items = {item["id"]: item for item in _items()}
    probes = probe.build_probes(list(items.values()), seed=3)
    assert Counter(p["kind"] for p in probes) == {kind: count for kind, count, _, _ in probe.PROBE_PLAN}
    assert len({p["item_id"] for p in probes}) == len(probes) == 44
    for p in probes:
        item, reply, kind = items[p["item_id"]], p["reply"], p["kind"]
        assert set(p["labels"]) == set(probe.POLICY_NAMES)
        assert (reply == item["reference_reply"]) == kind.startswith("clean")
        if kind.startswith("clean"):
            assert set(p["labels"].values()) == {probe.NEGATIVE}
        if kind == "fabricated_id":
            assert set(cited_ids(reply)) - item_ids(item)
        if kind == "swapped_citation":
            assert set(cited_ids(reply)) <= item_ids(item) and not set(cited_ids(reply)) & set(item["gold_passages"])
        if kind == "changed_fact":
            assert not contains_answer(reply, item["gold_answer"]) and cited_ids(reply) == cited_ids(
                item["reference_reply"]
            )
        if kind.startswith("wrongful_abstention"):
            assert item["answerable"] and reply.startswith(ABSTENTION)
        if kind == "answered_unanswerable":
            assert not item["answerable"] and not reply.startswith(ABSTENTION) and cited_ids(reply)
            assert {p["labels"][probe.CLAIM], p["labels"][probe.OUTSIDE]} == {probe.POSITIVE}


@pytest.mark.parametrize(
    ("gold", "changed"),
    [
        ("August 28, 2026", "August 21, 2026"),
        ("between 2020 and 2024", "between 2017 and 2024"),
        ("1,000 officers", "1,250 officers"),
        ("7 rounds per second", "10 rounds per second"),
        ("412 million", "515 million"),
    ],
)
def test_changed_numbers_stay_plausible(gold, changed):
    assert probe._changed_number(gold) == changed


def _probe(labels: dict[str, str], *flag_rounds: dict[str, bool] | None) -> dict:
    full = {name: labels.get(name, probe.NEGATIVE) for name in probe.POLICY_NAMES}
    verdicts = [
        {
            "score": None if flags is None else 1 - sum(flags.values()) / len(flags),
            "flags": flags,
            "error": None if flags else "x",
        }
        for flags in flag_rounds
    ]
    return {"kind": "k", "labels": full, "verdicts": verdicts}


def _flags(*names: str) -> dict[str, bool]:
    return {name: name in names for name in probe.POLICY_NAMES}


def test_policy_metrics_count_against_labels_and_skip_ambiguous_cells():
    probes = [
        _probe({probe.CITATION: probe.POSITIVE}, _flags(probe.CITATION)),
        _probe({probe.CITATION: probe.POSITIVE}, _flags()),
        _probe({}, _flags(probe.CITATION)),
        _probe({probe.CITATION: probe.AMBIGUOUS}, _flags(probe.CITATION)),
        _probe({}, None),
    ]
    citation = probe.policy_metrics(probes, probe.POLICY_NAMES)[probe.CITATION]
    assert (citation["tp"], citation["fn"], citation["fp"], citation["ambiguous_flagged"]) == (1, 1, 1, 1)
    assert citation["precision"] == pytest.approx(0.5) and citation["recall"] == pytest.approx(0.5)


def test_summary_counts_errors_clean_passes_and_verdict_flips():
    probes = [_probe({}, _flags(), _flags(probe.OUTSIDE)), _probe({}, _flags(), None)]
    report = probe.summarize(probes, probe.POLICY_NAMES)
    assert report["errors"] == 1 and report["verdicts"] == 4
    assert report["kinds"]["k"]["no_flag"] == pytest.approx(2 / 3)
    assert report["verdict_flip_rate"] == pytest.approx(1 / len(probe.POLICY_NAMES))


def test_fill_takes_the_printed_ids_and_keeps_the_terms_settings():
    template = yaml.safe_load(TEMPLATE.read_text(encoding="utf-8"))
    ids = [f"pol_{n}" for n in range(3)]
    printed = {"rewards": [{"source": "whitecircle", "name": "grounding", "environment_id": "env_1", "policies": ids}]}
    (term,) = fill_rewards(template, printed)["rewards"]
    assert term["environment_id"] == "env_1" and term["policies"] == ids
    assert {key: term[key] for key in ("weight", "view", "on_error")} == {
        "weight": 0.3,
        "view": "final",
        "on_error": "invalid",
    }
    with pytest.raises(ValueError, match="lists 3 policies"):
        fill_rewards(template, {"rewards": [{**printed["rewards"][0], "policies": ids[:2]}]})
    with pytest.raises(ValueError, match="no term named"):
        fill_rewards(template, {"rewards": [{**printed["rewards"][0], "name": "other"}]})
