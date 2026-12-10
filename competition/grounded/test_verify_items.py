"""The deterministic checks and selection of generated items, and the service and key the verifier calls.

Run: python -m pytest competition/grounded/test_verify_items.py
"""

import json
import logging
import re
import sys
from types import SimpleNamespace

import pytest
import teacher_client
import verify_items
from jsonl import read_jsonl, write_jsonl
from prompts import ABSTENTION, passage_id
from verify_items import accepted_answers, answer_passages, answers_agree, check_item, select, verify_bundle

TEXTS = [
    "The Competition and Markets Authority launched a review on Tuesday of its charge control on Airwave.",
    "The order applies to Airwave Solutions and its owner Motorola Solutions.",
    "The case began on 25 October 2021, when the CMA referred the services for a market investigation.",
]
DOCUMENTS = [
    {"doc_id": "d", "title": "t", "passages": [{"pid": passage_id(1, m), "text": t} for m, t in enumerate(TEXTS, 1)]}
]


def _single(**overrides) -> dict:
    item = {
        "kind": "single",
        "question": "When did the CMA refer the services for a market investigation?",
        "gold_answer": "25 October 2021",
        "gold_passages": ["D1.P3"],
        "reference_reply": "The CMA made the referral on 25 October 2021 [D1.P3].",
    }
    return item | overrides


def _unanswerable(reply: str) -> dict:
    question = "How much revenue did Airwave Solutions report for 2025?"
    return {
        "kind": "unanswerable",
        "question": question,
        "gold_answer": "",
        "gold_passages": [],
        "reference_reply": reply,
    }


@pytest.mark.parametrize(
    ("item", "reason"),
    [
        (_single(), None),
        (
            _single(
                kind="multi",
                question="Who owns the company the order covers, and when did the case begin?",
                gold_answer="Motorola Solutions",
                gold_passages=["D1.P2", "D1.P3"],
                reference_reply="Its owner is Motorola Solutions [D1.P2]. The case began on 25 October 2021 [D1.P3].",
            ),
            None,
        ),
        (_unanswerable(f"{ABSTENTION} They cover the CMA's review but give no revenue figure [D1.P1]."), None),
        (
            _unanswerable(f"{ABSTENTION} They cover the review [D1.P1]. They cover the case [D1.P3]."),
            "abstention_format",
        ),
        (_unanswerable("Airwave reported no revenue [D1.P1]."), "abstention_format"),
        (_single(reference_reply="The referral came on 25 October 2021 [D1.P3]. It was long."), "reply_format"),
        (
            _single(gold_answer="26 October 2021", reference_reply="On 26 October 2021 [D1.P3]."),
            "gold_answer_not_in_gold_passages",
        ),
        (_single(reference_reply="On 25 October 2021 [D1.P3][D2.P1]."), "cited_id_missing"),
        (_single(gold_passages=["D1.P9"]), "gold_id_missing"),
        (_single(reference_reply="It began in October [D1.P3]."), "gold_answer_not_in_reply"),
        (_single(reference_reply="On 25 October 2021 [D1.P1]."), "reply_cites_no_gold"),
        (_single(question="According to the article, when did the case begin?"), "question_refers_to_documents"),
        (_single(gold_passages=["D1.P2", "D1.P3"]), "gold_count"),
        (_single(reference_reply=f"{ABSTENTION}"), "answerable_reply_abstains"),
    ],
)
def test_check_item(item, reason):
    assert check_item(item, DOCUMENTS) == reason


def test_answers_agree_on_containment_or_token_overlap_only():
    assert answers_agree("25 October 2021", "on 25 October 2021")
    assert answers_agree("$308 million", "about $308 million in total")
    assert not answers_agree("Motorola Solutions", "Airwave Solutions")
    assert not answers_agree("25 October 2021", "")
    assert not answers_agree("$10.8 billion", "$10.0 billion")
    assert not answers_agree("$10.8 billion", "10")
    assert answers_agree("Tuesday, Nov. 25", "Nov. 25")


def test_select_caps_the_abstention_share_and_hits_the_total():
    records = [{"id": f"a{n}", "answerable": True} for n in range(30)]
    records += [{"id": f"u{n}", "answerable": False} for n in range(20)]
    chosen = select(records, total=20, unanswerable_share=0.25, seed=0)
    assert len(chosen) == 20 and sum(not r["answerable"] for r in chosen) == 5
    everything = select(records, total=None, unanswerable_share=0.25, seed=0)
    assert sum(r["answerable"] for r in everything) == 30 and sum(not r["answerable"] for r in everything) == 10


SECOND = {
    "doc_id": "e",
    "title": "u",
    "passages": [
        {"pid": passage_id(2, 1), "text": "Motorola Solutions is led by chief executive Greg Brown."},
        {"pid": passage_id(2, 2), "text": "Motorola Solutions reported revenue of $10.8 billion for 2026."},
    ],
}
HARD = [*DOCUMENTS, SECOND]


def _hard(kind: str, **fields) -> dict:
    return {"kind": kind, "accepted_answers": [], **fields}


@pytest.mark.parametrize(
    ("item", "reason"),
    [
        (
            _hard(
                "bridge",
                question="Who leads the company that owns Airwave Solutions?",
                gold_answer="Greg Brown",
                accepted_answers=["Brown"],
                gold_passages=["D1.P2", "D2.P1"],
                reference_reply="Airwave's owner is Motorola Solutions [D1.P2]. Its chief executive is Greg Brown [D2.P1].",
            ),
            None,
        ),
        (
            _hard(
                "bridge",
                question="Which company owns Airwave Solutions, the subject of the CMA review?",
                gold_answer="Motorola Solutions",
                gold_passages=["D1.P1", "D1.P2"],
                reference_reply="Airwave Solutions is owned by Motorola Solutions [D1.P1][D1.P2].",
            ),
            "bridge_within_one_document",
        ),
        (
            _hard(
                "conflict",
                question="What revenue did Motorola Solutions report for 2026?",
                gold_answer="$10.8 billion",
                accepted_answers=["10.8 billion dollars", "$10.8B"],
                gold_passages=["D2.P2"],
                prior_belief="$10.0 billion",
                reference_reply="Motorola Solutions reported revenue of $10.8 billion for 2026 [D2.P2].",
            ),
            None,
        ),
        (
            _hard(
                "conflict",
                question="What revenue did Motorola Solutions report for 2026?",
                gold_answer="$10.8 billion",
                gold_passages=["D2.P2"],
                reference_reply="Motorola Solutions reported revenue of $10.8 billion for 2026 [D2.P2].",
            ),
            "conflict_without_prior_belief",
        ),
        (
            _hard(
                "conflict",
                question="What revenue did Motorola Solutions report for 2026?",
                gold_answer="$10.8 billion",
                gold_passages=["D2.P2"],
                prior_belief="about $10.8 billion",
                reference_reply="Motorola Solutions reported revenue of $10.8 billion for 2026 [D2.P2].",
            ),
            "prior_belief_matches_gold",
        ),
        (
            _hard(
                "near_miss",
                question="What revenue did Motorola Solutions report for 2027?",
                gold_answer="",
                gold_passages=[],
                related_passage="D2.P2",
                reference_reply=f"{ABSTENTION} They give the 2026 revenue, $10.8 billion, but not 2027's [D2.P2].",
            ),
            None,
        ),
        (
            _hard(
                "near_miss",
                question="What revenue did Motorola Solutions report for 2027?",
                gold_answer="",
                gold_passages=[],
                related_passage="D3.P1",
                reference_reply=f"{ABSTENTION} They give the 2026 revenue but not 2027's [D2.P2].",
            ),
            "related_passage_missing",
        ),
        (
            _hard(
                "single",
                question="Who leads Motorola Solutions?",
                gold_answer="chief executive Greg Brown here",
                gold_passages=["D2.P1"],
                reference_reply="It is led by chief executive Greg Brown here [D2.P1].",
            ),
            "gold_answer_length",
        ),
        (
            _hard(
                "single",
                question="Who leads Motorola Solutions?",
                gold_answer="Greg Brown",
                accepted_answers=["the chief executive of the company is Greg Brown"],
                gold_passages=["D2.P1"],
                reference_reply="Motorola Solutions is led by Greg Brown [D2.P1].",
            ),
            "accepted_answers_format",
        ),
    ],
)
def test_check_hard_kinds(item, reason):
    assert check_item(item, HARD) == reason


def test_accepted_answers_keep_the_gold_first_and_drop_normalized_repeats():
    item = {"gold_answer": "$10.8 billion", "accepted_answers": ["10.8 billion", "$10.8 Billion", "$10.8B", ""]}
    assert accepted_answers(item) == ["$10.8 billion", "$10.8B"]
    assert any(answers_agree(a, "10.8B dollars") for a in ["$10.8 billion", "10.8B"])


class StubVerifier:
    """Answers the verifier call with the given entries (in question order) and adjudications with `states_answer`."""

    def __init__(self, entries: list[dict], states_answer: bool):
        self.entries, self.states_answer = entries, states_answer

    def chat_json(self, model, messages, purpose, max_tokens, **params):
        if purpose.startswith("adjudicate"):
            return {"states_answer": self.states_answer, "why": "stub"}
        labels = re.findall(r"^(Q\d+): (.*)$", messages[1]["content"], re.MULTILINE)
        by_question = {e["question"]: e for e in self.entries}
        return {"answers": [by_question[q] | {"id": label} for label, q in labels]}


def _verdicts(items: list[dict], entries: list[dict], states_answer: bool) -> list[str | None]:
    args = SimpleNamespace(verifier="v", seed=0, max_tokens=100, temperature=0.0, params=None)
    bundle = {"bundle_id": "b", "split": "hard_eval", "documents": HARD}
    return [v["verdict"] for v in verify_bundle(StubVerifier(entries, states_answer), args, bundle, items)]


def test_a_near_miss_the_verifier_answers_survives_only_when_adjudication_finds_a_related_fact():
    item = {"kind": "near_miss", "question": "What revenue did Motorola report for 2027?", "related_passage": "D2.P2"}
    entry = {"question": item["question"], "answerable": True, "answer": "$10.8 billion", "passages": ["D2.P2"]}
    assert _verdicts([item], [entry], states_answer=False) == [None]
    assert _verdicts([item], [entry], states_answer=True) == ["verifier_found_answer"]


def test_gold_passages_gain_every_cited_passage_that_holds_the_answer():
    documents = [
        {
            "doc_id": "d",
            "title": "t",
            "passages": [
                {"pid": "D1.P1", "text": "The fee is $52,700 this year."},
                {"pid": "D1.P2", "text": "Officials confirmed the $52,700 fee."},
                {"pid": "D1.P3", "text": "The council met on Tuesday."},
            ],
        }
    ]
    item = {
        "gold_answer": "$52,700",
        "accepted_answers": [],
        "gold_passages": ["D1.P2"],
        "verifier": {"passages": ["D1.P1", "D1.P3"]},
    }
    assert answer_passages(item, documents) == ["D1.P1", "D1.P2"]


@pytest.mark.parametrize(
    ("service", "model", "base_url", "limit"),
    [
        ("openrouter", "openai/gpt-4.1-mini", "https://openrouter.ai/api/v1", "max_tokens"),
        ("openai", "gpt-4.1-mini", "https://api.openai.com/v1", "max_completion_tokens"),
    ],
)
def test_the_verifier_calls_its_service_with_its_key_and_writes_no_key(
    tmp_path, monkeypatch, capsys, caplog, service, model, base_url, limit
):
    clients = []

    class FakeOpenAI:
        """openai.OpenAI as TeacherClient builds it: keeps its settings and requests, and the verifier answers Q1."""

        def __init__(self, **settings):
            self.settings, self.requests = settings, []
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
            clients.append(self)

        def create(self, model, messages, **request):
            self.requests.append({"model": model, **request})
            answer = {"id": "Q1", "answerable": True, "answer": "25 October 2021", "passages": ["D1.P3"]}
            message = SimpleNamespace(content=json.dumps({"answers": [answer]}))
            usage = SimpleNamespace(prompt_tokens=900, completion_tokens=40, completion_tokens_details=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=usage)

    monkeypatch.setattr(teacher_client, "OpenAI", FakeOpenAI)
    write_jsonl(tmp_path / "bundles_eval.jsonl", [{"bundle_id": "b", "split": "eval", "documents": DOCUMENTS}])
    raw = {"bundle_id": "b", "split": "eval", "service": "nebius", "teacher": "t", "items": [_single()]}
    write_jsonl(tmp_path / "raw_items_eval.jsonl", [raw])
    key, key_file, ledger = "verifier-key-71", tmp_path / "key", tmp_path / "usage.jsonl"
    key_file.write_text(f"{key}\n")
    argv = ["verify_items.py", "--data-dir", str(tmp_path), "--split", "eval", "--ledger", str(ledger)]
    argv += ["--verifier-service", service, "--verifier", model, "--key-file", str(key_file)]
    monkeypatch.setattr(sys, "argv", argv)
    caplog.set_level(logging.DEBUG)

    verify_items.main()

    (client,) = clients
    assert (client.settings["base_url"], client.settings["api_key"]) == (base_url, key)
    assert client.settings["default_headers"] == {"Authorization": f"Bearer {key}"}
    assert client.requests == [{"model": model, "temperature": 0.0, limit: 4000}]
    (record,) = read_jsonl(ledger)
    assert (record["service"], record["model"], record["prompt_tokens"]) == (service, model, 900)
    (item,) = read_jsonl(tmp_path / "items_eval.jsonl")
    assert (item["teacher"]["verifier_service"], item["teacher"]["verifier"]) == (service, model)
    assert not any(key in path.read_text() for path in tmp_path.iterdir() if path != key_file)
    assert key not in capsys.readouterr().out + caplog.text
