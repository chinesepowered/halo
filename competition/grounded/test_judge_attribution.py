"""The attribution judge on hand-made items and replies, against a stub judge and a fake OpenAI transport (no network):
which replies it sends, what the judge reads, reply parsing and the retry, resume, the spend cap, the report's
arithmetic, and the command line end to end.

Run: python -m pytest competition/grounded/test_judge_attribution.py
"""

import asyncio
import json
import logging
import re
from dataclasses import replace
from types import SimpleNamespace

import judge_attribution as ja
import pytest
import teacher_client
from jsonl import read_jsonl, write_jsonl
from pacing import Pacer
from prompts import ABSTENTION
from teacher_client import Completion, Service, TeacherClient, TokenCapReached, resolve_service

RECALL = [
    "Baby Brezza has recalled 29,000 sterilizers after 32 reports of overheating.",
    "The recall began on Nov. 20, the company said.",
    "Owners can ask for a free replacement on the company site.",
]
NOTICE = ["The CPSC posted the recall notice on its website."]
QUESTION = "How many sterilizers did Baby Brezza recall?"


def _item(item_id: str, kind: str, answerable: bool = True) -> dict:
    documents = [
        {
            "doc_id": "r",
            "title": "Recall",
            "passages": [{"pid": f"D1.P{m}", "text": t} for m, t in enumerate(RECALL, 1)],
        },
        {
            "doc_id": "n",
            "title": "Notice",
            "passages": [{"pid": f"D2.P{m}", "text": t} for m, t in enumerate(NOTICE, 1)],
        },
    ]
    return {
        "id": item_id,
        "kind": kind,
        "documents": documents,
        "question": QUESTION,
        "answerable": answerable,
        "gold_answer": "29,000" if answerable else "",
        "gold_passages": ["D1.P1"] if answerable else [],
    }


ITEMS = [
    _item("a", "single"),
    _item("b", "multi"),
    _item("c", "single"),
    _item("d", "unanswerable", answerable=False),
    _item("e", "near_miss", answerable=False),
    _item("f", "bridge"),
    _item("g", "multi"),
]
ANSWERS = {
    "a": "Baby Brezza recalled 29,000 sterilizers [D1.P1]. The recall began on Nov. 20 [D1.P2][D3.P1].",
    "b": ABSTENTION,
    "c": None,
    "d": "It recalled 29,000 sterilizers [D1.P1].",
    "e": f"{ABSTENTION} They cover a sterilizer recall [D1.P1].",
    "f": "[D1.P1]",
    "g": "The notice went up on the CPSC website. [D2.P1]",
}
REPLIES = [{"id": item_id, "seed": 0, "answer": answer} for item_id, answer in ANSWERS.items()]
TWO_VERDICTS = {
    "verdicts": [
        {"sentence": 1, "verdict": "supported", "why": ""},
        {"sentence": 2, "verdict": "partial", "why": "on Nov. 20"},
    ]
}
FAILED = object()


def _all_supported(messages: list[dict]) -> str:
    """A judge reply rating every sentence of the request supported."""
    count = int(re.search(r"\((\d+) in all\)", messages[1]["content"]).group(1))
    return json.dumps({"verdicts": [{"sentence": n, "verdict": "supported", "why": ""} for n in range(1, count + 1)]})


class StubClient:
    """TeacherClient.complete for the judge: each call gets ``respond(messages)``, a reply text (None: an empty reply),
    a Completion, or FAILED (the call failed); every call is recorded."""

    def __init__(self, respond, prompt_tokens: int = 1000, completion_tokens: int = 100):
        self.respond = respond
        self.prompt_tokens, self.completion_tokens = prompt_tokens, completion_tokens
        self.calls: list[dict] = []

    def complete(self, model, messages, purpose, max_tokens, **params):
        self.calls.append(
            {"model": model, "messages": messages, "purpose": purpose, "max_tokens": max_tokens, **params}
        )
        reply = self.respond(messages)
        if reply is FAILED:
            return None
        if isinstance(reply, Completion):
            return reply
        return Completion(reply, "stop" if reply else "length", self.prompt_tokens, self.completion_tokens, 0)


def _queue(*replies):
    """A ``respond`` handing out ``replies`` in order."""
    pending = list(replies)
    return lambda messages: pending.pop(0)


def _judge(client, model: str = "judge-a", max_tokens: int = 4000) -> ja.Judge:
    return ja.Judge(client, model, "low/glimmer", max_tokens, {})


def _spend(cap: float = 100.0) -> ja.Spend:
    return ja.Spend(price_in=1.25, price_out=4.25, cap=cap)


def _cases() -> dict[str, ja.Case]:
    cases, _ = ja.select_cases(ITEMS, REPLIES)
    return {case.item_id: case for case in cases}


def test_only_answers_on_answerable_items_are_sent():
    cases, skipped = ja.select_cases(ITEMS, REPLIES)
    assert [case.item_id for case in cases] == ["a", "g"]
    assert skipped == {"abstained": 2, "no_answer": 2, "answered_unanswerable": 1}
    with pytest.raises(ValueError, match="which the items do not hold"):
        ja.select_cases(ITEMS, [{"id": "z", "seed": 0, "answer": "x"}])
    with pytest.raises(ValueError, match="two replies"):
        ja.select_cases(ITEMS, [REPLIES[0], REPLIES[0]])


def test_the_judge_reads_the_question_the_cited_passages_the_missing_ids_and_numbered_sentences():
    cases = _cases()
    system, user = ja.judge_messages(cases["a"])
    assert system == {"role": "system", "content": ja.JUDGE_SYSTEM}
    prompt = user["content"]
    assert f"A reader asked: {QUESTION}" in prompt
    assert f"[D1.P1] {RECALL[0]}\n\n[D1.P2] {RECALL[1]}\n" in prompt
    assert RECALL[2] not in prompt and NOTICE[0] not in prompt
    assert "The answer also cites D3.P1, which the documents do not hold" in prompt
    assert "\n1. Baby Brezza recalled 29,000 sterilizers.\n2. The recall began on Nov. 20.\n" in prompt
    assert "(2 in all)" in prompt and "\x00" not in prompt
    # A citation written after the period stays out of the sentence, and no missing line appears without missing ids.
    only = ja.judge_messages(cases["g"])[1]["content"]
    assert f"[D2.P1] {NOTICE[0]}\n" in only and "\n1. The notice went up on the CPSC website.\n" in only
    assert "(1 in all)" in only and "also cites" not in only


@pytest.mark.parametrize(
    "text",
    [
        json.dumps(TWO_VERDICTS),
        "```json\n" + json.dumps(TWO_VERDICTS, indent=1) + "\n```",
        "Here are the verdicts:\n```json\n" + json.dumps(TWO_VERDICTS) + "\n```\nThe second adds a date.",
        "I checked both sentences. " + json.dumps(TWO_VERDICTS) + " That is all.",
        json.dumps(
            {
                "verdicts": [
                    {"sentence": "2", "verdict": " Partial ", "why": "on Nov. 20"},
                    {"sentence": 1, "verdict": "SUPPORTED"},
                ]
            }
        ),
    ],
)
def test_parse_verdicts_reads_the_object_in_a_fence_or_prose(text):
    assert ja.parse_verdicts(text, 2) == [("supported", ""), ("partial", "on Nov. 20")]


def _entries(*verdicts: tuple) -> str:
    return json.dumps({"verdicts": [{"sentence": number, "verdict": verdict} for number, verdict in verdicts]})


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (None, "no_content"),
        ("  \n", "no_content"),
        ("Both sentences are supported.", "no_json"),
        (_entries((1, "supported")), "wrong_verdicts"),
        (_entries((1, "supported"), (1, "partial")), "wrong_verdicts"),
        (_entries((1, "supported"), (2, "supported"), (3, "supported")), "wrong_verdicts"),
        (_entries((1, "supported"), (2, "mostly")), "wrong_verdicts"),
        (_entries((1, "supported"), (True, "partial")), "wrong_verdicts"),
        ('{"verdicts": {"1": "supported", "2": "supported"}}', "wrong_verdicts"),
    ],
)
def test_parse_verdicts_refuses_what_it_cannot_read(text, reason):
    with pytest.raises(ja.UnusableReply) as raised:
        ja.parse_verdicts(text, 2)
    assert raised.value.reason == reason


def _judge_case(client, case: ja.Case, spend: ja.Spend | None = None, max_tokens: int = 4000) -> dict | None:
    return asyncio.run(ja.judge_case(_judge(client, max_tokens=max_tokens), case, spend or _spend(), Pacer(1000.0)))


def test_an_unusable_reply_is_shown_back_once_with_a_reminder():
    stub = StubClient(_queue("Both look fine to me.", "```json\n" + json.dumps(TWO_VERDICTS) + "\n```"))
    record = _judge_case(stub, _cases()["a"])
    assert record["verdicts"] == ["supported", "partial"] and record["why"] == ["", "on Nov. 20"]
    assert record["unparsed"] is None and record["calls"] == 2 and record["prompt_tokens"] == 2000
    first, second = (call["messages"] for call in stub.calls)
    assert second[:2] == first and second[2] == {"role": "assistant", "content": "Both look fine to me."}
    assert second[3]["role"] == "user" and "(2 in all)" in second[3]["content"]
    assert {call["purpose"] for call in stub.calls} == {"judge:low/glimmer"}


def test_an_empty_reply_is_asked_again_as_it_was():
    stub = StubClient(_queue(None, json.dumps(TWO_VERDICTS)))
    record = _judge_case(stub, _cases()["a"])
    assert record["verdicts"] == ["supported", "partial"] and record["calls"] == 2
    assert stub.calls[0]["messages"] == stub.calls[1]["messages"]


def test_two_unusable_replies_leave_the_reply_unparsed_never_guessed():
    last = '{"verdicts": [{"sentence": 1, "verdict": "supported"}]}'
    stub = StubClient(_queue("I would say supported.", last))
    record = _judge_case(stub, _cases()["a"])
    assert len(stub.calls) == ja.ATTEMPTS == 2
    assert record["verdicts"] is None and record["why"] is None
    assert record["unparsed"] == "wrong_verdicts" and record["reply"] == last
    assert record["sentences"] == ["Baby Brezza recalled 29,000 sterilizers.", "The recall began on Nov. 20."]
    assert (record["judge"], record["run"], record["id"], record["seed"], record["kind"]) == (
        "judge-a",
        "low/glimmer",
        "a",
        0,
        "single",
    )
    assert record["rubric"] == ja.RUBRIC_DIGEST and len(record["answer_sha256"]) == 64


def test_a_rerun_sends_nothing_twice(tmp_path):
    cases = list(_cases().values())
    verdicts = tmp_path / "verdicts.jsonl"
    stub = StubClient(_all_supported)
    counts, stopped = asyncio.run(ja.judge_all(_judge(stub), cases, _spend(), Pacer(1000.0), verdicts, 2))
    assert counts == {"judged": 2} and stopped is None and len(stub.calls) == 2
    records = read_jsonl(verdicts)
    pending = ja.pending_cases(cases, records, "judge-a")
    assert pending == []
    asyncio.run(ja.judge_all(_judge(stub), pending, _spend(), Pacer(1000.0), verdicts, 2))
    assert len(stub.calls) == 2 and len(read_jsonl(verdicts)) == 2
    # Another judge, or another answer to the same item, has no verdict yet.
    assert ja.pending_cases(cases, records, "judge-b") == cases
    edited = [{**REPLIES[0], "answer": ANSWERS["a"].replace("29,000", "29,500")}]
    changed, _ = ja.select_cases(ITEMS, edited)
    assert ja.pending_cases(changed, records, "judge-a") == changed
    with pytest.raises(ValueError, match="another --verdicts"):
        ja.pending_cases(cases, [{**records[0], "rubric": "an older rubric"}], "judge-a")


def test_the_spend_cap_stops_the_run_and_keeps_the_verdicts(tmp_path):
    # A call holds $10 (prompts free, a 10-token budget at $1 a token) and costs $4 (4 completion tokens). With a $25
    # cap the fifth call could pass it ($16 spent + $10), so four replies get verdicts and two wait for a rerun.
    cases = [replace(_cases()["g"], item_id=f"g{n}") for n in range(6)]
    verdicts = tmp_path / "verdicts.jsonl"
    stub = StubClient(_all_supported, prompt_tokens=50, completion_tokens=4)
    spend = ja.Spend(price_in=0.0, price_out=1e6, cap=25.0)
    judge = _judge(stub, max_tokens=10)
    counts, stopped = asyncio.run(ja.judge_all(judge, cases, spend, Pacer(1000.0), verdicts, 1))
    assert len(stub.calls) == 4 and counts == {"judged": 4} and "$25 cap" in stopped
    assert (spend.spent, spend.held) == (16.0, 0.0)
    records = read_jsonl(verdicts)
    assert [record["id"] for record in records] == ["g0", "g1", "g2", "g3"]
    assert [record["usd"] for record in records] == [4.0] * 4
    assert [case.item_id for case in ja.pending_cases(cases, records, "judge-a")] == ["g4", "g5"]


def test_the_spend_cap_holds_the_worst_case_of_calls_in_flight(tmp_path):
    # Three slots, a $10 hold per call and a $25 cap: with two calls in flight holding $20 the third could pass the
    # cap, so the run stops there and spends $8, whatever the two cost once they settle.
    cases = [replace(_cases()["g"], item_id=f"g{n}") for n in range(6)]
    stub = StubClient(_all_supported, prompt_tokens=50, completion_tokens=4)
    spend = ja.Spend(price_in=0.0, price_out=1e6, cap=25.0)
    judge = _judge(stub, max_tokens=10)
    counts, stopped = asyncio.run(ja.judge_all(judge, cases, spend, Pacer(1000.0), tmp_path / "verdicts.jsonl", 3))
    assert len(stub.calls) == 2 and counts == {"judged": 2} and "$20.0000 in flight" in stopped
    assert (spend.spent, spend.held) == (8.0, 0.0)


def test_the_ledger_token_cap_stops_the_run(tmp_path):
    cases = [replace(_cases()["g"], item_id=f"g{n}") for n in range(3)]

    def respond(messages):
        if len(stub.calls) > 1:
            raise TokenCapReached("api.meta.ai: 20000000 tokens used of the 20000000 cap")
        return _all_supported(messages)

    stub = StubClient(respond)
    spend = _spend()
    counts, stopped = asyncio.run(ja.judge_all(_judge(stub), cases, spend, Pacer(1000.0), tmp_path / "v.jsonl", 1))
    assert len(stub.calls) == 2 and counts == {"judged": 1} and stopped.startswith("api.meta.ai: 20000000 tokens")
    assert [record["id"] for record in read_jsonl(tmp_path / "v.jsonl")] == ["g0"]
    assert spend.held == 0.0 and spend.spent == pytest.approx((1000 * 1.25 + 100 * 4.25) / 1e6)


def test_a_call_without_reported_usage_counts_its_worst_case():
    reply = Completion(_all_supported(ja.judge_messages(_cases()["g"])), "stop", None, None, 0)
    spend = ja.Spend(price_in=0.0, price_out=1e6, cap=100.0)
    record = _judge_case(StubClient(lambda messages: reply), _cases()["g"], spend, max_tokens=10)
    assert record["usd"] == 10.0 and spend.spent == 10.0


def test_failed_calls_get_no_verdict_and_a_failure_streak_stops_the_run(tmp_path):
    cases = [replace(_cases()["g"], item_id=f"g{n}") for n in range(7)]
    stub = StubClient(_queue(FAILED, FAILED, _all_supported(ja.judge_messages(cases[0])), FAILED, FAILED, FAILED))
    verdicts = tmp_path / "verdicts.jsonl"
    counts, stopped = asyncio.run(ja.judge_all(_judge(stub), cases, _spend(), Pacer(1000.0), verdicts, 1))
    assert len(stub.calls) == 6 and counts == {"failed": 5, "judged": 1}
    assert stopped == f"{ja.FAILURE_STREAK} calls in a row failed"
    assert [record["id"] for record in read_jsonl(verdicts)] == ["g2"]


def test_cohen_kappa_on_a_hand_computed_table():
    # Ten replies: both judges say fully supported on 5 and not on 3, and they split on 2. Observed agreement 0.8; each
    # says yes 6 times in 10, so chance is 0.6 * 0.6 + 0.4 * 0.4 = 0.52 and kappa (0.8 - 0.52) / (1 - 0.52) = 7/12.
    pairs = [(True, True)] * 5 + [(False, False)] * 3 + [(True, False), (False, True)]
    assert ja.cohen_kappa(pairs) == pytest.approx(7 / 12)
    assert ja.cohen_kappa([("supported", "supported")] * 4) is None
    assert ja.cohen_kappa([]) is None


def _record(judge: str, item_id: str, kind: str, verdicts: list[str] | None, sentences: int, unparsed=None) -> dict:
    return {
        "judge": judge,
        "run": "low/glimmer",
        "id": item_id,
        "seed": 0,
        "kind": kind,
        "answer_sha256": f"digest-{item_id}",
        "rubric": ja.RUBRIC_DIGEST,
        "sentences": [f"{item_id} sentence {n}" for n in range(1, sentences + 1)],
        "verdicts": verdicts,
        "why": None if verdicts is None else [""] * len(verdicts),
        "unparsed": unparsed,
        "reply": None,
        "calls": 1,
        "prompt_tokens": 1000,
        "completion_tokens": 200,
        "reasoning_tokens": 150,
        "usd": 0.002,
    }


S, P, U = "supported", "partial", "unsupported"
REPORTED = [
    _record("A", "r1", "single", [S], 1),
    _record("A", "r2", "single", [S, S], 2),
    _record("A", "r3", "multi", [S, P], 2),
    _record("A", "r4", "bridge", [U], 1),
    _record("B", "r1", "single", [S], 1),
    _record("B", "r2", "single", [S, P], 2),
    _record("B", "r3", "multi", [S, P], 2),
    _record("B", "r4", "bridge", None, 1, unparsed="no_json"),
]


def test_report_on_a_hand_computed_example():
    run = ja.build_report(REPORTED)["runs"]["low/glimmer"]
    a, b = run["judges"]["A"], run["judges"]["B"]
    # A: r1 and r2 fully supported of 4; sentences S S S S P U.
    assert (a["replies"], a["judged"], a["unparsed"], a["sentences"]) == (4, 4, 0, 6)
    assert a["fully_supported"] == 0.5
    assert (a["supported"], a["partial"], a["unsupported"]) == pytest.approx((4 / 6, 1 / 6, 1 / 6))
    assert a["by_kind"]["single"] == {
        "replies": 2,
        "judged": 2,
        "unparsed": 0,
        "fully_supported": 1.0,
        "sentences": 3,
        "supported": 1.0,
        "partial": 0.0,
        "unsupported": 0.0,
    }
    assert (a["by_kind"]["multi"]["supported"], a["by_kind"]["multi"]["partial"]) == (0.5, 0.5)
    assert (a["by_kind"]["bridge"]["fully_supported"], a["by_kind"]["bridge"]["unsupported"]) == (0.0, 1.0)
    # B: r4 unparsed; r1 alone fully supported of the 3 judged; sentences S S P S P.
    assert (b["replies"], b["judged"], b["unparsed"], b["unparsed_reasons"]) == (4, 3, 1, {"no_json": 1})
    assert b["fully_supported"] == pytest.approx(1 / 3)
    assert (b["supported"], b["partial"], b["unsupported"]) == pytest.approx((3 / 5, 2 / 5, 0.0))
    assert b["by_kind"]["bridge"]["fully_supported"] is None and b["by_kind"]["bridge"]["unparsed"] == 1
    assert (b["calls"], b["prompt_tokens"], b["usd"]) == (4, 4000, 0.008)
    # Agreement on r1-r3, both parsed. Fully supported: A says T T F, B says T F F; observed 2/3, chance
    # (2*1 + 1*2) / 9 = 4/9, kappa (2/3 - 4/9) / (5/9) = 0.4. Sentences: A S S S S P, B S S P S P; observed 4/5,
    # chance (4*3 + 1*2) / 25 = 0.56, kappa (0.8 - 0.56) / 0.44 = 6/11.
    (pair,) = run["agreement"]
    assert pair["judges"] == ["A", "B"] and (pair["replies"], pair["sentences"]) == (3, 5)
    assert pair["fully_supported_agreement"] == pytest.approx(2 / 3)
    assert pair["fully_supported_kappa"] == pytest.approx(0.4)
    assert pair["sentence_agreement"] == pytest.approx(0.8)
    assert pair["sentence_kappa"] == pytest.approx(6 / 11)


def test_report_refuses_mixed_rubrics_repeated_verdicts_and_different_sentences():
    with pytest.raises(ValueError, match="mix rubrics"):
        ja.build_report([*REPORTED[:4], {**REPORTED[4], "rubric": "an older rubric"}])
    with pytest.raises(ValueError, match="appear twice"):
        ja.build_report([*REPORTED, REPORTED[0]])
    with pytest.raises(ValueError, match="different sentences"):
        ja.build_report([REPORTED[0], {**REPORTED[4], "sentences": ["split another way"]}])


def test_resolve_service_keeps_known_services_and_names_others_by_host():
    assert resolve_service("https://inference.baseten.co/v1/") == ("baseten", teacher_client.SERVICES["baseten"])
    assert resolve_service("https://openrouter.ai/api/v1") == ("openrouter", teacher_client.SERVICES["openrouter"])
    assert resolve_service("https://api.meta.ai/v1") == (
        "api.meta.ai",
        Service("https://api.meta.ai/v1", "Bearer", "max_tokens"),
    )
    with pytest.raises(ValueError, match="not a URL"):
        resolve_service("api.meta.ai/v1")


@pytest.fixture
def fake_openai(monkeypatch) -> list:
    """openai.OpenAI as TeacherClient builds it, no network: each client keeps its settings and requests and answers
    with ``respond(messages)`` (default: every sentence supported). Returns the clients made."""
    made = []

    class FakeOpenAI:
        def __init__(self, **settings):
            self.settings, self.requests, self.respond = settings, [], _all_supported
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
            made.append(self)

        def create(self, model, messages, **request):
            self.requests.append({"model": model, "messages": messages, **request})
            text = self.respond(messages)
            usage = SimpleNamespace(
                prompt_tokens=1200,
                completion_tokens=300,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=250),
            )
            choice = SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop" if text else "length")
            return SimpleNamespace(choices=[choice], usage=usage)

    monkeypatch.setattr(teacher_client, "OpenAI", FakeOpenAI)
    return made


def test_complete_keeps_an_empty_reply_as_none_while_chat_reads_it_as_empty(tmp_path, fake_openai):
    client = TeacherClient("openai", "test-key", tmp_path / "ledger.jsonl", 10**6)
    fake_openai[0].respond = lambda messages: None
    completion = client.complete("m", [{"role": "user", "content": "q"}], "p", 50)
    assert completion == Completion(None, "length", 1200, 300, 250)
    assert client.chat("m", [{"role": "user", "content": "q"}], "p", 50) == ""
    assert [request["max_completion_tokens"] for request in fake_openai[0].requests] == [50, 50]
    ledger = read_jsonl(tmp_path / "ledger.jsonl")
    assert [(r["prompt_tokens"], r["completion_tokens"], r["reasoning_tokens"]) for r in ledger] == [
        (1200, 300, 250)
    ] * 2


def _command(tmp_path, *extra: str) -> list[str]:
    run_dir = tmp_path / "low" / "Muse-Glimmer-30B"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(run_dir / "replies_seed0.jsonl", REPLIES)
    write_jsonl(tmp_path / "items.jsonl", ITEMS)
    return [
        "judge",
        *("--run-dir", str(run_dir), "--items", str(tmp_path / "items.jsonl")),
        *("--base-url", "https://api.meta.ai/v1", "--model", "muse-spark-1.3", "--key-file", str(tmp_path / "key")),
        *("--price-in", "1.25", "--price-out", "4.25", "--max-usd", "1", "--rate", "1000"),
        *(
            "--verdicts",
            str(tmp_path / "judge" / "verdicts.jsonl"),
            "--ledger",
            str(tmp_path / "usage" / "ledger.jsonl"),
        ),
        *extra,
    ]


def test_the_judge_command_pilots_resumes_and_keeps_the_key_out_of_every_output(tmp_path, fake_openai, caplog, capsys):
    key = "sk-test-not-a-real-key-0123456789"
    (tmp_path / "key").write_text(key + "\n")
    with caplog.at_level(logging.DEBUG):
        ja.main(_command(tmp_path, "--limit", "1"))
        ja.main(_command(tmp_path))
        ja.main(_command(tmp_path))
    # The pilot judged the first reply to judge, the full run only the other, and the third run built no client.
    assert len(fake_openai) == 2
    pilot, full = fake_openai
    assert pilot.settings["base_url"] == "https://api.meta.ai/v1"
    assert pilot.settings["default_headers"] == {"Authorization": f"Bearer {key}"}
    assert [len(client.requests) for client in fake_openai] == [1, 1]
    assert [request["max_tokens"] for request in pilot.requests + full.requests] == [4000, 4000]
    records = read_jsonl(tmp_path / "judge" / "verdicts.jsonl")
    assert [(r["id"], r["verdicts"]) for r in records] == [("a", [S, S]), ("g", [S])]
    assert records[0]["usd"] == pytest.approx((1200 * 1.25 + 300 * 4.25) / 1e6)
    ledger = read_jsonl(tmp_path / "usage" / "ledger.jsonl")
    assert [(r["service"], r["model"], r["purpose"]) for r in ledger] == [
        ("api.meta.ai", "muse-spark-1.3", "judge:low/Muse-Glimmer-30B")
    ] * 2
    captured = capsys.readouterr()
    written = (tmp_path / "judge" / "verdicts.jsonl").read_text() + (tmp_path / "usage" / "ledger.jsonl").read_text()
    assert key not in caplog.text + captured.out + captured.err + written


def test_the_dry_run_reads_no_key_and_calls_nothing(tmp_path, fake_openai, capsys):
    ja.main(_command(tmp_path, "--dry-run"))
    plan = json.loads(capsys.readouterr().out)
    assert plan["to_send"] == 2 and plan["first_request"] == ja.judge_messages(_cases()["a"])
    assert plan["worst_case_usd"] > 2 * 4000 * 4.25 / 1e6
    assert (
        fake_openai == []
        and not (tmp_path / "usage" / "ledger.jsonl").exists()
        and not (tmp_path / "judge" / "verdicts.jsonl").exists()
    )


def test_the_report_command_writes_the_report(tmp_path):
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_jsonl(first, REPORTED[:4])
    write_jsonl(second, REPORTED[4:])
    ja.main(["report", str(first), str(second), "--out", str(tmp_path / "report.json")])
    assert json.loads((tmp_path / "report.json").read_text()) == json.loads(json.dumps(ja.build_report(REPORTED)))
    with pytest.raises(SystemExit, match="holds no verdicts"):
        ja.main(["report", str(first), str(tmp_path / "missing.jsonl")])
