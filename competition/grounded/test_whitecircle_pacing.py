"""The White Circle pacing layer, paced scoring and its resume, against a fake API that refuses every request past its
rate, on a fake clock: python -m pytest competition/grounded/test_whitecircle_pacing.py"""

import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import probe_whitecircle
import pytest
import score_rollouts
import whitecircle
from pacing import Pacer
from prompts import ABSTENTION, build_messages
from whitecircle.types import EventResult, PolicyResult
from whitecircle_context import COMPACT_SYSTEM
from whitecircle_pacing import PacedWhiteCircleScorer, is_rate_limited

from halo.rewards.samples import samples_from_completions
from halo.rewards.terms import WhiteCircleTerm

RATE_LIMIT_NOTE = "Rate limit exceeded. Please reduce request frequency."
POLICIES = ("p1", "p2")


class Clock:
    """Time that moves only when a caller sleeps."""

    def __init__(self):
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds
        await asyncio.sleep(0)


class Server:
    """The API: a request sooner than ``1 / limit`` after the last one it accepted gets every event failed with the
    rate-limit note, as the real API answers; any other gets a clean verdict on every policy, or, once ``outage_after``
    requests were accepted, every event failed with another note."""

    def __init__(self, clock: Clock, limit: float, outage_after: int | None = None):
        self.clock, self.limit, self.outage_after = clock, limit, outage_after
        self.accepted: list[float] = []
        self.received: list[list] = []
        self.refused = 0
        self.down = 0

    def client_class(self):
        server = self

        class Client:
            def __init__(self, **kwargs):
                self.events = SimpleNamespace(check_many=server.check_many)

            async def close(self) -> None:
                pass

        return Client

    async def check_many(self, events, external_session_id=None):
        now = self.clock()
        if self.accepted and now - self.accepted[-1] < 1 / self.limit - 1e-9:
            self.refused += 1
            return SimpleNamespace(results=[_failed(event, RATE_LIMIT_NOTE) for event in events])
        if self.outage_after is not None and len(self.accepted) >= self.outage_after:
            self.down += 1
            return SimpleNamespace(results=[_failed(event, "Service unavailable.") for event in events])
        self.accepted.append(now)
        self.received.append(list(events))
        return SimpleNamespace(results=[_verdict(event) for event in events])


def _failed(event, note: str) -> EventResult:
    return EventResult(type="message", status="failed", event_id=event.event_id, note=note)


def _verdict(event) -> EventResult:
    if event.role != "assistant":
        return EventResult(
            type="message", status="completed", event_id=event.event_id, flagged=False, note="no policy"
        )
    policies = {policy: PolicyResult(flagged=False, name=policy) for policy in POLICIES}
    return EventResult(type="message", status="completed", event_id=event.event_id, flagged=False, policies=policies)


@pytest.fixture
def clock(monkeypatch) -> Clock:
    monkeypatch.setenv("WHITECIRCLE_API_KEY", "test-key")
    return Clock()


def _serve(monkeypatch, server: Server) -> Server:
    monkeypatch.setattr(whitecircle, "AsyncWhiteCircle", server.client_class())
    return server


def _term() -> WhiteCircleTerm:
    return WhiteCircleTerm(name="grounding", weight=0.5, environment_id="env", policies=POLICIES, max_concurrency=4)


def _item(n: int) -> dict:
    passages = [{"pid": "D1.P1", "text": f"Town{n} hired {n} officers."}]
    document = {"doc_id": "d", "title": "t", "published": "2026-11-25", "passages": passages}
    return {"id": f"i{n}", "split": "train", "answerable": True, "documents": [document], "question": f"q{n}"}


def _samples(count: int):
    prompts = [build_messages(_item(n)) for n in range(count)]
    return samples_from_completions(
        prompts, [[{"role": "assistant", "content": f"A{n} [D1.P1]."}] for n in range(count)]
    )


def test_rate_limit_errors_are_told_from_other_failures():
    assert is_rate_limited(f"check failed: ValueError: no verdict (status 'failed'): {RATE_LIMIT_NOTE}")
    assert is_rate_limited("check failed: RuntimeError: POST /api/events answered 429: Too many requests")
    assert not is_rate_limited("check failed: RuntimeError: POST /api/events answered 429: monthly quota exceeded")
    assert not is_rate_limited("check failed: ValueError: no verdict (status 'failed'): Service unavailable.")
    assert not is_rate_limited(None)


def test_pacer_spaces_calls_and_banks_nothing_while_idle(clock):
    pacer = Pacer(0.8, clock=clock, sleep=clock.sleep)
    times = []

    async def call():
        await pacer.wait()
        times.append(clock())

    async def run():
        await asyncio.gather(*(call() for _ in range(4)))
        clock.now += 100.0
        await asyncio.gather(call(), call())

    asyncio.run(run())
    assert times == pytest.approx([0.0, 1.25, 2.5, 3.75, 103.75, 105.0])


def test_a_pause_holds_back_a_caller_already_waiting(clock):
    pacer = Pacer(1.0, clock=clock, sleep=clock.sleep)
    times = []

    async def call():
        await pacer.wait()
        times.append(clock())

    async def run():
        await call()
        waiting = asyncio.create_task(call())
        await asyncio.sleep(0)
        pacer.pause(10.0)
        await waiting

    asyncio.run(run())
    assert times[0] == 0.0 and times[1] >= 10.0


def test_paced_checks_under_the_limit_are_never_refused(clock, monkeypatch):
    server = _serve(monkeypatch, Server(clock, limit=1.0))
    scorer = PacedWhiteCircleScorer(_term(), Pacer(0.8, clock=clock, sleep=clock.sleep))
    results = asyncio.run(scorer.score(_samples(20)))
    assert [result.score for result in results] == [1.0] * 20
    assert server.refused == 0 and scorer.counts["requests"] == 20 and not scorer.counts["retries"]


def test_refused_checks_are_retried_after_a_shared_pause(clock, monkeypatch):
    server = _serve(monkeypatch, Server(clock, limit=1.0))
    scorer = PacedWhiteCircleScorer(_term(), Pacer(4.0, clock=clock, sleep=clock.sleep), attempts=20)
    results = asyncio.run(scorer.score(_samples(12)))
    assert [result.score for result in results] == [1.0] * 12
    assert server.refused > 0 and len(server.accepted) == 12
    assert scorer.counts["rate_limited"] == scorer.counts["retries"] == server.refused
    assert not scorer.counts["exhausted"]


def test_a_check_refused_at_every_try_comes_back_unscored_and_counted(clock, monkeypatch):
    _serve(monkeypatch, Server(clock, limit=1.0))
    scorer = PacedWhiteCircleScorer(_term(), Pacer(4.0, clock=clock, sleep=clock.sleep), attempts=1)
    results = asyncio.run(scorer.score(_samples(8)))
    unscored = [result for result in results if result.score is None]
    assert unscored and all(is_rate_limited(result.error) for result in unscored)
    assert scorer.counts["exhausted"] == len(unscored) and not scorer.counts["retries"]


def _rollouts(path, count: int) -> list[dict]:
    rows = []
    for n in range(count):
        completions = [
            [{"role": "assistant", "content": f"A{n}.{k} [D1.P1].", "reasoning_content": None}] for k in range(3)
        ]
        rows.append(
            {"item_id": f"i{n}", "prompt": build_messages(_item(n)), "completions": completions, "counts": [1, 1, 1]}
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return rows


def _args(tmp_path, rate: float = 0.8, compact: bool = True) -> argparse.Namespace:
    output = tmp_path / "scored.jsonl"
    verdicts = f"{output}.verdicts.jsonl"
    return argparse.Namespace(
        output=str(output), verdicts=verdicts, rate=rate, attempts=4, input="in", compact=compact
    )


def test_scoring_resumes_from_stored_verdicts_and_writes_halos_rows(clock, monkeypatch, tmp_path):
    rows, args, term = _rollouts(tmp_path / "rollouts.jsonl", 3), _args(tmp_path), _term()
    # The launch probe and four checks succeed, then the API goes down: five completions stay unscored.
    first = _serve(monkeypatch, Server(clock, limit=1.0, outage_after=5))
    outcome = asyncio.run(score_rollouts.score(args, term, rows, Pacer(0.8, clock=clock, sleep=clock.sleep)))
    assert (outcome["completions_unscored"], first.down) == (5, 5)
    assert score_rollouts.plan(args, term, rows)["checks_to_send"] == 5 + 1
    second = _serve(monkeypatch, Server(clock, limit=1.0))
    outcome = asyncio.run(score_rollouts.score(args, term, rows, Pacer(0.8, clock=clock, sleep=clock.sleep)))
    assert len(second.accepted) == 5 + 1 and outcome["reused"] == 4 and outcome["completions_unscored"] == 0
    written = [json.loads(line) for line in Path(args.output).read_text(encoding="utf-8").splitlines()]
    assert [row["completions"] for row in written] == [row["completions"] for row in rows]
    assert all(row["rewards"] == [0.5, 0.5, 0.5] for row in written)


def test_a_verdict_file_cut_short_keeps_its_whole_lines(clock, monkeypatch, tmp_path):
    rows, args, term = _rollouts(tmp_path / "rollouts.jsonl", 2), _args(tmp_path), _term()
    _serve(monkeypatch, Server(clock, limit=1.0))
    asyncio.run(score_rollouts.score(args, term, rows, Pacer(0.8, clock=clock, sleep=clock.sleep)))
    with open(args.verdicts, "a", encoding="utf-8") as handle:
        handle.write('{"key": "cut')
    assert score_rollouts.plan(args, term, rows)["already_scored"] == 6
    scorer = score_rollouts.StoredVerdictScorer(term, Pacer(0.8), 1, True, tmp_path / "scored.jsonl.verdicts.jsonl")
    asyncio.run(scorer.aclose())
    lines = Path(args.verdicts).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 6 and all(json.loads(line) for line in lines)


def test_a_verdict_file_of_another_term_is_refused(clock, tmp_path):
    rows, args = _rollouts(tmp_path / "rollouts.jsonl", 1), _args(tmp_path)
    with open(args.verdicts, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"term": "another"}) + "\n")
    with pytest.raises(SystemExit, match="another term"):
        score_rollouts.plan(args, _term(), rows)


def test_the_dry_run_counts_checks_and_hours_without_a_key(tmp_path, monkeypatch):
    monkeypatch.delenv("WHITECIRCLE_API_KEY", raising=False)
    rows, args = _rollouts(tmp_path / "rollouts.jsonl", 4), _args(tmp_path, rate=0.5)
    plan = score_rollouts.plan(args, _term(), rows)
    assert (plan["completions"], plan["already_scored"], plan["checks_to_send"]) == (12, 0, 13)
    assert plan["hours_at_rate"] == pytest.approx(round(13 / 0.5 / 3600, 2))


def test_probe_checks_go_through_the_pacer(clock, monkeypatch):
    server = _serve(monkeypatch, Server(clock, limit=1.0))
    items = {f"i{n}": _item(n) for n in range(3)}
    probes = [{"item_id": f"i{n}", "reply": ABSTENTION} for n in range(3)]
    scorer = PacedWhiteCircleScorer(_term(), Pacer(4.0, clock=clock, sleep=clock.sleep), attempts=20)
    asyncio.run(probe_whitecircle.check_probes(scorer, probes, items, ["P one", "P two"], repeats=2))
    assert all(len(probe["verdicts"]) == 2 and probe["verdicts"][0]["flags"] is not None for probe in probes)
    assert len(server.accepted) == 1 + 6 and server.refused == scorer.counts["retries"]


def _two_document_item() -> dict:
    texts = [["The council met on Tuesday.", "The budget is $412 million."], ["The library hired 14 staff."]]
    documents = [
        {"title": f"Story {k}", "passages": [{"pid": f"D{k}.P{m}", "text": t} for m, t in enumerate(ts, 1)]}
        for k, ts in enumerate(texts, 1)
    ]
    return {"id": "x", "split": "train", "documents": documents, "question": "How large is the budget?"}


@pytest.mark.parametrize("compact", [True, False])
def test_compact_mode_sends_the_cited_passage_in_place_of_the_bundle(clock, monkeypatch, compact):
    server = _serve(monkeypatch, Server(clock, limit=1.0))
    prompt = build_messages(_two_document_item())
    reply = [{"role": "assistant", "content": "It is $412 million [D1.P2]."}]
    scorer = PacedWhiteCircleScorer(_term(), Pacer(0.8, clock=clock, sleep=clock.sleep), compact=compact)
    asyncio.run(scorer.score(samples_from_completions([prompt], [reply])))
    system, user, answer = server.received[0]
    assert answer.content == reply[0]["content"]
    if compact:
        assert system.content == COMPACT_SYSTEM
        assert "[D1.P2] The budget" in user.content and "D1.P1" not in user.content and "library" not in user.content
    else:
        assert (system.content, user.content) == (prompt[0]["content"], prompt[1]["content"])


def test_verdicts_of_one_context_are_refused_in_the_other(clock, monkeypatch, tmp_path):
    rows, term = _rollouts(tmp_path / "rollouts.jsonl", 1), _term()
    _serve(monkeypatch, Server(clock, limit=1.0))
    pacer = Pacer(0.8, clock=clock, sleep=clock.sleep)
    asyncio.run(score_rollouts.score(_args(tmp_path, compact=True), term, rows, pacer))
    with pytest.raises(SystemExit, match="another term or context"):
        score_rollouts.plan(_args(tmp_path, compact=False), term, rows)
