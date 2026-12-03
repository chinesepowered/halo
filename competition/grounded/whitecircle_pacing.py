"""Rate-safe White Circle checks: the term a rewards YAML names, and Halo's `whitecircle` scorer behind a pacer that
spaces requests at a fixed rate with no burst (pacing.py). The API answers a request over its rate limit with HTTP 200
and a failed verdict, which neither the SDK nor Halo's scorer retries; the paced scorer scores such a sample again,
under a new session, after a pause every caller shares. In compact mode it sends the judge the short context
whitecircle_context.py builds in place of the whole prompt."""

import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

import yaml
from pacing import Pacer
from whitecircle_context import compact_prompt

from halo.rewards.samples import ScoringSample
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.scorers.whitecircle import MAX_EVENTS_PER_REQUEST, WhiteCircleScorer, conversation_events
from halo.rewards.terms import WhiteCircleTerm, parse_reward_terms, read_context_files, sources_of

# Requests per second: the probe saw at most about 1.7 accepted a second, and every request past that refused.
DEFAULT_RATE = 0.8
DEFAULT_ATTEMPTS = 8
# The shared pause after a sample's first refusal, doubled after each further one, and its cap.
BACKOFF_SECONDS = 2.0
BACKOFF_CAP_SECONDS = 60.0


def term_from_config(path: str, name: str) -> WhiteCircleTerm:
    """The ``whitecircle`` term ``name`` of a rewards YAML, parsed as Halo parses it."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["rewards"]
    terms = parse_reward_terms(read_context_files(raw), sources_of(WhiteCircleTerm))
    term = next((term for term in terms if term.name == name), None)
    if term is None:
        raise ValueError(f"{path} has no whitecircle term named {name!r}")
    return term


def is_rate_limited(error: str | None) -> bool:
    """Whether a scorer error is the API refusing the request rate: a verdict failed with its "Rate limit" note, or an
    HTTP 429 past the SDK's own retries. A monthly-quota 429 is not: it does not come back on a retry."""
    text = (error or "").lower()
    return ("rate limit" in text or "answered 429" in text) and "quota" not in text


class PacedWhiteCircleScorer(WhiteCircleScorer):
    """Halo's scorer with each request let through by ``pacer``. A sample the API refused for its rate limit is scored
    again, each try under a new session, after a shared pause of BACKOFF_SECONDS doubled per try (at most
    BACKOFF_CAP_SECONDS), up to ``attempts`` tries; any other failure comes back at once, as Halo's scorer returns it.
    With ``compact`` the prompt sent is the compact context, or the whole prompt when it does not parse. ``counts``
    holds requests (let through by the pacer), rate_limited (refusals), retries, exhausted (samples still refused at
    their last try) and full_prompt (compact samples sent whole)."""

    def __init__(self, term: WhiteCircleTerm, pacer: Pacer, attempts: int = DEFAULT_ATTEMPTS, compact: bool = True):
        super().__init__(term)
        if attempts < 1:
            raise ValueError(f"attempts must be at least 1, got {attempts}")
        self.pacer = pacer
        self.attempts = attempts
        self.compact = compact
        self.counts: Counter = Counter()

    async def score_one(self, sample: ScoringSample) -> ScoreResult:
        if self.compact:
            prompt = compact_prompt(sample.prompt, sample.final_answer)
            if prompt is None:
                self.counts["full_prompt"] += 1
            else:
                sample = replace(sample, prompt=prompt)
        events, policy_events = conversation_events(sample, self.term.view)
        # A sample with nothing to check sends nothing; one past MAX_EVENTS_PER_REQUEST events sends its consecutive
        # requests back to back once the pacer let them all through.
        requests = math.ceil(len(events) / MAX_EVENTS_PER_REQUEST) if policy_events else 0
        for attempt in range(self.attempts):
            for _ in range(requests):
                await self.pacer.wait()
            self.counts["requests"] += requests
            result = await super().score_one(sample)
            if not is_rate_limited(result.error):
                return result
            self.counts["rate_limited"] += 1
            if attempt + 1 < self.attempts:
                self.counts["retries"] += 1
                self.pacer.pause(min(BACKOFF_SECONDS * 2**attempt, BACKOFF_CAP_SECONDS))
        self.counts["exhausted"] += 1
        return result
