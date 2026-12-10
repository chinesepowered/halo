"""Chat calls to the OpenAI-compatible model services that write, check and judge the data: retries, JSON replies, and
a usage ledger with a hard token cap per service.
"""

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Self
from urllib.parse import urlsplit

from jsonl import read_jsonl
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError

logger = logging.getLogger(__name__)

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


@dataclass(frozen=True)
class Service:
    """How to reach one model service: its base URL, the auth scheme of its key, and its output-limit parameter."""

    base_url: str
    auth_scheme: str
    limit_parameter: str


SERVICES = {
    "baseten": Service("https://inference.baseten.co/v1", "Api-Key", "max_tokens"),
    "nebius": Service("https://api.tokenfactory.nebius.com/v1", "Bearer", "max_tokens"),
    "openai": Service("https://api.openai.com/v1", "Bearer", "max_completion_tokens"),
    "openrouter": Service("https://openrouter.ai/api/v1", "Bearer", "max_tokens"),
}


@dataclass(frozen=True)
class Completion:
    """One answered call: the reply text (None when the model wrote none, as a reasoning model out of budget does), why
    generation stopped, and the tokens the service reported (None where it reported no usage)."""

    text: str | None
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    reasoning_tokens: int

    @classmethod
    def from_response(cls, response) -> Self:
        """The completion of a chat-completions response."""
        choice, usage = response.choices[0], response.usage
        details = getattr(usage, "completion_tokens_details", None)
        return cls(
            text=choice.message.content,
            finish_reason=choice.finish_reason,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
            reasoning_tokens=(getattr(details, "reasoning_tokens", None) or 0) if details else 0,
        )


class TokenCapReached(RuntimeError):
    """Raised before a call once the ledger's tokens on this service reach the cap."""


def resolve_service(base_url: str) -> tuple[str, Service]:
    """The ledger name and spec of the OpenAI-compatible service at ``base_url``: the SERVICES entry with that URL, or
    else one keyed with a Bearer token that takes ``max_tokens``, named by its host."""
    url = base_url.rstrip("/")
    for name, spec in SERVICES.items():
        if spec.base_url == url:
            return name, spec
    host = urlsplit(url).hostname
    if not host:
        raise ValueError(f"{base_url!r} is not a URL")
    return host, Service(url, "Bearer", "max_tokens")


def parse_json_reply(text: str) -> dict | None:
    """Return the JSON object a reply holds, tolerating code fences and text around it; None when there is none."""
    text = _FENCE.sub("", text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


class TeacherClient:
    """Thread-safe chat client for one service, a SERVICES entry or the ``spec`` given for ``service``; appends every
    call's usage to a JSONL ledger shared by all services and refuses calls once this service's tokens in the ledger
    reach the cap."""

    def __init__(self, service: str, key: str, ledger: Path, token_cap: int, spec: Service | None = None):
        spec = spec or SERVICES[service]
        self.client = OpenAI(
            api_key=key,
            base_url=spec.base_url,
            default_headers={"Authorization": f"{spec.auth_scheme} {key}"},
            max_retries=0,
            timeout=300,
        )
        self.service = service
        self.limit_parameter = spec.limit_parameter
        self.ledger = ledger
        self.token_cap = token_cap
        self._lock = threading.Lock()
        records = [r for r in read_jsonl(ledger) if r["service"] == service]
        self.used = sum(r["prompt_tokens"] + r["completion_tokens"] for r in records)

    def chat_json(self, model: str, messages: list[dict], purpose: str, max_tokens: int, **params) -> dict | None:
        """Call the model and return the JSON object of its reply, or None when no attempt yields one."""
        for attempt in range(3):
            text = self.chat(model, messages, purpose, max_tokens, **params)
            if text is None:
                return None
            parsed = parse_json_reply(text)
            if parsed is not None:
                return parsed
            logger.warning("%s: reply %d from %s held no JSON object", purpose, attempt + 1, model)
        return None

    def chat(self, model: str, messages: list[dict], purpose: str, max_tokens: int, **params) -> str | None:
        """The reply text of :meth:`complete`: "" when the model wrote none, None when the call failed."""
        completion = self.complete(model, messages, purpose, max_tokens, **params)
        return None if completion is None else completion.text or ""

    def complete(self, model: str, messages: list[dict], purpose: str, max_tokens: int, **params) -> Completion | None:
        """Call the model with retries on rate limits and transient errors and record its usage; return the
        completion, or None when the service refused the request or every attempt failed.

        A parameter passed as None is left out of the request, for models that refuse it (a reasoning model's
        temperature)."""
        with self._lock:
            if self.used >= self.token_cap:
                raise TokenCapReached(f"{self.service}: {self.used} tokens used of the {self.token_cap} cap")
        request = {k: v for k, v in params.items() if v is not None} | {self.limit_parameter: max_tokens}
        for attempt in range(6):
            started = time.monotonic()
            try:
                response = self.client.chat.completions.create(model=model, messages=messages, **request)
            except (RateLimitError, APIConnectionError, APITimeoutError) as error:
                logger.warning("%s attempt %d: %s", model, attempt + 1, type(error).__name__)
                time.sleep(min(60, 4 * 2**attempt))
                continue
            except APIStatusError as error:
                if error.status_code >= 500:
                    logger.warning("%s attempt %d: HTTP %d", model, attempt + 1, error.status_code)
                    time.sleep(min(60, 4 * 2**attempt))
                    continue
                logger.error("%s: HTTP %d %s", model, error.status_code, str(error)[:300])
                return None
            completion = Completion.from_response(response)
            self._record(model, purpose, completion, time.monotonic() - started)
            if completion.finish_reason == "length":
                logger.warning("%s: %s reply cut at %d tokens", model, purpose, max_tokens)
            return completion
        return None

    def _record(self, model: str, purpose: str, completion: Completion, seconds: float) -> None:
        record = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "service": self.service,
            "model": model,
            "purpose": purpose,
            "prompt_tokens": completion.prompt_tokens or 0,
            "completion_tokens": completion.completion_tokens or 0,
            "reasoning_tokens": completion.reasoning_tokens,
            "seconds": round(seconds, 1),
        }
        with self._lock:
            self.used += record["prompt_tokens"] + record["completion_tokens"]
            with self.ledger.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
