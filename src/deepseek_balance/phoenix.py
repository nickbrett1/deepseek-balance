"""Minimal read-only client for Arize Phoenix traces.

Lets the analysis layer pull LLM spans over a time window so it can explain
why a spend interval was unusually high. Talks to the REST API documented in
the "phoenix-query-interface" memo (Phoenix container on the ``ai_proxy``
network at ``http://phoenix:6006``, data in project ``default``). Phoenix 21+
requires an API key for any non-loopback bind; pass it as ``PHOENIX_API_KEY``.

Only what the heuristics need is exposed here: fetch LLM spans in a window
(fully paginated) and small helpers to read span attributes by dotted path.
Everything is deliberately dumb so tests can run against fixture JSON without
a live Phoenix.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import httpx

logger = logging.getLogger("deepseek_balance.phoenix")

DEFAULT_BASE_URL = "http://localhost:6006"
DEFAULT_PROJECT = "default"
# Per-request timeout for a spans query. Phoenix plans each query server-side and
# can take several seconds even for a small page (observed ~7.5s for limit=1
# under memory pressure), and the client walks every page, so a too-tight value
# turns a merely-slow Phoenix into a permanent "fetch failed: timed out".
DEFAULT_TIMEOUT_SECONDS = 60.0
SPANS_PATH = "/v1/projects/{project}/spans"
# Phoenix's maximum page size (larger requests are rejected with 422). A page
# costs ~4s regardless of size, so 200 made a 10k-span day 50 round trips
# (~3 min) instead of 10 (~40s).
PAGE_SIZE = 1000


def attr(span: dict, path: str) -> Any:
    """Read a span attribute by dotted path.

    Phoenix spans carry ``attributes`` as a map whose keys may be dotted (e.g.
    ``"gen_ai.usage.input_tokens"``) or nested. This resolves ``path`` against
    the attributes map either way, returning None when absent.
    """
    attributes = span.get("attributes") or {}
    parts = path.split(".")

    # Exact-key first (Phoenix often stores flattened dotted keys).
    if path in attributes:
        return attributes[path]

    # Fall back to walking nested dicts.
    node: Any = attributes
    for part in parts:
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _number(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_iso(value: Any) -> str | None:
    """Normalise a span timestamp (ISO string or epoch number) to an ISO string."""
    from datetime import UTC, datetime

    if value is None:
        return None
    if isinstance(value, (int, float)):
        # Epoch seconds or milliseconds (Phoenix/LiteLLM report both).
        seconds = float(value)
        if seconds > 1e11:  # heuristically milliseconds
            seconds /= 1000.0
        return datetime.fromtimestamp(seconds, tz=UTC).isoformat()
    text = str(value).strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def _span_start(span: dict) -> str | None:
    """The span's start time as ISO, when the trace carries one.

    Phoenix spans expose ``start_time``; LiteLLM/OTel variants use ``timestamp``
    or a flattened attribute. This is what lets pricing attribute a request to
    the band it actually ran in rather than the window it was bucketed into.
    """
    for key in ("start_time", "startTime", "timestamp"):
        iso = _to_iso(span.get(key))
        if iso:
            return iso
    for path in ("start_time", "timestamp", "startTime"):
        iso = _to_iso(attr(span, path))
        if iso:
            return iso
    return None


_INSUFFICIENT_BALANCE_RE = re.compile(r"insufficient[_\s-]*balance", re.IGNORECASE)
_ERROR_CODE_PATHS = (
    "error.code",
    "error.status_code",
    "exception.status_code",
    "http.status_code",
    "litellm.status_code",
    "gen_ai.error.code",
)


def _as_error_code(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return str(int(value))
    text = str(value).strip()
    if not text:
        return None
    if _INSUFFICIENT_BALANCE_RE.search(text):
        return "insufficient_balance_error"
    return text


def _error_details(span: dict) -> tuple[str | None, bool]:
    """Extract a provider error code and whether the error is balance exhaustion.

    LiteLLM records a failed DeepSeek call as an ERROR span whose attributes
    carry the provider's error code (``402`` / ``insufficient_balance_error``)
    and a message like ``DeepseekException - Insufficient Balance``. Neither
    the code nor the message is in a single fixed field across versions, so
    check the known code paths first, then scan the span's attribute values for
    the unmistakable insufficient-balance phrase.
    """
    code: str | None = None
    for path in _ERROR_CODE_PATHS:
        code = _as_error_code(attr(span, path))
        if code:
            break
    if code is None:
        code = _as_error_code(span.get("error_code") or span.get("status_message"))

    insufficient = bool(code and _INSUFFICIENT_BALANCE_RE.search(code))
    if not insufficient:
        candidates: list[Any] = []
        for key in ("status_message", "message", "error"):
            if key in span:
                candidates.append(span.get(key))
        candidates.extend((span.get("attributes") or {}).values())
        for value in candidates:
            if value is None:
                continue
            if _INSUFFICIENT_BALANCE_RE.search(str(value)):
                insufficient = True
                break
    if code == "402":
        insufficient = True
    return code, insufficient


def _conversation_id(span: dict) -> str | None:
    """A conversation/session key for the span, when the trace carries one.

    Lets the burst classifier group an agent-loop's turns so it can see a
    conversation's context grow while its prompt cache stays pinned. Phoenix
    exposes the trace id on the span, LiteLLM/OTel carry ``session.id`` or
    ``gen_ai.conversation.id`` — any one is enough.
    """
    for getter in (
        lambda: span.get("trace_id"),
        lambda: (span.get("context") or {}).get("trace_id"),
        lambda: attr(span, "session.id"),
        lambda: attr(span, "gen_ai.conversation.id"),
        lambda: attr(span, "context.trace_id"),
    ):
        try:
            value = getter()
        except (AttributeError, TypeError):
            value = None
        if value:
            return str(value)
    return None


def span_metrics(span: dict) -> dict:
    """Extract the metrics the heuristics care about from one LLM span.

    Returns a flat dict with defaulted zeros so aggregation is simple. Values
    that are genuinely absent come back as ``None`` cost and ``0`` counts.
    """
    input_tokens = _number(attr(span, "gen_ai.usage.input_tokens"))
    output_tokens = _number(
        attr(span, "gen_ai.usage.completion_tokens")
    )
    if output_tokens is None:
        output_tokens = _number(attr(span, "gen_ai.usage.output_tokens"))
    cache_read = _number(attr(span, "gen_ai.usage.cache_read.input_tokens"))
    total_tokens = _number(attr(span, "gen_ai.usage.total_tokens"))
    cost = _number(attr(span, "litellm.cost.total"))

    if cache_read is None:
        # Some providers report cache reads flat under usage.
        cache_read = _number(attr(span, "gen_ai.usage.prompt_tokens_details.cached_tokens"))
    if cache_read is None:
        cache_read = 0.0
    if input_tokens is None:
        input_tokens = 0.0
    if total_tokens is None:
        total_tokens = input_tokens + (output_tokens or 0.0)

    uncached_input = max(0.0, input_tokens - cache_read)

    finish = attr(span, "gen_ai.response.finish_reasons")
    if isinstance(finish, str):
        finish = [finish]
    finish = finish or []
    is_tool_call = any(str(f).lower() in ("tool_calls", "tool_call") for f in finish)

    # Three model fields, deliberately kept separate. ``gen_ai.response.model``
    # is the model that actually served the call and is what pricing must use;
    # the provider/request fields can disagree with it (a routing mismatch), and
    # silently collapsing that disagreement is how a cost-bearing model ends up
    # booked at $0.00 in the per-model breakdown.
    response_model = attr(span, "gen_ai.response.model")
    provider_model = attr(span, "litellm.provider_model") or attr(
        span, "litellm.provider.model"
    )
    request_model = attr(span, "gen_ai.request.model")
    model = response_model or provider_model or request_model
    status = (span.get("status_code") or "").upper()
    error_code, is_insufficient_balance = _error_details(span)

    return {
        "cost": cost,
        "start_time": _span_start(span),
        "conversation_id": _conversation_id(span),
        "prompt_tokens": input_tokens,
        "input_tokens": input_tokens,
        "uncached_input_tokens": uncached_input,
        "cache_read_tokens": cache_read,
        "output_tokens": output_tokens or 0.0,
        "total_tokens": total_tokens or 0.0,
        "cache_hit_ratio": (cache_read / input_tokens) if input_tokens else None,
        "is_tool_call": bool(is_tool_call),
        "model": model,
        "response_model": response_model,
        "provider_model": provider_model,
        "request_model": request_model,
        "status_code": status,
        "error_code": error_code,
        "is_insufficient_balance": is_insufficient_balance,
        "is_error": status == "ERROR",
    }


class PhoenixClient:
    """Read-only client for Phoenix trace spans over a window."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        project: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        api_key: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.project = project or DEFAULT_PROJECT
        self._owns_client = client is None
        # Phoenix 21+ enables auth for non-loopback binds, so /v1 rejects
        # anonymous requests. Set the header on the client, not per call, so an
        # injected `client` keeps whatever auth it was built with.
        headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.Client(timeout=timeout, headers=headers)

    def fetch_llm_spans(self, start_iso: str, end_iso: str, *, pad_seconds: int = 0) -> list[dict]:
        """Fully paginate LLM spans with ``start_iso <= start < end_iso``.

        ``pad_seconds`` widens the window on both sides so a trace whose start
        barely straddles the interval boundary is still caught (Phoenix bounds
        on trace/span *start* time). Returns the raw span dicts in arrival order.
        """
        spans: list[dict] = []
        if pad_seconds:
            try:
                start = _shift_iso(start_iso, -pad_seconds)
                end = _shift_iso(end_iso, pad_seconds)
            except ValueError:
                start, end = start_iso, end_iso
        else:
            start, end = start_iso, end_iso

        params: dict[str, Any] = {
            "start_time": start,
            "end_time": end,
            "span_kind": "LLM",
            "limit": PAGE_SIZE,
        }
        cursor: str | None = None
        while True:
            if cursor:
                params["cursor"] = cursor
            else:
                params.pop("cursor", None)
            url = self.base_url + SPANS_PATH.format(project=self.project)
            try:
                resp = self._client.get(url, params=params)
                resp.raise_for_status()
                body = resp.json()
            except httpx.HTTPError as exc:
                logger.warning("Phoenix spans fetch failed: %s", exc)
                raise

            data = body.get("data") or body.get("spans") or []
            spans.extend(data)
            cursor = body.get("next_cursor")
            if not cursor:
                break
            if len(spans) > 20_000:  # safety valve
                logger.warning("Phoenix span fetch exceeded 20k cap; stopping")
                break
        return spans

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


def _shift_iso(iso: str, seconds: int) -> str:
    from datetime import UTC, datetime, timedelta

    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return (dt + timedelta(seconds=seconds)).isoformat()


def client_from_env() -> PhoenixClient:
    """Build a PhoenixClient from environment configuration (never raises on
    missing config — callers decide whether Phoenix is configured)."""
    import os

    try:
        timeout = float(os.environ.get("PHOENIX_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS))
    except (TypeError, ValueError):
        timeout = DEFAULT_TIMEOUT_SECONDS
    return PhoenixClient(
        base_url=os.environ.get("PHOENIX_BASE_URL"),
        project=os.environ.get("PHOENIX_PROJECT", DEFAULT_PROJECT),
        timeout=timeout,
        api_key=os.environ.get("PHOENIX_API_KEY") or None,
    )


def is_configured() -> bool:
    """True when Phoenix is configured (an explicit base URL was supplied)."""
    import os

    return bool(os.environ.get("PHOENIX_BASE_URL"))
