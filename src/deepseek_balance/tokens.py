"""LLM token-usage statistics from Arize Phoenix spans.

The balance tracker knows what was *spent*; the spans know how many tokens
bought it. This module pulls LLM spans for the trailing window on a slow
schedule and stores hourly totals in SQLite, so the UI can show the last week
without querying Phoenix on every page load (a week of spans is a slow query
and Phoenix goes down independently of the balance poller).

Hourly UTC buckets are the storage unit. Day boundaries are a *viewer* concern
— the browser sends its local `now`, and the read path re-buckets the hours
into that viewer's local days, the same way the spend charts do.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

from .db import BalanceDB
from .phoenix import PhoenixClient, span_metrics

logger = logging.getLogger("deepseek_balance.tokens")

DEFAULT_USAGE_DAYS = 7
# One extra day is fetched beyond the requested window: a viewer ahead of UTC
# (e.g. UTC+12) has already started "today" while UTC is still on the previous
# date, so the local week begins before UTC midnight of the window start.
FETCH_BUFFER_DAYS = 1
# Fetch the window in day-sized queries rather than one multi-day query.
# Phoenix plans a multi-day spans query for tens of seconds per page (a week
# takes ~30s/page, so the 20k cap is an hour of hammering), while a one-day
# query answers in ~0.2s. Same spans, ~100x faster.
FETCH_CHUNK = timedelta(days=1)

_TOKEN_FIELDS = (
    "input_tokens",
    "cache_read_tokens",
    "uncached_input_tokens",
    "output_tokens",
    "total_tokens",
)


def _hour_floor(dt: datetime) -> datetime:
    return dt.replace(minute=0, second=0, microsecond=0)


def aggregate_hourly(spans: list[dict]) -> dict[str, dict]:
    """Sum span metrics into UTC hour buckets keyed by ISO hour start.

    Spans without a parseable start time cannot be attributed to a day and are
    skipped (counted by the caller's span total, so the difference is visible
    in the sync report).
    """
    buckets: dict[str, dict] = {}
    for span in spans:
        metrics = span_metrics(span)
        start = metrics.get("start_time")
        if not start:
            continue
        try:
            when = datetime.fromisoformat(start).astimezone(UTC)
        except ValueError:
            continue
        hour = _hour_floor(when).isoformat()
        bucket = buckets.get(hour)
        if bucket is None:
            bucket = {
                "hour_utc": hour,
                "requests": 0,
                **{field: 0.0 for field in _TOKEN_FIELDS},
                "cost": 0.0,
                "costed_requests": 0,
            }
            buckets[hour] = bucket
        bucket["requests"] += 1
        for field in _TOKEN_FIELDS:
            bucket[field] += float(metrics.get(field) or 0.0)
        cost = metrics.get("cost")
        if cost is not None:
            bucket["cost"] += float(cost)
            bucket["costed_requests"] += 1
    return dict(sorted(buckets.items()))


class TokenUsageService:
    """Syncs Phoenix LLM spans into hourly SQLite buckets."""

    def __init__(
        self,
        db: BalanceDB,
        phoenix: PhoenixClient | None,
        *,
        days: int = DEFAULT_USAGE_DAYS,
    ) -> None:
        self.db = db
        self.phoenix = phoenix
        self.days = max(1, int(days))

    def sync(self, now: datetime | None = None) -> dict:
        """Fetch the trailing window from Phoenix and rebuild its buckets.

        On failure the previous cached buckets and ``synced_at`` are kept; only
        the failure is recorded, so a Phoenix outage shows stale data plus an
        error instead of blanking the page.
        """
        now_utc = (now or datetime.now(UTC)).astimezone(UTC)
        start = _hour_floor(now_utc - timedelta(days=self.days + FETCH_BUFFER_DAYS))
        attempted_at = now_utc.isoformat()
        if self.phoenix is None:
            error = "Phoenix is not configured (set PHOENIX_BASE_URL)"
            self.db.record_token_sync(attempted_at=attempted_at, error=error)
            return {"ok": False, "error": error, "spans": 0, "hours": 0}
        try:
            spans = []
            cursor = start
            while cursor < now_utc:
                chunk_end = min(cursor + FETCH_CHUNK, now_utc)
                spans.extend(
                    self.phoenix.fetch_llm_spans(cursor.isoformat(), chunk_end.isoformat())
                )
                cursor = chunk_end
        except Exception as exc:  # noqa: BLE001 — an outage must not kill the job
            logger.warning("token usage sync failed: %s", exc)
            self.db.record_token_sync(attempted_at=attempted_at, error=str(exc))
            return {"ok": False, "error": str(exc), "spans": 0, "hours": 0}

        buckets = aggregate_hourly(spans)
        rows = [b for hour, b in buckets.items() if hour >= start.isoformat()]
        self.db.replace_token_usage(start.isoformat(), rows, attempted_at)
        self.db.record_token_sync(
            attempted_at=attempted_at,
            synced_at=attempted_at,
            window_start=start.isoformat(),
            window_end=now_utc.isoformat(),
            span_count=len(spans),
        )
        return {
            "ok": True,
            "spans": len(spans),
            "hours": len(rows),
            "window_start": start.isoformat(),
            "window_end": now_utc.isoformat(),
        }


def _empty_day(date: str, complete: bool) -> dict:
    return {
        "date": date,
        "complete": complete,
        "requests": 0,
        "input_tokens": 0.0,
        "cache_read_tokens": 0.0,
        "uncached_input_tokens": 0.0,
        "output_tokens": 0.0,
        "total_tokens": 0.0,
        "cost": 0.0,
        "cache_hit_ratio": None,
    }


def daily_token_usage(db: BalanceDB, now: datetime, *, days: int = DEFAULT_USAGE_DAYS) -> dict:
    """Re-bucket hourly usage into the viewer's local days.

    Returns one entry per local day in ``[today - (days-1), today]`` (zero-filled
    days included: a quiet day is a fact), with today marked ``complete: false``.
    ``totals`` sums the whole window; ``avg_tokens_per_complete_day`` averages
    complete days only so a half-finished today does not drag it down.
    """
    days = max(1, int(days))
    tz = now.tzinfo or UTC
    local_now = now.astimezone(tz)
    sod = local_now.replace(hour=0, minute=0, second=0, microsecond=0)
    first = sod - timedelta(days=days - 1)
    today = sod.date()

    rows = db.token_usage_hourly(
        first.astimezone(UTC).isoformat(),
        before_iso=(local_now.astimezone(UTC) + timedelta(seconds=1)).isoformat(),
    )
    by_day: dict[str, dict] = {}
    for row in rows:
        try:
            hour_local = datetime.fromisoformat(row["hour_utc"]).astimezone(tz)
        except ValueError:
            continue
        day_iso = hour_local.date().isoformat()
        bucket = by_day.setdefault(day_iso, _empty_day(day_iso, hour_local.date() < today))
        bucket["requests"] += int(row.get("requests") or 0)
        for field in _TOKEN_FIELDS + ("cost",):
            bucket[field] += float(row.get(field) or 0.0)

    series: list[dict] = []
    cursor = first.date()
    while cursor <= today:
        day_iso = cursor.isoformat()
        bucket = by_day.get(day_iso) or _empty_day(day_iso, cursor < today)
        bucket["complete"] = cursor < today
        if bucket["input_tokens"] > 0:
            bucket["cache_hit_ratio"] = bucket["cache_read_tokens"] / bucket["input_tokens"]
        series.append(bucket)
        cursor += timedelta(days=1)

    totals = {
        "requests": sum(d["requests"] for d in series),
        "cost": sum(d["cost"] for d in series),
        **{field: sum(d[field] for d in series) for field in _TOKEN_FIELDS},
    }
    totals["cache_hit_ratio"] = (
        totals["cache_read_tokens"] / totals["input_tokens"]
        if totals["input_tokens"] > 0
        else None
    )
    complete = [d for d in series if d["complete"]]
    totals["complete_days"] = len(complete)
    totals["avg_tokens_per_complete_day"] = (
        sum(d["total_tokens"] for d in complete) / len(complete) if complete else None
    )
    return {
        "days": days,
        "start_date": first.date().isoformat(),
        "end_date": today.isoformat(),
        "series": series,
        "totals": totals,
    }
