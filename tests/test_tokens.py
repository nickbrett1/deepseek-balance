"""Tests for token-usage stats: hourly aggregation, Phoenix sync cache, local-day
re-bucketing, and the `/ui/tokens.json` view-model."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from deepseek_balance.app import app
from deepseek_balance.db import BalanceDB
from deepseek_balance.tokens import (
    TokenUsageService,
    aggregate_hourly,
    daily_token_usage,
)


def _span(*, start, input=1000, output=200, cached=0, cost=0.1):
    attributes = {
        "gen_ai.usage.input_tokens": input,
        "gen_ai.usage.output_tokens": output,
        "gen_ai.usage.total_tokens": input + output,
        "litellm.cost.total": cost,
    }
    if cached:
        attributes["gen_ai.usage.cache_read.input_tokens"] = cached
    return {"span_kind": "LLM", "start_time": start, "attributes": attributes}


class _FakePhoenix:
    def __init__(self, spans=None, error=None):
        self.spans = spans or []
        self.error = error
        self.calls = []

    def fetch_llm_spans(self, start, end, pad_seconds=0):
        self.calls.append((start, end))
        if self.error:
            raise self.error
        lo, hi = datetime.fromisoformat(start), datetime.fromisoformat(end)

        def in_window(span):
            stamp = span.get("start_time")
            if not stamp:
                return True
            when = datetime.fromisoformat(stamp)
            return lo <= when < hi

        return [span for span in self.spans if in_window(span)]


def _insert_hour(db: BalanceDB, hour_iso: str, **fields) -> None:
    db.replace_token_usage(
        hour_iso,
        [
            {
                "hour_utc": hour_iso,
                "requests": fields.get("requests", 1),
                "input_tokens": fields.get("input", 1000.0),
                "cache_read_tokens": fields.get("cache", 0.0),
                "uncached_input_tokens": fields.get("uncached", 1000.0),
                "output_tokens": fields.get("output", 200.0),
                "total_tokens": fields.get("total", 1200.0),
                "cost": fields.get("cost", 0.1),
                "costed_requests": 1,
            }
        ],
        hour_iso,
    )


def test_aggregate_hourly_sums_by_utc_hour_and_skips_timeless_spans():
    spans = [
        _span(start="2026-12-16T10:05:00+00:00", input=1000, cached=400, output=200, cost=0.5),
        _span(start="2026-12-16T10:55:00+00:00", input=500, cached=0, output=100, cost=0.25),
        _span(start="2026-12-16T11:10:00+00:00", input=100, output=50, cost=0.05),
        {"attributes": {}},  # no start_time -> skipped
    ]
    buckets = aggregate_hourly(spans)
    assert list(buckets) == ["2026-12-16T10:00:00+00:00", "2026-12-16T11:00:00+00:00"]
    ten = buckets["2026-12-16T10:00:00+00:00"]
    assert ten["requests"] == 2
    assert ten["input_tokens"] == 1500
    assert ten["cache_read_tokens"] == 400
    assert ten["uncached_input_tokens"] == 1100
    assert ten["output_tokens"] == 300
    assert ten["total_tokens"] == 1800
    assert ten["cost"] == pytest.approx(0.75)


def test_sync_caches_buckets_and_replaces_the_window(tmp_path):
    db = BalanceDB(str(tmp_path / "t.db"))
    now = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
    spans = [
        _span(start="2026-12-17T10:05:00+00:00", input=1000, cached=250, output=100),
        _span(start="2026-12-17T10:35:00+00:00", input=500, output=50),
    ]
    phoenix = _FakePhoenix(spans=spans)
    svc = TokenUsageService(db, phoenix, days=7)

    report = svc.sync(now=now)
    assert report["ok"] is True
    assert report["spans"] == 2
    assert report["hours"] == 1
    # Fetched in day-sized chunks (a multi-day Phoenix query is ~100x slower),
    # covering 7 days + 1 buffer day up to `now`.
    assert len(phoenix.calls) == 8
    assert phoenix.calls[0] == ("2026-12-09T12:00:00+00:00", "2026-12-10T12:00:00+00:00")
    assert phoenix.calls[-1][1] == now.isoformat()

    rows = db.token_usage_hourly("2000-01-01T00:00:00+00:00")
    assert len(rows) == 1
    assert rows[0]["hour_utc"] == "2026-12-17T10:00:00+00:00"
    assert rows[0]["requests"] == 2
    assert rows[0]["input_tokens"] == 1500
    assert rows[0]["cache_read_tokens"] == 250
    sync = db.token_sync()
    assert sync["synced_at"] == now.isoformat()
    assert sync["last_error"] is None
    assert sync["span_count"] == 2

    # A later sync rebuilds the window: a bucket Phoenix no longer reports is gone.
    svc.phoenix = _FakePhoenix(spans=[_span(start="2026-12-17T11:30:00+00:00", input=10, output=1)])
    svc.sync(now=now + timedelta(minutes=30))
    rows = db.token_usage_hourly("2000-01-01T00:00:00+00:00")
    assert [r["hour_utc"] for r in rows] == ["2026-12-17T11:00:00+00:00"]


def test_failed_sync_keeps_cached_data_and_records_error(tmp_path):
    db = BalanceDB(str(tmp_path / "t.db"))
    now = datetime(2026, 12, 17, 12, 0, tzinfo=UTC)
    svc = TokenUsageService(
        db, _FakePhoenix(spans=[_span(start="2026-12-17T10:05:00+00:00")]), days=7
    )
    svc.sync(now=now)

    svc.phoenix = _FakePhoenix(error=OSError("phoenix down"))
    report = svc.sync(now=now + timedelta(minutes=30))
    assert report["ok"] is False
    assert "phoenix down" in report["error"]

    # Cached buckets and the successful sync timestamp survive the outage.
    assert len(db.token_usage_hourly("2000-01-01T00:00:00+00:00")) == 1
    sync = db.token_sync()
    assert sync["synced_at"] == now.isoformat()
    assert sync["last_attempt_at"] == (now + timedelta(minutes=30)).isoformat()
    assert "phoenix down" in sync["last_error"]


def test_daily_usage_rebuckets_into_the_viewers_local_days(tmp_path):
    db = BalanceDB(str(tmp_path / "t.db"))
    # 2026-12-17 10:00 at UTC+2.
    now = datetime(2026, 12, 17, 10, 0, tzinfo=timezone(timedelta(hours=2)))
    # 21:00Z on the 16th is 23:00 local on the 16th; 23:00Z is 01:00 local on the 17th.
    _insert_hour(db, "2026-12-16T21:00:00+00:00", input=1000, cache=400, uncached=600, output=200, total=1200)
    _insert_hour(db, "2026-12-16T23:00:00+00:00", input=200, cache=0, uncached=200, output=100, total=300)

    data = daily_token_usage(db, now, days=7)
    assert data["start_date"] == "2026-12-11"
    assert data["end_date"] == "2026-12-17"
    assert len(data["series"]) == 7
    by_date = {d["date"]: d for d in data["series"]}
    assert by_date["2026-12-16"]["total_tokens"] == 1200
    assert by_date["2026-12-16"]["complete"] is True
    assert by_date["2026-12-17"]["total_tokens"] == 300
    assert by_date["2026-12-17"]["complete"] is False  # today is partial
    assert by_date["2026-12-17"]["cache_hit_ratio"] == 0.0
    assert by_date["2026-12-15"]["requests"] == 0  # quiet days stay in the series

    totals = data["totals"]
    assert totals["total_tokens"] == 1500
    assert totals["requests"] == 2
    assert totals["cache_read_tokens"] == 400
    assert totals["complete_days"] == 6
    assert totals["avg_tokens_per_complete_day"] == pytest.approx(1200 / 6)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "views.db"))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("POLL_INTERVAL", "1h")
    monkeypatch.delenv("PHOENIX_BASE_URL", raising=False)
    with TestClient(app) as c:
        yield c


def test_tokens_endpoint_is_honest_without_phoenix(client):
    body = client.get("/ui/tokens.json").json()
    assert body["configured"] is False
    assert body["available"] is False
    assert body["totals"]["total_tokens"] == 0
    assert len(body["series"]) == 7


def test_tokens_endpoint_serves_cached_local_days(client):
    now = datetime(2026, 12, 17, 10, 0, tzinfo=timezone(timedelta(hours=2)))
    _insert_hour(app.state.db, "2026-12-16T23:00:00+00:00", total=300)
    app.state.db.record_token_sync(
        attempted_at=now.isoformat(),
        synced_at=now.isoformat(),
        window_start="2026-12-09T00:00:00+00:00",
        window_end=now.isoformat(),
        span_count=1,
    )
    body = client.get(
        "/ui/tokens.json", params={"days": 7, "now": now.isoformat()}
    ).json()
    assert body["available"] is True
    assert body["synced_at"] == now.isoformat()
    assert body["error"] is None
    today = body["series"][-1]
    assert today["date"] == "2026-12-17"
    assert today["total_tokens"] == 300
    assert today["complete"] is False
    assert body["totals"]["total_tokens"] == 300


def test_root_static_icons_are_served_from_the_build(client, tmp_path, monkeypatch):
    from deepseek_balance import app as app_module

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>built</title>")
    (dist / "apple-touch-icon.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (dist / "manifest.webmanifest").write_text("{}")
    monkeypatch.setattr(app_module, "WEB_DIST_DIR", dist)

    icon = client.get("/apple-touch-icon.png")
    assert icon.status_code == 200
    assert icon.headers["content-type"] == "image/png"
    manifest = client.get("/manifest.webmanifest")
    assert manifest.status_code == 200
    assert manifest.headers["content-type"].startswith("application/manifest+json")
    # A non-whitelisted file in the dist dir is not served.
    (dist / "secret.txt").write_text("no")
    assert client.get("/secret.txt").status_code == 404
    assert client.get("/favicon-32.png").status_code == 404
