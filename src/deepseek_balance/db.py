"""SQLite storage for balance snapshots (WAL mode).

The poller writes one row per poll (successes and explicit gap rows alike);
the FastAPI read endpoints query this same database.

Since the "why was this high?" analysis materializes a registry of unusually
high spend intervals and the diagnosis the Phoenix dive produced for each, two
more tables live here: ``high_intervals`` (a stable record of each spike once,
keyed by its UTC interval start) and ``interval_diagnostics`` (the heuristic
explanation / investigation flag). All writes are idempotent upserts so the
analysis job and backfill can run repeatedly without duplicating rows.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS balance_snapshots (
  ts TEXT PRIMARY KEY,            -- ISO8601 UTC, completion time
  scheduled_ts TEXT,              -- ISO8601 UTC grid slot the poll was meant for (NULL on legacy rows)
  currency TEXT,
  total_balance REAL,
  granted_balance REAL,
  topped_up_balance REAL,
  is_available INTEGER,
  http_status INTEGER,
  raw TEXT                        -- full JSON response
);

-- One row per detected "unusually high" spend interval (UTC start = PK), so a
-- spike is recorded once regardless of how many times detection runs. The
-- thresholds used to call it a spike are kept for audit / re-tuning.
CREATE TABLE IF NOT EXISTS high_intervals (
  start_utc TEXT PRIMARY KEY,     -- ISO8601 UTC, slice start
  end_utc TEXT,
  slice_minutes INTEGER,
  spend REAL,                     -- balance drop attributed to the interval
  spike_threshold REAL,           -- median + SPIKE_MULT*MAD used (audit)
  median_interval REAL,
  day TEXT,                       -- local day (server TZ) the interval fell in
  detected_at TEXT,               -- when we first recorded it (UTC)
  -- Burst view of this row (see the burst-reconciliation memo): a row is one
  -- burst, keyed by its first slice's start. `lag_slices` is the attribution
  -- lag the reconciler allowed when it reconciled this burst.
  burst_id TEXT,
  member_slice_count INTEGER,
  lag_slices INTEGER,
  -- Phoenix-dive health: how many times we tried, the last failure (NULL once a
  -- diagnosis lands), and when. Bounds retries so a window whose Phoenix query
  -- keeps failing is reported as failed rather than "pending" forever.
  analysis_attempts INTEGER DEFAULT 0,
  analysis_error TEXT,
  last_attempt_at TEXT
);

-- The Phoenix-trace diagnosis for a high interval. Keyed by the same UTC
-- interval start so re-analysis overwrites rather than duplicates.
CREATE TABLE IF NOT EXISTS interval_diagnostics (
  start_utc TEXT PRIMARY KEY,
  reason TEXT,                    -- stable machine key, e.g. 'bloated_context'
  reason_label TEXT,              -- human sentence
  actionable INTEGER,
  investigate INTEGER,            -- 1 => could not explain, needs a human
  window_spend REAL,              -- interval spend (balance drop) we tried to explain
  reconciled_cost REAL,           -- token-derived cost at the window's pricing band (expected)
  reconciled_cost_litellm REAL,   -- sum of litellm.cost.total (flat, peak-rate) over the window
  pricing_band TEXT,              -- peak | off_peak | mixed (DeepSeek band for the window)
  peak_overlap_minutes REAL,      -- minutes of the window that were peak-priced
  peak_premium_usd REAL,          -- extra cost of the peak band over off-peak rates
  explained_cost_pct REAL,        -- reconciled_cost / window_drop * 100
  window_drop REAL,               -- balance movement over the traced (lag-padded) window
  traced_cost REAL,               -- reconciled_cost, i.e. the numerator the ratio used
  request_count INTEGER,
  cache_read_tokens INTEGER,
  uncached_input_tokens INTEGER,
  output_tokens INTEGER,
  cache_hit_ratio REAL,
  error_count INTEGER,
  tool_call_count INTEGER,
  top_models TEXT,                -- JSON list of {model, cost, requests}
  summary TEXT,                   -- one-line human explanation
  payload TEXT,                   -- full JSON diagnosis (signals, for tuning)
  analyzed_at TEXT,               -- when the dive last ran (UTC)
  balance_start_ts TEXT,          -- snapshot ts whose balance opens the window
  balance_start REAL,             -- total_balance at balance_start_ts
  balance_end_ts TEXT,            -- snapshot ts whose balance closes the window
  balance_end REAL,               -- total_balance at balance_end_ts
  prior_burst_start_utc TEXT,     -- referenced prior burst window (settlement lag)
  prior_burst_end_utc TEXT,
  prior_burst_reason TEXT,        -- the burst's own primary reason
  -- Burst-level reconciliation: a row is one burst (or a one-member burst when
  -- detection had no neighbours to fold in). `signature` is the actionable
  -- traffic shape, separable from the attribution-health `reason`.
  burst_id TEXT,
  burst_start_utc TEXT,
  burst_end_utc TEXT,
  burst_spend REAL,               -- merged delta over the burst's member slices
  member_slice_count INTEGER,     -- slices folded into this burst
  reconciled_cost_lag_slices INTEGER,  -- lag (in slices) allowed when attributing spans
  signature TEXT,
  conversation_count INTEGER,
  top_conversation_id TEXT,
  prefix_tokens REAL,             -- modal prompt-cache size (cache_prefix_unstable)
  peak_prompt_tokens REAL         -- largest prompt seen in the conversation
);

-- Hourly LLM token usage (UTC hour buckets), synced from Phoenix spans so the
-- UI can show the last week without querying Phoenix on every page load. Kept
-- at hour granularity so any viewer timezone can re-bucket it to local days.
CREATE TABLE IF NOT EXISTS token_usage_hourly (
  hour_utc TEXT PRIMARY KEY,      -- ISO8601 UTC, truncated to the hour
  requests INTEGER NOT NULL DEFAULT 0,
  input_tokens REAL NOT NULL DEFAULT 0,
  cache_read_tokens REAL NOT NULL DEFAULT 0,
  uncached_input_tokens REAL NOT NULL DEFAULT 0,
  output_tokens REAL NOT NULL DEFAULT 0,
  total_tokens REAL NOT NULL DEFAULT 0,
  cost REAL NOT NULL DEFAULT 0,   -- sum of litellm.cost.total where reported
  costed_requests INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT
);

-- Single-row sync state for token usage (last success + last failure).
CREATE TABLE IF NOT EXISTS token_sync (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  synced_at TEXT,
  window_start TEXT,
  window_end TEXT,
  span_count INTEGER,
  last_attempt_at TEXT,
  last_error TEXT
);
"""


def _json(value) -> str | None:
    return json.dumps(value) if value is not None else None


def _money_differs(a: float | None, b: float | None, *, tol: float = 1e-6) -> bool:
    """True when two USD figures differ beyond storage noise.

    Spend is a sum of cent-quantized drops, so an exact float compare would
    invalidate a diagnosis on a bit-level wobble; a sub-cent tolerance keeps
    re-diagnosis tied to a real change in the burst's money.
    """
    if a is None or b is None:
        return a is not b
    return abs(float(a) - float(b)) > tol


class BalanceDB:
    """Thin thread-safe wrapper around a WAL-mode SQLite connection."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(SCHEMA)
        self._migrate()

    # Columns added after the initial schema; ALTERed in on existing DBs.
    _DIAGNOSTIC_ADDED_COLUMNS = (
        ("balance_start_ts", "TEXT"),
        ("balance_start", "REAL"),
        ("balance_end_ts", "TEXT"),
        ("balance_end", "REAL"),
        ("prior_burst_start_utc", "TEXT"),
        ("prior_burst_end_utc", "TEXT"),
        ("prior_burst_reason", "TEXT"),
        ("reconciled_cost_litellm", "REAL"),
        ("window_drop", "REAL"),
        ("traced_cost", "REAL"),
        ("pricing_band", "TEXT"),
        ("peak_overlap_minutes", "REAL"),
        ("peak_premium_usd", "REAL"),
        ("signature", "TEXT"),
        ("burst_id", "TEXT"),
        ("burst_start_utc", "TEXT"),
        ("burst_end_utc", "TEXT"),
        ("burst_spend", "REAL"),
        ("member_slice_count", "INTEGER"),
        ("reconciled_cost_lag_slices", "INTEGER"),
        ("conversation_count", "INTEGER"),
        ("top_conversation_id", "TEXT"),
        ("prefix_tokens", "REAL"),
        ("peak_prompt_tokens", "REAL"),
    )

    def _migrate(self) -> None:
        """Bring existing DBs up to date (CREATE IF NOT EXISTS won't add columns)."""
        with self._lock:
            cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(balance_snapshots)")}
            if "scheduled_ts" not in cols:
                self._conn.execute(
                    "ALTER TABLE balance_snapshots ADD COLUMN scheduled_ts TEXT"
                )
            interval_cols = {
                r["name"] for r in self._conn.execute("PRAGMA table_info(high_intervals)")
            }
            for name, decl in (
                ("burst_id", "TEXT"),
                ("member_slice_count", "INTEGER"),
                ("lag_slices", "INTEGER"),
                ("analysis_attempts", "INTEGER"),
                ("analysis_error", "TEXT"),
                ("last_attempt_at", "TEXT"),
            ):
                if name not in interval_cols:
                    self._conn.execute(
                        f"ALTER TABLE high_intervals ADD COLUMN {name} {decl}"
                    )
            diag_cols = {
                r["name"]
                for r in self._conn.execute("PRAGMA table_info(interval_diagnostics)")
            }
            for name, decl in self._DIAGNOSTIC_ADDED_COLUMNS:
                if name not in diag_cols:
                    self._conn.execute(
                        f"ALTER TABLE interval_diagnostics ADD COLUMN {name} {decl}"
                    )
            self._conn.commit()

    def insert_snapshot(
        self,
        *,
        ts: str,
        scheduled_ts: str | None = None,
        currency: str | None,
        total_balance: float | None,
        granted_balance: float | None,
        topped_up_balance: float | None,
        is_available: bool,
        http_status: int | None,
        raw: str,
    ) -> None:
        """Insert one snapshot row. ts is the primary key (upsert-safe)."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO balance_snapshots (
                  ts, scheduled_ts, currency, total_balance, granted_balance,
                  topped_up_balance, is_available, http_status, raw
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(ts) DO UPDATE SET
                  scheduled_ts=excluded.scheduled_ts,
                  currency=excluded.currency,
                  total_balance=excluded.total_balance,
                  granted_balance=excluded.granted_balance,
                  topped_up_balance=excluded.topped_up_balance,
                  is_available=excluded.is_available,
                  http_status=excluded.http_status,
                  raw=excluded.raw
                """,
                (
                    ts,
                    scheduled_ts,
                    currency,
                    total_balance,
                    granted_balance,
                    topped_up_balance,
                    1 if is_available else 0,
                    http_status,
                    raw,
                ),
            )
            self._conn.commit()

    # --- high-interval registry -------------------------------------------------

    def record_high_interval(
        self,
        *,
        start_utc: str,
        end_utc: str,
        slice_minutes: int,
        spend: float,
        spike_threshold: float | None,
        median_interval: float | None,
        day: str,
        detected_at: str,
        burst_id: str | None = None,
        member_slice_count: int | None = None,
        lag_slices: int | None = None,
    ) -> None:
        """Idempotently record one unusually-high interval / burst (upsert on start).

        Detection can *grow* a burst after it was first recorded (later balance
        snapshots reveal that a flush was spread over more slices). Its extent
        and spend are the denominator the diagnosis divides into, so a diagnosis
        computed for the old shape is stale and must be invalidated: otherwise
        ``high_intervals_unanalyzed`` never returns the row again and the table
        keeps a 679% ratio for a burst that now reconciles at ~100%. The same
        guard catches a diagnosis whose stored burst bounds no longer match.
        """
        with self._lock:
            prev = self._conn.execute(
                "SELECT end_utc, spend, member_slice_count FROM high_intervals "
                "WHERE start_utc = ?",
                (start_utc,),
            ).fetchone()
            diag = self._conn.execute(
                "SELECT burst_end_utc, burst_spend FROM interval_diagnostics "
                "WHERE start_utc = ?",
                (start_utc,),
            ).fetchone()
            self._conn.execute(
                """
                INSERT INTO high_intervals (
                  start_utc, end_utc, slice_minutes, spend,
                  spike_threshold, median_interval, day, detected_at,
                  burst_id, member_slice_count, lag_slices
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(start_utc) DO UPDATE SET
                  end_utc=excluded.end_utc,
                  slice_minutes=excluded.slice_minutes,
                  spend=excluded.spend,
                  spike_threshold=excluded.spike_threshold,
                  median_interval=excluded.median_interval,
                  day=excluded.day,
                  burst_id=excluded.burst_id,
                  member_slice_count=excluded.member_slice_count,
                  lag_slices=excluded.lag_slices
                """,
                (
                    start_utc, end_utc, slice_minutes, spend,
                    spike_threshold, median_interval, day, detected_at,
                    burst_id, member_slice_count, lag_slices,
                ),
            )
            shape_changed = prev is not None and (
                prev["end_utc"] != end_utc
                or _money_differs(prev["spend"], spend)
                or (prev["member_slice_count"] or 1) != (member_slice_count or 1)
            )
            diag_stale = diag is not None and (
                diag["burst_end_utc"] != end_utc
                or (
                    diag["burst_spend"] is not None
                    and _money_differs(diag["burst_spend"], spend)
                )
            )
            if shape_changed or diag_stale:
                self._conn.execute(
                    "DELETE FROM interval_diagnostics WHERE start_utc = ?",
                    (start_utc,),
                )
                self._conn.execute(
                    "UPDATE high_intervals SET analysis_attempts = 0, "
                    "analysis_error = NULL WHERE start_utc = ?",
                    (start_utc,),
                )
            self._conn.commit()

    def _high_row(self, start_utc: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM high_intervals WHERE start_utc = ?", (start_utc,)
            ).fetchone()
        return dict(row) if row else None

    def high_intervals_unanalyzed(
        self, since_utc: str, limit: int = 200
    ) -> list[dict]:
        """Recorded high intervals since `since_utc` that lack a diagnosis yet.

        Ordered by fewest attempts first (then newest), so a window whose
        Phoenix query keeps failing cannot starve the ones that would succeed:
        each pass works through the least-tried rows before retrying a stuck one.
        """
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT h.* FROM high_intervals h
                LEFT JOIN interval_diagnostics d ON d.start_utc = h.start_utc
                WHERE h.start_utc >= ? AND d.start_utc IS NULL
                ORDER BY COALESCE(h.analysis_attempts, 0) ASC, h.start_utc DESC
                LIMIT ?
                """,
                (since_utc, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def record_analysis_failure(
        self, *, start_utc: str, error: str, at: str
    ) -> int:
        """Record a failed Phoenix dive for one high interval; return the attempt count.

        Increments ``analysis_attempts`` and stores ``analysis_error`` /
        ``last_attempt_at`` so the failure is durable and visible (the row keeps
        its "no diagnosis" state, but the UI can say *why* instead of implying a
        pass is still coming). The attempt count is what bounds retries.
        """
        with self._lock:
            self._conn.execute(
                """
                UPDATE high_intervals
                SET analysis_attempts = COALESCE(analysis_attempts, 0) + 1,
                    analysis_error = ?,
                    last_attempt_at = ?
                WHERE start_utc = ?
                """,
                (error, at, start_utc),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT analysis_attempts FROM high_intervals WHERE start_utc = ?",
                (start_utc,),
            ).fetchone()
        return int(row["analysis_attempts"]) if row and row["analysis_attempts"] else 0

    def high_intervals_between(self, start_utc: str, end_utc: str) -> list[dict]:
        """Recorded high intervals overlapping ``[start_utc, end_utc]``.

        Used when a burst's lag-padded Phoenix window needs the neighbouring
        bursts so a span that falls in two overlapping windows is attributed to
        the nearest one (never double counted).
        """
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM high_intervals
                WHERE end_utc >= ? AND start_utc <= ?
                ORDER BY start_utc ASC
                """,
                (start_utc, end_utc),
            ).fetchall()
        return [dict(r) for r in rows]

    def high_intervals_with_diagnostics(
        self,
        *,
        limit: int = 25,
        before_utc: str | None = None,
        status: str | None = None,
    ) -> tuple[list[dict], bool]:
        """Diagnosed high intervals, newest first, joined with their diagnosis.

        Returns ``(rows, has_more)`` for paging. Each row carries the high
        interval fields plus ``diagnosis`` (the matching diagnostic dict, or
        None when it is still being analysed). ``before_utc`` pages to older
        rows than a cursor timestamp. ``status`` narrows the set to a single
        diagnosis state: ``investigate`` (spend Phoenix couldn't explain),
        ``actionable`` (a real optimisation candidate), ``fine`` (benign /
        well-cached high activity), or ``pending`` (recorded but not yet
        analysed). Pass ``None`` or ``"all"`` for every status.
        """
        # Status predicates match the precedence used by the UI (and mirror
        # Phoenix's diagnostic buckets): investigate > actionable > fine.
        status_predicates = {
            "investigate": "d.analyzed_at IS NOT NULL AND d.investigate = 1",
            "actionable": (
                "d.analyzed_at IS NOT NULL AND d.investigate = 0 AND d.actionable = 1"
            ),
            "fine": (
                "d.analyzed_at IS NOT NULL AND d.investigate = 0 AND d.actionable = 0"
            ),
            "pending": "d.analyzed_at IS NULL",
        }
        sql = """
            SELECT h.*, d.* FROM high_intervals h
            LEFT JOIN interval_diagnostics d ON d.start_utc = h.start_utc
        """
        params: list = []
        clauses: list[str] = []
        if before_utc is not None:
            clauses.append("h.start_utc < ?")
            params.append(before_utc)
        if status and status != "all":
            if status not in status_predicates:
                raise ValueError(
                    "status must be one of: all, investigate, actionable, fine, pending"
                )
            clauses.append(status_predicates[status])
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY h.start_utc DESC LIMIT ?"
        params.append(limit + 1)  # fetch one extra to know if more pages exist
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()

        has_more = len(rows) > limit
        rows = rows[:limit]
        out: list[dict] = []
        for r in rows:
            r = dict(r)
            diag = None
            if r.get("analyzed_at") is not None:
                diag = {
                    "reason": r.pop("reason"),
                    "reason_label": r.pop("reason_label"),
                    "actionable": bool(r.pop("actionable")),
                    "investigate": bool(r.pop("investigate")),
                    "window_spend": r.pop("window_spend"),
                    "reconciled_cost": r.pop("reconciled_cost"),
                    "reconciled_cost_litellm": r.pop("reconciled_cost_litellm", None),
                    "pricing_band": r.pop("pricing_band", None),
                    "peak_overlap_minutes": r.pop("peak_overlap_minutes", None),
                    "peak_premium_usd": r.pop("peak_premium_usd", None),
                    "explained_cost_pct": r.pop("explained_cost_pct"),
                    "window_drop": r.pop("window_drop", None),
                    "traced_cost": r.pop("traced_cost", None),
                    "request_count": r.pop("request_count"),
                    "cache_read_tokens": r.pop("cache_read_tokens"),
                    "uncached_input_tokens": r.pop("uncached_input_tokens"),
                    "output_tokens": r.pop("output_tokens"),
                    "cache_hit_ratio": r.pop("cache_hit_ratio"),
                    "error_count": r.pop("error_count"),
                    "tool_call_count": r.pop("tool_call_count"),
                    "top_models": json.loads(r.pop("top_models") or "[]"),
                    "summary": r.pop("summary"),
                    "analyzed_at": r.pop("analyzed_at"),
                    # Balance snapshot pair that produced this window's drop
                    # (T2): readable without a separate balance_history call.
                    "balance_start_ts": r.pop("balance_start_ts", None),
                    "balance_start": r.pop("balance_start", None),
                    "balance_end_ts": r.pop("balance_end_ts", None),
                    "balance_end": r.pop("balance_end", None),
                    # Referenced prior burst when this window is a lagged
                    # settlement (T1).
                    "prior_burst_start_utc": r.pop("prior_burst_start_utc", None),
                    "prior_burst_end_utc": r.pop("prior_burst_end_utc", None),
                    "prior_burst_reason": r.pop("prior_burst_reason", None),
                    # Burst-level reconciliation (see the memo): the row is one
                    # burst, reconciled with a lag allowance, labelled by the
                    # actionable `signature` as well as the health `reason`.
                    "signature": r.pop("signature", None),
                    "burst_id": r.pop("burst_id", None),
                    "burst_start_utc": r.pop("burst_start_utc", None),
                    "burst_end_utc": r.pop("burst_end_utc", None),
                    "burst_spend": r.pop("burst_spend", None),
                    "member_slice_count": r.pop("member_slice_count", None),
                    "reconciled_cost_lag_slices": r.pop("reconciled_cost_lag_slices", None),
                    "conversation_count": r.pop("conversation_count", None),
                    "top_conversation_id": r.pop("top_conversation_id", None),
                    "prefix_tokens": r.pop("prefix_tokens", None),
                    "peak_prompt_tokens": r.pop("peak_prompt_tokens", None),
                }
            out.append(
                {
                    "start_utc": r["start_utc"],
                    "end_utc": r["end_utc"],
                    "slice_minutes": r["slice_minutes"],
                    "spend": r["spend"],
                    "day": r["day"],
                    "diagnosis": diag,
                    # Phoenix-dive health, so the table can distinguish "not yet
                    # attempted" from "attempted N times and Phoenix failed".
                    "analysis_attempts": r.get("analysis_attempts") or 0,
                    "analysis_error": r.get("analysis_error"),
                    "last_attempt_at": r.get("last_attempt_at"),
                }
            )
        return out, has_more

    def high_intervals_detailed(
        self,
        *,
        limit: int = 500,
        include_signals: bool = True,
    ) -> list[dict]:
        """High intervals (newest first) with the full stored diagnosis when one
        exists, optionally including the raw signals payload that the heuristics
        kept for tuning and deeper inspection.

        Uses a LEFT JOIN so a not-yet-diagnosed (or failed) interval is still
        returned — with ``diagnosis`` None and its ``analysis_attempts`` /
        ``analysis_error`` health fields — rather than silently vanishing from
        the agent's view. Unlike high_intervals_with_diagnostics, which drives
        the compact table, this returns the complete diagnostic row.
        """
        sql = (
            "SELECT h.*, d.* FROM high_intervals h "
            "LEFT JOIN interval_diagnostics d ON d.start_utc = h.start_utc "
            "ORDER BY h.start_utc DESC LIMIT ?"
        )
        with self._lock:
            rows = self._conn.execute(sql, (limit,)).fetchall()

        out = []
        for r in rows:
            r = dict(r)
            signals = None
            if include_signals:
                payload = r.pop("payload", None)
                if payload:
                    signals = (json.loads(payload) or {}).get("signals")
            out.append(
                {
                    "start_utc": r["start_utc"],
                    "end_utc": r["end_utc"],
                    "slice_minutes": r["slice_minutes"],
                    "spend": r["spend"],
                    "day": r["day"],
                    "analysis_attempts": r.get("analysis_attempts") or 0,
                    "analysis_error": r.get("analysis_error"),
                    "diagnosis": (None if r.get("analyzed_at") is None else {
                        "reason": r["reason"],
                        "reason_label": r["reason_label"],
                        "actionable": bool(r["actionable"]),
                        "investigate": bool(r["investigate"]),
                        "window_spend": r["window_spend"],
                        "reconciled_cost": r["reconciled_cost"],
                        "reconciled_cost_litellm": r["reconciled_cost_litellm"],
                        "pricing_band": r["pricing_band"],
                        "peak_overlap_minutes": r["peak_overlap_minutes"],
                        "peak_premium_usd": r["peak_premium_usd"],
                        "explained_cost_pct": r["explained_cost_pct"],
                        "window_drop": r.get("window_drop"),
                        "traced_cost": r.get("traced_cost"),
                        "request_count": r["request_count"],
                        "cache_read_tokens": r["cache_read_tokens"],
                        "uncached_input_tokens": r["uncached_input_tokens"],
                        "output_tokens": r["output_tokens"],
                        "cache_hit_ratio": r["cache_hit_ratio"],
                        "error_count": r["error_count"],
                        "tool_call_count": r["tool_call_count"],
                        "top_models": json.loads(r["top_models"] or "[]"),
                        "summary": r["summary"],
                        "analyzed_at": r["analyzed_at"],
                        "balance_start_ts": r["balance_start_ts"],
                        "balance_start": r["balance_start"],
                        "balance_end_ts": r["balance_end_ts"],
                        "balance_end": r["balance_end"],
                        "prior_burst_start_utc": r["prior_burst_start_utc"],
                        "prior_burst_end_utc": r["prior_burst_end_utc"],
                        "prior_burst_reason": r["prior_burst_reason"],
                        "signature": r.get("signature"),
                        "burst_id": r.get("burst_id"),
                        "burst_start_utc": r.get("burst_start_utc"),
                        "burst_end_utc": r.get("burst_end_utc"),
                        "burst_spend": r.get("burst_spend"),
                        "member_slice_count": r.get("member_slice_count"),
                        "reconciled_cost_lag_slices": r.get("reconciled_cost_lag_slices"),
                        "conversation_count": r.get("conversation_count"),
                        "top_conversation_id": r.get("top_conversation_id"),
                        "prefix_tokens": r.get("prefix_tokens"),
                        "peak_prompt_tokens": r.get("peak_prompt_tokens"),
                        "signals": signals,
                    }),
                }
            )
        return out

    def clear_analyses(self) -> dict:
        """Delete every recorded high interval and its diagnosis, leaving the
        balance snapshots intact.

        Used to recompute the "why was it high?" analysis from scratch against
        the same balance history after a reconciliation change (e.g. window
        attribution). Returns a dict of the rows removed."""
        with self._lock:
            diagnostics = self._conn.execute("DELETE FROM interval_diagnostics").rowcount
            intervals = self._conn.execute("DELETE FROM high_intervals").rowcount
            self._conn.commit()
        return {"intervals_deleted": intervals, "diagnostics_deleted": diagnostics}

    # --- diagnostics ------------------------------------------------------------

    def upsert_diagnostic(self, *, start_utc: str, diag: dict) -> None:
        """Store (overwrite) the diagnosis for one high interval."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO interval_diagnostics (
                  start_utc, reason, reason_label, actionable, investigate,
                  window_spend, reconciled_cost, reconciled_cost_litellm,
                  pricing_band, peak_overlap_minutes, peak_premium_usd,
                  explained_cost_pct, window_drop, traced_cost,
                  request_count, cache_read_tokens, uncached_input_tokens,
                  output_tokens, cache_hit_ratio, error_count, tool_call_count,
                  top_models, summary, payload, analyzed_at,
                  balance_start_ts, balance_start, balance_end_ts, balance_end,
                  prior_burst_start_utc, prior_burst_end_utc, prior_burst_reason,
                  signature, burst_id, burst_start_utc, burst_end_utc, burst_spend,
                  member_slice_count, reconciled_cost_lag_slices,
                  conversation_count, top_conversation_id,
                  prefix_tokens, peak_prompt_tokens
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                          ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                          ?, ?, ?)
                ON CONFLICT(start_utc) DO UPDATE SET
                  reason=excluded.reason,
                  reason_label=excluded.reason_label,
                  actionable=excluded.actionable,
                  investigate=excluded.investigate,
                  window_spend=excluded.window_spend,
                  reconciled_cost=excluded.reconciled_cost,
                  reconciled_cost_litellm=excluded.reconciled_cost_litellm,
                  pricing_band=excluded.pricing_band,
                  peak_overlap_minutes=excluded.peak_overlap_minutes,
                  peak_premium_usd=excluded.peak_premium_usd,
                  explained_cost_pct=excluded.explained_cost_pct,
                  window_drop=excluded.window_drop,
                  traced_cost=excluded.traced_cost,
                  request_count=excluded.request_count,
                  cache_read_tokens=excluded.cache_read_tokens,
                  uncached_input_tokens=excluded.uncached_input_tokens,
                  output_tokens=excluded.output_tokens,
                  cache_hit_ratio=excluded.cache_hit_ratio,
                  error_count=excluded.error_count,
                  tool_call_count=excluded.tool_call_count,
                  top_models=excluded.top_models,
                  summary=excluded.summary,
                  payload=excluded.payload,
                  analyzed_at=excluded.analyzed_at,
                  balance_start_ts=excluded.balance_start_ts,
                  balance_start=excluded.balance_start,
                  balance_end_ts=excluded.balance_end_ts,
                  balance_end=excluded.balance_end,
                  prior_burst_start_utc=excluded.prior_burst_start_utc,
                  prior_burst_end_utc=excluded.prior_burst_end_utc,
                  prior_burst_reason=excluded.prior_burst_reason,
                  signature=excluded.signature,
                  burst_id=excluded.burst_id,
                  burst_start_utc=excluded.burst_start_utc,
                  burst_end_utc=excluded.burst_end_utc,
                  burst_spend=excluded.burst_spend,
                  member_slice_count=excluded.member_slice_count,
                  reconciled_cost_lag_slices=excluded.reconciled_cost_lag_slices,
                  conversation_count=excluded.conversation_count,
                  top_conversation_id=excluded.top_conversation_id,
                  prefix_tokens=excluded.prefix_tokens,
                  peak_prompt_tokens=excluded.peak_prompt_tokens
                """,
                (
                    start_utc,
                    diag["reason"],
                    diag["reason_label"],
                    1 if diag.get("actionable") else 0,
                    1 if diag.get("investigate") else 0,
                    diag.get("window_spend"),
                    diag.get("reconciled_cost"),
                    diag.get("reconciled_cost_litellm"),
                    diag.get("pricing_band"),
                    diag.get("peak_overlap_minutes"),
                    diag.get("peak_premium_usd"),
                    diag.get("explained_cost_pct"),
                    diag.get("window_drop"),
                    diag.get("traced_cost"),
                    diag.get("request_count", 0),
                    diag.get("cache_read_tokens", 0),
                    diag.get("uncached_input_tokens", 0),
                    diag.get("output_tokens", 0),
                    diag.get("cache_hit_ratio"),
                    diag.get("error_count", 0),
                    diag.get("tool_call_count", 0),
                    _json(diag.get("top_models")),
                    diag.get("summary"),
                    _json(diag.get("payload")),
                    diag.get("analyzed_at"),
                    diag.get("balance_start_ts"),
                    diag.get("balance_start"),
                    diag.get("balance_end_ts"),
                    diag.get("balance_end"),
                    diag.get("prior_burst_start_utc"),
                    diag.get("prior_burst_end_utc"),
                    diag.get("prior_burst_reason"),
                    diag.get("signature"),
                    diag.get("burst_id"),
                    diag.get("burst_start_utc"),
                    diag.get("burst_end_utc"),
                    diag.get("burst_spend"),
                    diag.get("member_slice_count"),
                    diag.get("reconciled_cost_lag_slices"),
                    diag.get("conversation_count"),
                    diag.get("top_conversation_id"),
                    diag.get("prefix_tokens"),
                    diag.get("peak_prompt_tokens"),
                ),
            )
            # A diagnosis landed, so the row is no longer failing: clear the
            # stored error (attempts are kept as an audit trail).
            self._conn.execute(
                "UPDATE high_intervals SET analysis_error = NULL WHERE start_utc = ?",
                (start_utc,),
            )
            self._conn.commit()

    # --- generic ----------------------------------------------------------------

    # --- token usage (Phoenix-synced hourly buckets) -------------------------

    def replace_token_usage(
        self, since_iso: str, rows: list[dict], updated_at: str
    ) -> None:
        """Replace hourly token buckets from ``since_iso`` onwards.

        A sync re-reads the whole trailing window from Phoenix, so the window
        is rebuilt from scratch (delete + insert) rather than merged: a bucket
        whose spans were corrected or expired upstream must not keep stale
        counts. Rows older than the window are dropped too, which bounds the
        table to the sync window.
        """
        with self._lock:
            self._conn.execute(
                "DELETE FROM token_usage_hourly WHERE hour_utc >= ?", (since_iso,)
            )
            self._conn.executemany(
                """
                INSERT INTO token_usage_hourly (
                  hour_utc, requests, input_tokens, cache_read_tokens,
                  uncached_input_tokens, output_tokens, total_tokens,
                  cost, costed_requests, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(hour_utc) DO UPDATE SET
                  requests=excluded.requests,
                  input_tokens=excluded.input_tokens,
                  cache_read_tokens=excluded.cache_read_tokens,
                  uncached_input_tokens=excluded.uncached_input_tokens,
                  output_tokens=excluded.output_tokens,
                  total_tokens=excluded.total_tokens,
                  cost=excluded.cost,
                  costed_requests=excluded.costed_requests,
                  updated_at=excluded.updated_at
                """,
                [
                    (
                        r["hour_utc"],
                        int(r.get("requests", 0)),
                        float(r.get("input_tokens", 0.0)),
                        float(r.get("cache_read_tokens", 0.0)),
                        float(r.get("uncached_input_tokens", 0.0)),
                        float(r.get("output_tokens", 0.0)),
                        float(r.get("total_tokens", 0.0)),
                        float(r.get("cost", 0.0)),
                        int(r.get("costed_requests", 0)),
                        updated_at,
                    )
                    for r in rows
                ],
            )
            self._conn.commit()

    def token_usage_hourly(
        self, since_iso: str, before_iso: str | None = None
    ) -> list[dict]:
        """Hourly token buckets with ``since_iso <= hour_utc < before_iso``."""
        sql = "SELECT * FROM token_usage_hourly WHERE hour_utc >= ?"
        params: list[str] = [since_iso]
        if before_iso is not None:
            sql += " AND hour_utc < ?"
            params.append(before_iso)
        sql += " ORDER BY hour_utc ASC"
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [dict(r) for r in rows]

    def record_token_sync(
        self,
        *,
        attempted_at: str,
        synced_at: str | None = None,
        window_start: str | None = None,
        window_end: str | None = None,
        span_count: int | None = None,
        error: str | None = None,
    ) -> None:
        """Record a token sync attempt (success updates ``synced_at``; failure
        keeps the previous successful sync and stores only the error)."""
        with self._lock:
            prev = self._conn.execute(
                "SELECT * FROM token_sync WHERE id = 1"
            ).fetchone()
            if synced_at is not None:
                self._conn.execute(
                    """
                    INSERT INTO token_sync (
                      id, synced_at, window_start, window_end, span_count,
                      last_attempt_at, last_error
                    ) VALUES (1, ?, ?, ?, ?, ?, NULL)
                    ON CONFLICT(id) DO UPDATE SET
                      synced_at=excluded.synced_at,
                      window_start=excluded.window_start,
                      window_end=excluded.window_end,
                      span_count=excluded.span_count,
                      last_attempt_at=excluded.last_attempt_at,
                      last_error=NULL
                    """,
                    (
                        synced_at,
                        window_start,
                        window_end,
                        span_count,
                        attempted_at,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO token_sync (
                      id, synced_at, window_start, window_end, span_count,
                      last_attempt_at, last_error
                    ) VALUES (1, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                      last_attempt_at=excluded.last_attempt_at,
                      last_error=excluded.last_error
                    """,
                    (
                        prev["synced_at"] if prev else None,
                        prev["window_start"] if prev else None,
                        prev["window_end"] if prev else None,
                        prev["span_count"] if prev else None,
                        attempted_at,
                        error,
                    ),
                )
            self._conn.commit()

    def token_sync(self) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM token_sync WHERE id = 1"
            ).fetchone()
        return dict(row) if row else None

    def earliest_ts(self) -> str | None:
        """Timestamp of the earliest snapshot that carries a balance."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT ts FROM balance_snapshots
                WHERE total_balance IS NOT NULL
                ORDER BY ts ASC LIMIT 1
                """
            ).fetchone()
        return row["ts"] if row else None

    def latest(self) -> dict | None:
        """Latest successful snapshot (available and HTTP 200)."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT ts, currency, total_balance, granted_balance,
                       topped_up_balance
                FROM balance_snapshots
                WHERE is_available = 1 AND http_status = 200
                ORDER BY ts DESC LIMIT 1
                """
            ).fetchone()
        return dict(row) if row else None

    def snapshot_at(self, slot_iso: str) -> dict | None:
        """The snapshot that a grid slot maps to, for balance-pair attribution.

        A spend slice's boundaries are grid slots (e.g. ``…T13:15:00+00:00``).
        Polls stamp ``scheduled_ts`` with the slot they were meant to cover and
        ``ts`` with the few-seconds-later completion time; prefer the scheduled
        boundary and fall back to ``ts`` for legacy rows (matching
        :func:`analytics._row_iso`).
        """
        with self._lock:
            row = self._conn.execute(
                """
                SELECT ts, scheduled_ts, total_balance
                FROM balance_snapshots
                WHERE total_balance IS NOT NULL
                  AND (scheduled_ts = ? OR (scheduled_ts IS NULL AND ts = ?))
                ORDER BY ts ASC LIMIT 1
                """,
                (slot_iso, slot_iso),
            ).fetchone()
        return dict(row) if row else None

    def first_snapshot_after(self, slot_iso: str) -> dict | None:
        """The earliest snapshot strictly after ``slot_iso`` on the poll grid.

        Used when a burst's closing snapshot is missing: the denominator must
        bracket the lag-widened fetch band rather than silently fall back to a
        narrower slot, so widen forward to the next observable snapshot.
        """
        with self._lock:
            row = self._conn.execute(
                """
                SELECT ts, scheduled_ts, total_balance
                FROM balance_snapshots
                WHERE total_balance IS NOT NULL
                  AND COALESCE(scheduled_ts, ts) > ?
                ORDER BY COALESCE(scheduled_ts, ts) ASC, ts ASC LIMIT 1
                """,
                (slot_iso,),
            ).fetchone()
        return dict(row) if row else None

    def snapshots_between_slots(self, start_iso: str, end_iso: str) -> list[dict]:
        """Snapshots on the poll grid in ``[start_iso, end_iso]`` (oldest first).

        Uses the scheduled grid slot when present (falling back to ``ts`` for
        legacy rows), matching :meth:`snapshot_at` / analytics attribution.
        """
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT ts, scheduled_ts, total_balance
                FROM balance_snapshots
                WHERE total_balance IS NOT NULL
                  AND COALESCE(scheduled_ts, ts) >= ?
                  AND COALESCE(scheduled_ts, ts) <= ?
                ORDER BY COALESCE(scheduled_ts, ts) ASC, ts ASC
                """,
                (start_iso, end_iso),
            ).fetchall()
        return [dict(r) for r in rows]

    def history(self, since_iso: str, before_iso: str | None = None) -> list[dict]:
        """All available rows with `since_iso <= ts < before_iso`, oldest first.

        `before_iso` is optional; when omitted rows are returned from
        `since_iso` onwards.
        """
        sql = """
            SELECT ts, scheduled_ts, total_balance, is_available, http_status
            FROM balance_snapshots
            WHERE ts >= ? AND total_balance IS NOT NULL
        """
        params: list[str] = [since_iso]
        if before_iso is not None:
            sql += " AND ts < ?"
            params.append(before_iso)
        sql += " ORDER BY ts ASC"
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
