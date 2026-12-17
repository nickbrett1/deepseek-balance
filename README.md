# deepseek-balance

Tracks DeepSeek API spend from the source that actually knows: the account
balance. A poller snapshots the DeepSeek `/user/balance` endpoint into SQLite
(default every 5m, wall-clock anchored), and a small FastAPI service turns that
history into:

- a **Homepage widget** — a daily "heartbeat" that answers *how much did I spend
  today, is that normal, and what's the day shaping up to cost*;
- a **`/history` drill-in** — daily spend / usage-time / cost-per-hour charts,
  with robust spike detection that flags unusually high spend intervals;
- an **MCP server** agents can query for spend summaries, intervals and the
  latest balance;
- **Phoenix-backed diagnosis** — when an interval spikes, it asks Arize Phoenix
  what drove the cost and classifies it (tool-call loop, cache-miss context,
  single dominant request, etc.) instead of guessing.

Deployed on a Synology DS220+ NAS, Tailscale-only.

## Homepage widget — daily heartbeat

The homepage widget (served at `/`) is a **daily heartbeat** view rather than a
raw balance trend chart. It answers three questions at a glance:

- **Spent today & is that normal?** — today's spend compared against the median
  spend of recent complete days (`NORMAL_DAYS`, default 14), so you can tell at
  a glance whether you're on track, below average, or pacing above normal.
- **Projected spend today** — today's spend pace extended to midnight, so you
  know how much the day is shaping up to cost if the current pace holds.
- **Spend-interval summary** — over the last `SPEND_SUMMARY_HOURS` (default 24)
  the widget counts how many `SPEND_SLICE_MINUTES` intervals actually had spend
  (zero-spend intervals are ignored), plus the median interval spend. It then
  flags a single interval as **unusually high** only when its spend is a robust
  statistical outlier vs. the recent interval distribution — a spike — rather
  than when it merely exceeds a tiny share of your daily budget. This separates
  the two signals that matter: *one abnormally large interval* vs. *lots of
  ordinary usage* (many intervals, none individually high), which is fine. The
  spike rule is `median + SPIKE_MULT × MAD`, and always at least
  `SPIKE_MIN_RATIO × median`. Every spent interval is bucketed into
  **unusually high** / **around normal** / **below normal** (below = less than
  `1/NORMAL_BAND` of the median interval spend). Until there are at least
  `MIN_INTERVALS_FOR_BASELINE` spent intervals in the window, the widget says
  "not enough data" instead of guessing.

The poller defaults to `POLL_INTERVAL=5m`. Polls are anchored to the wall
clock — a poll is held until the next `:00/:05/:10` boundary and then fires on
it — rather than running on a free "interval since startup" cadence. Anchoring
to the clock keeps consecutive poll deltas steady at exactly the period and
keeps each 5-minute spend slice aligned with a poll boundary (the poller needs
a boundary per slice so a drop is attributed to the slice it ended in, which
is why the default `5m` matches the default `SPEND_SLICE_MINUTES=5`). A cron
grid is used whenever the interval divides an hour; otherwise it falls back to
an interval trigger. Tune the detection without touching code via these
environment variables:

| Env var                    | Default | Meaning                                        |
| -------------------------- | ------- | ---------------------------------------------- |
| `POLL_INTERVAL`            | `5m`    | Balance polling cadence (finer = catches faster drops; grid-anchored). |
| `MAX_GAP_MINUTES`          | `30`    | Skip comparing drops across gaps wider than this. |
| `NORMAL_DAYS`              | `14`    | Days of history used for the "typical day" baseline. |
| `SPEND_SLICE_MINUTES`      | `5`     | Width of each spend interval in the summary.   |
| `SPEND_SUMMARY_HOURS`      | `24`    | How far back the spend-interval summary looks. |
| `SPIKE_MULT`               | `3.0`   | Outlier multiple vs the interval spread (MAD). |
| `SPIKE_MIN_RATIO`          | `2.0`   | A spike must always be at least this × median. |
| `MIN_INTERVALS_FOR_BASELINE` | `10`  | Spent intervals needed before judging spikes.  |
| `NORMAL_BAND`              | `2.0`   | "Below normal" = less than 1/this × median.    |

> **Timezones:** the widget asks `/balance/daily` with the browser's local time
> (including its UTC offset), so "today", the heartbeat day, and the summary
> all align with the viewer's local day — not server UTC.

The data endpoint is `/balance/daily` (accepts an optional `now` query param
carrying the client's local time so "today" matches the viewer's timezone).

### Usage time, history & the three daily charts

The **Spend — today** summary also reports **Usage time** — a rough proxy for
how long the API was actively worked, defined as the number of spend intervals
with spend × the interval width (e.g. `SPEND_SLICE_MINUTES`).

The homepage widget (`/`) is a **compact today-only panel** with no navigation
(it is iframed by the Homepage dashboard; point your dashboard's separate
"history" link at `/history`). `/history` is the whole app and has no tabs of
its own: it opens with the same today heartbeat and interval summary the card
shows, so a tab back to the card would lead to a strict subset of the page you
are on — the card is a summary delivered into someone else's layout, not a
second view. The drill-in pairs today's heartbeat & interval summary with the
daily charts below (no horizontal scroll, so it works on a phone). Three
separate charts show the previous days
(each range has its own scale, so no dual-axis juggling):

1. **Spend per day** — total spend per complete day.
2. **Usage time per day** — minutes of active use (spent slices × width).
3. **Cost per hour** — spend ÷ active hours, shown in the **minor unit**
   (cents / fen, i.e. ×100) per hour for readability, since per-minute figures
   are tiny.

Today appears as the **rightmost dashed bar** on each chart — spend uses the
**projected** full-day amount, usage uses the partial actual so far, so an
estimate is never confused with history. A range toggle switches between the
last **14 days** (default), **last month**, and **all time**. Ranges are
**clipped to where data actually exists**, so no blank bars pad the start
before you began collecting. A summary line shows the **average** spend/day,
usage/day and cost/hour across the complete days in view (today's estimate is
excluded from those averages). Charts are fully responsive with no horizontal
scroll, so they work on a phone.

The data endpoint is `/balance/days` (`days` = number of complete days, or `0`
for all time; `now` optional for local day alignment).

## Analysis API & MCP

The per-interval classification is exposed two ways so you can dig into *why*
a period was cheap or expensive (e.g. correlating a "high" window with what
was running).

### REST API

`GET /spend/intervals` returns every spent interval over the last `hours`
(default 24), each with its start time, spend, and a `bucket` classification
(`high` / `normal` / `below`), plus the thresholds used. Narrow to one
classification with `bucket=high|normal|below`:

```bash
# All spent intervals, last 24h, 5-minute slices
curl "http://localhost:3000/spend/intervals?hours=24&slice_minutes=5"

# Only the unusually-high periods, ready for a deeper dive
curl "http://localhost:3000/spend/intervals?hours=24&slice_minutes=5&bucket=high"
```

### MCP server

An MCP server (`deepseek_balance.mcp_server`) lets an agent query the same
data as tools. Run it over **stdio** (for local agents):

```bash
python -m deepseek_balance.mcp_server          # or: deepseek-balance-mcp
```

or over **Streamable HTTP** (for remote agents). The `mcp` service in
`docker-compose.yml` exposes it on `:3100` (endpoint `http://<host>:3100/mcp`).

Tools exposed:

| Tool                    | Purpose                                                        |
| ----------------------- | -------------------------------------------------------------- |
| `spend_summary`         | Aggregate counts of high / normal / below intervals + thresholds. |
| `list_spend_intervals`  | Individual intervals, optionally filtered by `bucket`.         |
| `get_balance_latest`    | Most recent balance snapshot.                                  |
| `balance_history`       | Raw balance snapshots over the last `hours`.                   |

## Doppler

This project uses Doppler for secrets from the shared `common` project
(config `dev`) — no per-repo Doppler project is created. First use (links
the shared project and `dev` config):

```bash
doppler setup --project common --config dev
```

If your repo needs app-specific secrets that shouldn't live in the shared
`common` project, regenerate it with the doppler capability set to
`projectStrategy: "new"` to get a dedicated project.

The Doppler CLI is installed in the devcontainer — it must be on PATH for the
VS Code extension and `doppler run` to work. Auth is persisted via the host
`~/.doppler` bind-mount.

### Env-var precedence (read this if `doppler run` hits the wrong project)

Doppler resolves its target as **environment variables > `doppler.yaml` >
`~/.doppler` scoped config**. If your shell — or the session that launched
the devcontainer (e.g. an agent runtime) — exports `DOPPLER_PROJECT` /
`DOPPLER_CONFIG` / `DOPPLER_ENVIRONMENT`, those silently override this
repo's `doppler.yaml` and every `doppler` command targets the wrong
project. The devcontainer's post-create setup pins this repo's context
(`common`/`dev`) in `~/.bashrc` and `~/.zshrc` and warns at
setup if resolution still mismatches. To force the correct context manually:

```bash
unset DOPPLER_PROJECT DOPPLER_CONFIG DOPPLER_ENVIRONMENT
doppler setup --no-interactive --project common --config dev
```

### "Why was it high?" analysis (Phoenix deep-dive)

When a spend interval is flagged **unusually high**, the app asks Arize Phoenix
what drove it and shows the answer in a table at the bottom of the `/history`
drill-in. Phoenix runs on the `ai_proxy` Docker network; the app must be on that
network and pointed at it:

| Env var                  | Default                     | Meaning |
| ------------------------ | --------------------------- | ------- |
| `PHOENIX_BASE_URL`       | (unset = analysis disabled) | Phoenix REST base, e.g. `http://phoenix:6006`. |
| `PHOENIX_PROJECT`        | `default`                   | Phoenix project holding the LiteLLM/deepseek spans. |
| `ANALYSIS_LOOKBACK_DAYS` | `3`                         | Complete days back to detect high intervals for. |
| `PHOENIX_WINDOW_PAD_SECONDS` | `60`                    | Widen each interval when querying Phoenix (traces bound on start). |
| `PHOENIX_TIMEOUT_SECONDS` | `60`                       | Per-request timeout for a Phoenix spans query. Phoenix can be slow (seconds even for a small page); too tight a value makes every dive "timed out". |
| `ANALYSIS_INTERVAL`      | `10m`                       | Analysis job cadence (APScheduler). |
| `MAX_DIAGNOSE_PER_RUN`   | `25`                        | Cap on Phoenix dives per pass (bounds query volume). |
| `ANALYSIS_MAX_ATTEMPTS`  | `5`                         | Phoenix dives to attempt for one window before marking it failed (stops endless retries of a stuck window). |
| `BURST_GAP_SLICES`       | `1`                         | Quiet slices tolerated *inside* a burst before it splits. |
| `BURST_MERGE_GAP_SLICES` | `1`                         | Quiet slices allowed *between* two bursts before they are merged into one event. |
| `ATTRIBUTION_LAG_SLICES` | `1`                         | Slices of metering lag allowed when attributing spans to a burst. |

Detection reuses the same robust-MAD spike rule (`analytics.spend_intervals`)
over recent complete days in the **server's local timezone**, recording each
flagged interval once. For each it pulls LLM spans over the window and classifies
the cause with a deterministic, ordered heuristic (`heuristics.py`): it first
reconciles the interval's balance drop against the cost its tokens *should* have
incurred and, if the traces can't account for the spend, flags the interval
`unexplained → investigate` rather than inventing a cause. Actionable reasons
include tool-call loops, bloated (cache-miss) contexts, a single dominant
request, errors/retries, and high-concurrency cache misses; well-cached high
activity is marked benign (not an optimisation candidate).

#### Peak vs off-peak pricing

DeepSeek bills two bands: **peak hours are 01:00-04:00 and 06:00-10:00 UTC,
Monday-Friday**, and every other hour costs *half* the peak rate
(`pricing.py`). LiteLLM's price for these models is a single flat figure that
equals the **peak** column — so `litellm.cost.total` charges the peak rate
unconditionally, and an off-peak window is traced at ~2x the truth.

The reconciliation therefore compares the balance drop against
`reconciled_cost_expected` — the window's token counts priced at the published
rate for the band each request actually ran in (band per span from its start
time, falling back to the band covering most of the window) — and keeps
LiteLLM's figure as `reconciled_cost_litellm` purely as a **flat-peak
reference**: it is ~2x reality off-peak and is never the reconciled number. The
gap between them (`flat_peak_overstatement_usd`) is the flat-peak bug, surfaced
rather than silently mixed in.

Every diagnosis carries a `pricing` block: the window's `band`
(`peak` / `off_peak` / `mixed`), `peak_overlap_minutes`, and
`peak_premium_usd` (what the 2x band added over off-peak rates for the same
tokens). When the premium is material and no traffic-shape rule fits, the
window is labelled `peak_pricing` ("Peak-hour rate (2x off-peak)"); when another
reason wins, the premium is appended to that summary instead. Prices are per
model and come from the published table, verified against LiteLLM's own price
map.

Because balances are polled on a grid and cent-quantized, a burst's charges can
settle up to ~one snapshot interval *after* the tokens were consumed, landing a
trailing charge in an otherwise-idle window. When a window has no LLM spans but
the **preceding** interval carries a burst that reconciles with the drop, the
window is attributed to it (`settled_from_prior_burst`, with the referenced
burst window recorded) instead of being flagged `unexplained`. Only
`cent_quantized` (a genuine measurement floor on populated, cache-heavy
windows) and truly idle windows still reach `investigate`. Every diagnosis row
also stores the balance snapshot pair (`balance_start`/`balance_end` and their
timestamps) whose decline is the reconciliation denominator (`window_drop` /
`window_spend`) — the burst's opening snapshot to the snapshot one settling-lag
after its close — so the settlement lag is visible in the data rather than
inferred from a separate history call.

#### Burst-level reconciliation

Classifying each 5-minute slice *in isolation* was the detector's defect: a
single burst of spend can straddle a slice boundary, and because span cost is
keyed on `start_time` while the balance delta is measured per slice, the cost
lands in one slice and the money in two. The result was an over-attributed slice
(e.g. 181% "explained", silently clamped) beside an under-attributed one that
was loudly reported `unexplained` — when in fact the pair reconciles cleanly to
~100%.

The detector keeps the cheap slice scan, then **assembles slices into bursts and
reconciles, classifies and reports at burst granularity**:

- **Assembly** (`bursts.py`): a burst is a maximal run of high slices no more
  than `BURST_GAP_SLICES` apart (so one quiet slice inside a burst does not
  split it). The run is edge-expanded by one slice on each side when that
  neighbour still carries spend above the `below_floor`, folding the meter's
  settle-tail into the burst that caused it, and dropped when its combined delta
  does not reach the spike threshold. Adjacent bursts no more than
  `BURST_MERGE_GAP_SLICES` apart are then **merged** into one event, so a flush
  split over snapshots is not scored as two under-sized bursts.
- **Attribution**: span cost is summed over the burst's window padded by
  `ATTRIBUTION_LAG_SLICES` on each side. Every span belongs to exactly one
  burst — where padded windows overlap, the nearest burst (by `start_time`)
  wins, so `Σ burst_span_cost` over a day never exceeds the trace total.
- **Reconciliation**: the denominator is `window_drop` — the balance movement
  over the **same lag-padded span the traced cost covers**
  (`[burst_start, burst_end + lag]`), from the burst's opening snapshot to the
  snapshot one settling-lag after its close. Using only the member slices' own
  delta understated the movement whenever a flush was spread over several
  snapshots and produced a spurious `over_attributed` (215% for a burst that
  actually reconciled at ~100%). `window_drop` and its numerator `traced_cost`
  are stored on the row, so the ratio is reproducible without a separate history
  call; the member-slice sum is kept separately as `burst_spend`.
- **Classification**: attribution health is a band — `explained < 0.5` is
  `unexplained` (investigate), `0.5–2.0` is attributed, `> 2.0` is
  `over_attributed` (investigate). `over_attributed` is only raised when the raw
  tracer sum is *also* far above what the tokens could cost at any rate (the
  double-count fingerprint); an over-100% ratio with a sane tracer is a
  mis-sized denominator, not a double count. A zero/negative `window_drop` is
  never divided into — it reports `unexplained`. An attributed burst then picks
  a dominant **signature**.

New labels: **`over_attributed`**, **`cache_prefix_unstable`** (one
conversation whose context grows turn over turn while `cache_read` stays pinned
near the system-prompt size — the agent tool-loop that motivated this, reported
with `prefix_tokens` / `peak_prompt_tokens`), and **`tool_call_loop`**.
`unexplained` now means what it says: cost genuinely absent from the trace store
after the lag window, not a boundary artifact.

Each table row is one **burst** carrying `burst_id`, `burst_start_utc` /
`burst_end_utc`, `burst_spend`, `member_slice_count`,
`reconciled_cost_lag_slices`, `window_drop` / `traced_cost` (the ratio's actual
inputs) and `signature` (the actionable finding, separate from `reason`). Per-slice rows are retained under the burst (a slice is never
judged alone). The `spend_summary` / `today_summary` counters report the burst
count (`unusually_high_burst_count`) alongside the legacy slice count.

Endpoints: `GET /analysis/high-intervals` (paged table, newest first, `before`
cursor for paging back) and `POST /analysis/backfill` (run a pass on demand).
A startup + periodic backfill keeps the table populated once Phoenix is
reachable. `POST /analysis/backfill` is the fastest way to get a first table to
sanity-check the heuristics.

A dive that fails (Phoenix timeout / unreachable / HTTP error) is recorded on
the interval itself: `analysis_attempts`, `analysis_error` and `last_attempt_at`
are stored, and the window is retried on later passes up to
`ANALYSIS_MAX_ATTEMPTS`. After that it is left undiagnosed but **marked failed**
— the table shows "analysis failed" with the reason (and the chip turns red)
rather than a perpetual "Awaiting the next analysis pass", and `high_interval_diagnoses`
surfaces the same fields for agents. So an interval that stays unanalysed is now
diagnosable at a glance: an empty error means "no pass yet", a populated one
means "the pass ran and Phoenix failed".

For agent follow-up, the MCP server exposes `high_interval_diagnoses` (filter by
`status` = actionable / investigate / benign / pending, or by `reason`), which
returns each high interval with its reason, summary, reconciliation stats and
per-model breakdown, plus the raw signals when `include_signals` is set.

## Token usage — last week

The balance tells you what a day *cost*; Phoenix spans tell you how many tokens
bought it. When Phoenix is configured (`PHOENIX_BASE_URL`), a background job
(`TOKEN_SYNC_INTERVAL`, default `30m`) fetches LLM spans for the trailing
`TOKEN_USAGE_DAYS` (+1 day of timezone buffer) and stores hourly UTC totals in
SQLite (`token_usage_hourly`). The `/history` page re-buckets those hours into
the **viewer's local days** and shows the last 7 days: total / uncached-input /
cache-read / output stat cards, a tokens-per-day bar chart (today hollow while
in progress), and a per-day breakdown table.

A failed Phoenix sync keeps the previously cached data and records the error
(`token_sync.last_error`) — the screen shows stale numbers plus the reason
instead of going blank. Machine endpoint: `GET /tokens/daily?days=7&now=...`
(also exposed to agents as the `token_usage` MCP tool).

## Installable web app icon

`scripts/make-icons.py` (standard library only) generates the app mark — a
balance gauge around a heartbeat pulse on the app's navy — and writes the
installable-web-app assets into `web/public/`:

| file | use |
| --- | --- |
| `apple-touch-icon.png` (180×180) | iOS "Add to Home Screen" / web-app icon |
| `icon-192.png`, `icon-512.png` | PWA / Android |
| `favicon.svg`, `favicon-32.png`, `favicon.ico` | browser tabs |
| `manifest.webmanifest` | standalone launch (`/history`, dark chrome) |

Vite copies them to the root of `web/dist`, and FastAPI serves the whitelisted
root files alongside the bundle (`_ROOT_STATIC_TYPES` in `app.py`). Re-run the
script after changing the design:
`python3 scripts/make-icons.py`.

## The frontend, and why FastAPI is still here

Both screens are a Svelte 5 app in `web/`, built by Vite into static files that
FastAPI serves from `src/deepseek_balance/web`. The blocks come from the `@nb`
registry (theme + `app-shell`, `stat-strip`, `bar-series`, `data-table`), so the
markup is the design system's, not this project's.

```bash
cd web
npm install
npm run build          # -> web/dist, which the image copies next to the module
npm run dev            # http://127.0.0.1:5173, proxying /ui and /balance to :3000
```

What did **not** move, and why:

| stays in FastAPI | why it cannot move |
| --- | --- |
| the SQLite store and the poller | it is the only writer, and the poll is wall-clock anchored |
| the analytics (`analytics.py`, `analysis.py`, `bursts.py`) | the day boundary, the slice grid and the spike rule are domain rules |
| `/balance/*`, `/spend/*`, `/analysis/*` | the MCP server and the agents already call them; a view-model must not become the API |
| the pacing verdict (`0.7`/`1.3` bands) | "is today normal" is a rule, not a colour |
| the diagnosis verdict (`investigate`/`actionable`/`fine`/`failed`) | and `failed` is not `pending`: a window Phoenix gave up on must not read as waiting |

What the browser now owns is presentation only: money and duration formatting,
the day labels, the projection bar, and the range picker.

The two view-models exist because both screens must agree about *today*, and a
second calculation would be a second answer:

| endpoint | what it is |
| --- | --- |
| `GET /ui/widget.json?now=` | the card: one pacing verdict, four numbers, today's interval summary |
| `GET /ui/history.json?days=&now=` | the drill-in: today's panel **and** the complete-day series in one fetch |
| `GET /ui/analysis.json?status=&before=&limit=` | the diagnosis table, each row with its verdict and its `explained_pct` |
| `GET /ui/tokens.json?days=7&now=` | token usage per local day, totals, and the Phoenix sync freshness/error |

`now` is the viewer's local time with an offset. The container runs in UTC; the
reader does not, and "today" is the reader's day.

### Tests, split on the data boundary

- **pytest** owns the contract: `tests/test_views.py` pins what `/ui/*` carries,
  that today is excluded from the series, and that `/` is the built bundle (503
  with the command if it is not built).
- **Playwright** owns the render: `web/e2e/` mocks `/ui/*.json` and asserts what
  a reader sees, including that the widget still posts
  `homepage-iframe-resize` — the one contract with Homepage that cannot break.

```bash
python -m pytest -q          # 145 tests, no browser needed
cd web && npm run e2e        # 15 tests against `vite preview`, no Python needed
```

### One contract worth naming

`/` is iframed by the Homepage dashboard, so the widget measures `<body>` and
posts `homepage-iframe-resize` when that height changes (polled every 1.5s, but
silent on an unchanged height). Measure `documentElement` instead and the card
grows a little on every tick: once the parent stretches the iframe,
`scrollHeight` starts reporting the iframe's own height rather than the
content's. Re-posting an unchanged height has the same effect on the parent --
it reassigns the frame height on a timer, which reads as a flicker.

The card also **polls `/ui/widget.json` every 60s** and re-renders in place. It
must not depend on the parent reloading the iframe to show new numbers:
Homepage's `iframe` widget re-mounts the frame on its `refreshInterval`, and
that component leaks a new interval on every tick, so a long-lived dashboard
tab accumulates re-mounts until the frame reloads in a storm -- always showing
the same snapshot. Leave `refreshInterval` off the DeepSeek widget; the card
refreshes itself.

## Deployment

See `deploy/README.md` for the deployment runbook (CircleCI -> GHCR ->
Watchtower -> Docker host). Deploy with:

```bash
docker compose up -d
```
