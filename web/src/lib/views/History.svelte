<script>
  /**
   * The drill-in: today, then the three daily series, then why recent intervals
   * were high.
   *
   * The widget links here because a dashboard card cannot hold a chart. What
   * this page adds over the card is *comparison*: today against the typical day,
   * today against the last fortnight, and each unusually-high interval against
   * the diagnosis of what caused it.
   */
  import { onMount } from "svelte";
  import AppShell from "$lib/components/nb/AppShell.svelte";
  import StatStrip from "$lib/components/nb/StatStrip.svelte";
  import BarSeries from "$lib/components/nb/BarSeries.svelte";
  import DataTable from "$lib/components/nb/DataTable.svelte";
  import { getJson, historyPath, localIso, tokensPath } from "$lib/api.js";
  import {
    axisDuration,
    axisNumber,
    axisTokens,
    buildStamp,
    dayLabel,
    duration,
    integer,
    minorInt,
    minorUnit,
    money,
    moneyShort,
    percent,
    tokenCount,
    updatedLine,
    whenCell,
  } from "$lib/format.js";

  const RANGES = [
    { value: "14", label: "14 days" },
    { value: "30", label: "Last month" },
    { value: "0", label: "All time" },
  ];

  const STATUSES = [
    { value: "all", label: "All" },
    { value: "investigate", label: "Investigate" },
    { value: "actionable", label: "Actionable" },
    { value: "fine", label: "Fine" },
    { value: "pending", label: "Analysing" },
  ];

  let days = $state(14);
  let data = $state(null);
  let historyError = $state("");

  let status = $state("all");
  let analysis = $state(null);
  let analysisError = $state("");
  let before = $state(null);
  let loadingAnalysis = $state(false);

  const TOKEN_DAYS = 7;
  let tokenData = $state(null);
  let tokenError = $state("");

  async function loadHistory(controller) {
    try {
      data = await getJson(historyPath({ days, now: localIso() }), {
        signal: controller?.signal,
      });
      historyError = "";
    } catch (failure) {
      if (failure.name !== "AbortError") historyError = failure.message;
    }
  }

  async function loadTokens(controller) {
    try {
      tokenData = await getJson(
        tokensPath({ days: TOKEN_DAYS, now: localIso() }),
        { signal: controller?.signal },
      );
      tokenError = "";
    } catch (failure) {
      if (failure.name !== "AbortError") tokenError = failure.message;
    }
  }

  async function loadAnalysis() {
    loadingAnalysis = true;
    try {
      const query = new URLSearchParams({ limit: "15", status });
      if (before) query.set("before", before);
      analysis = await getJson(`/ui/analysis.json?${query}`);
      analysisError = "";
    } catch (failure) {
      analysisError = failure.message;
    } finally {
      loadingAnalysis = false;
    }
  }

  onMount(() => {
    const controller = new AbortController();
    loadHistory(controller);
    loadTokens(controller);
    loadAnalysis();
    return () => controller.abort();
  });

  function chooseRange(value) {
    if (value === String(days)) return;
    days = Number(value);
    loadHistory();
  }

  function chooseStatus(value) {
    if (value === status) return;
    status = value;
    before = null; // paging restarts for a new status
    loadAnalysis();
  }

  function older() {
    if (!analysis?.next_before) return;
    before = analysis.next_before;
    loadAnalysis();
  }

  const currency = $derived(data?.currency ?? "");
  const today = $derived(data?.today ?? {});
  const availableDays = $derived(data?.available_days ?? 0);

  /** The day's six numbers, as the stat strip's cards. */
  const stats = $derived.by(() => {
    if (!data) return [];
    return [
      {
        label: "Spent today",
        value: money(today.spent_today, currency),
        sub: data.pacing?.label ?? "",
        tone: data.pacing?.tone ?? "",
      },
      {
        label: "Spend yesterday",
        value: money(today.spent_yesterday, currency),
        sub: "last complete day",
      },
      {
        label: "Typical day",
        value: money(today.normal_spend, currency),
        sub: "median, last 14 days",
      },
      {
        label: "Projected today",
        value: money(today.projected_spend, currency),
        sub: "at the current rate",
      },
      {
        label: "Balance now",
        value: money(today.current_balance, currency),
        sub: updatedLine(today.current_ts),
      },
      {
        label: "Started the day at",
        value: money(today.prev_balance, currency),
        sub: "before any spend",
      },
    ];
  });

  /** Today's interval breakdown — the same rows the widget shows, plus the bands. */
  const summary = $derived(data?.summary ?? {});
  const summaryRows = $derived.by(() => {
    const s = summary;
    const total = s.intervals_with_spend || 0;
    const rows = [
      { id: "intervals", label: "Intervals with spend", value: integer(total) },
      { id: "usage", label: "Usage time", value: duration(s.usage_minutes) },
      {
        id: "median",
        label: "Median interval",
        value: money(s.median_interval_spend, currency),
      },
    ];
    if (total === 0 || !s.enough_data) return rows;
    return rows.concat([
      {
        id: "high",
        label: "Unusually high",
        value: integer(s.unusually_high_count || 0),
        note: `${percent(s.unusually_high_count, total)} · over ${money(s.spike_threshold, currency)}`,
        tone: "warn",
      },
      {
        id: "normal",
        label: "Around normal",
        value: integer(s.normal_count || 0),
        note: `${percent(s.normal_count, total)} · ${money(s.below_floor, currency)}–${money(s.spike_threshold, currency)}`,
        tone: "info",
      },
      {
        id: "below",
        label: "Below normal",
        value: integer(s.below_count || 0),
        note: `${percent(s.below_count, total)} · under ${money(s.below_floor, currency)}`,
        tone: "ok",
      },
    ]);
  });

  const summaryNote = $derived.by(() => {
    if (!data) return "";
    if ((summary.intervals_with_spend || 0) === 0) return "No spend today.";
    if (summary.enough_data) return "";
    const need = Math.max(
      0,
      (summary.min_intervals_for_baseline || 0) -
        (summary.intervals_with_spend || 0),
    );
    return (
      `Need ${summary.min_intervals_for_baseline} spent intervals to judge unusual spend — ` +
      `${summary.intervals_with_spend} so far${need ? ` (${need} more)` : ""}.`
    );
  });

  /**
   * The three daily series, each with today appended as a projection.
   *
   * A projection is drawn hollow by `bar-series`: today is only part-spent, so
   * its bar is an estimate and must not sit in the row of measurements as if it
   * were one. `null` values keep their slot — a day with no snapshots is a fact.
   */
  const charts = $derived.by(() => {
    if (!data) return [];
    const history = data.series ?? [];
    const todayBar = data.available
      ? {
          label: dayLabel(today.start_of_day),
          projected: true,
        }
      : null;

    const spend = history.map((day) => ({
      label: dayLabel(day.date),
      value: day.spend,
      display: moneyShort(day.spend, currency),
    }));
    if (todayBar) {
      const value = today.projected_spend ?? today.spent_today ?? 0;
      spend.push({ ...todayBar, value, display: moneyShort(value, currency) });
    }

    const usage = history.map((day) => ({
      label: dayLabel(day.date),
      value: day.usage_minutes,
      display: duration(day.usage_minutes),
    }));
    if (todayBar) {
      const value = summary.usage_minutes ?? 0;
      usage.push({ ...todayBar, value, display: duration(value) });
    }

    // Cost per active hour in minor units (fen / cents): "cheaper use" reads as
    // a smaller number, and the unit is the one the reader's currency uses.
    const scale = 100;
    const minor = minorUnit(currency);
    const cost = history.map((day) => {
      const value =
        day.usage_minutes > 0
          ? ((day.spend * 60) / day.usage_minutes) * scale
          : null;
      return {
        label: dayLabel(day.date),
        value,
        display: value == null ? "—" : `${minorInt(value)} ${minor}/h`,
      };
    });
    if (todayBar && (summary.usage_minutes ?? 0) > 0) {
      const value = ((today.spent_today * 60) / summary.usage_minutes) * scale;
      cost.push({
        ...todayBar,
        value,
        display: `${minorInt(value)} ${minor}/h`,
      });
    }

    return [
      {
        key: "spend",
        title: "Spend per day",
        unit: currency || "currency",
        note: "Today's bar is dashed = projected full-day spend. Hover for detail.",
        bars: spend,
        axisFormat: axisNumber,
      },
      {
        key: "usage",
        title: "Usage time per day",
        unit: "minutes with spend × slices",
        note: "A rough proxy for active time, not wall-clock open.",
        bars: usage,
        axisFormat: axisDuration,
      },
      {
        key: "cost",
        title: "Cost per hour",
        unit: `${minor}/hour`,
        note: "Spend ÷ active hours. Lower = cheaper use; blank days had no usage.",
        bars: cost,
        axisFormat: minorInt,
      },
    ];
  });

  /** Averages over *complete* days only: today's projection must not move them. */
  const averages = $derived.by(() => {
    const history = (data?.series ?? []).filter(
      (day) => day.spend > 0 || day.usage_minutes > 0,
    );
    if (!history.length) return null;
    const count = history.length;
    const spend = history.reduce((sum, day) => sum + day.spend, 0);
    const usage = history.reduce((sum, day) => sum + day.usage_minutes, 0);
    return {
      label:
        days === 0
          ? `all time since ${history[0].date}`
          : `last ${count} complete day${count === 1 ? "" : "s"}`,
      spend: spend / count,
      usage: usage / count,
      cost: usage > 0 ? ((spend * 60) / usage) * 100 : null,
    };
  });

  /** The range picker's counts: how many complete days each range actually holds. */
  function rangeCount(value) {
    const wanted = Number(value);
    if (!wanted) return availableDays;
    return Math.min(wanted, availableDays);
  }

  /** Token usage totals for the last 7 days, as the section's stat cards. */
  const tokenTotals = $derived(tokenData?.totals ?? null);
  const tokenStats = $derived.by(() => {
    const totals = tokenTotals;
    if (!totals) return [];
    const share = (part) =>
      totals.total_tokens > 0 ? percent(part, totals.total_tokens) : "—";
    return [
      {
        label: `Tokens · last ${TOKEN_DAYS} days`,
        value: tokenCount(totals.total_tokens),
        sub: `${integer(totals.requests)} requests`,
      },
      {
        label: "Input (uncached)",
        value: tokenCount(totals.uncached_input_tokens),
        sub: `${share(totals.uncached_input_tokens)} of total`,
      },
      {
        label: "Cache read",
        value: tokenCount(totals.cache_read_tokens),
        sub:
          totals.cache_hit_ratio == null
            ? "no input tokens"
            : `${percent(totals.cache_hit_ratio, 1)} hit rate`,
      },
      {
        label: "Output",
        value: tokenCount(totals.output_tokens),
        sub: `${share(totals.output_tokens)} of total`,
      },
    ];
  });

  /** Tokens per local day; today so far is hollow like the other partial bars. */
  const tokenChart = $derived.by(() => {
    const series = tokenData?.series ?? [];
    return series.map((day) => ({
      label: dayLabel(day.date),
      value: day.total_tokens,
      display: tokenCount(day.total_tokens),
      projected: !day.complete,
    }));
  });

  const tokenRows = $derived.by(() => {
    const series = [...(tokenData?.series ?? [])].reverse();
    return series.map((day) => ({
      id: day.date,
      date: day.date,
      partial: !day.complete,
      requests: day.requests,
      uncached: day.uncached_input_tokens,
      cache: day.cache_read_tokens,
      output: day.output_tokens,
      total: day.total_tokens,
    }));
  });

  const tokenColumns = [
    { label: "day", width: "minmax(5rem, 1fr)" },
    { label: "requests", align: "end", width: "5rem" },
    { label: "uncached in", align: "end", width: "6.5rem" },
    { label: "cache read", align: "end", width: "6.5rem" },
    { label: "output", align: "end", width: "5.5rem" },
    { label: "total", align: "end", width: "6rem" },
  ];

  const tokenNote = $derived.by(() => {
    if (!tokenData) return "";
    const bits = [];
    if (tokenData.synced_at)
      bits.push(`synced ${updatedLine(tokenData.synced_at)}`);
    if (tokenData.error) bits.push(`last sync failed: ${tokenData.error}`);
    return bits.join(" · ");
  });

  const analysisRows = $derived(analysis?.rows ?? []);
  const analysisEmpty = $derived.by(() => {
    if (!analysis) return "Loading…";
    if (!analysis.configured)
      return "Analysis is disabled (no PHOENIX_BASE_URL).";
    if (status !== "all") {
      const label =
        STATUSES.find((entry) => entry.value === status)?.label ?? status;
      return `No unusually-high intervals with status “${label}” yet.`;
    }
    return "No unusually-high intervals analysed yet.";
  });

  const analysisColumns = [
    { label: "interval", width: "minmax(7rem, 1fr)" },
    { label: "spend", align: "end" },
    { label: "req", align: "end", width: "4.5rem" },
    { label: "cache", align: "end", width: "4.5rem" },
    { label: "explains", align: "end", width: "5rem" },
    { label: "diagnosis", width: "minmax(11rem, 2fr)" },
    { label: "status", width: "7rem" },
  ];
</script>

<!--
  No `nav`: this page has no sibling. `/` is not a second view of the same
  data, it is the dashboard card — an iframe Homepage sizes, whose content is
  the top of this page (today's heartbeat, then the interval bands). A tab row
  between them offered a destination that showed strictly less, so "Today"
  read as a view you could not get back from and "History" as a section of it.
  The app is one page; the card is a summary delivered somewhere else.
-->
<AppShell title="DeepSeek Balance" subtitle="spend, usage and why">
  {#if historyError}
    <p class="error">{historyError}</p>
  {:else if !data}
    <p class="hint">Loading…</p>
  {:else}
    <h2 class="section-title">Today’s heartbeat</h2>
    <StatStrip {stats} />

    <h2 class="section-title">
      Spend — today <span class="hint slice"
        >({summary.slice_minutes} min intervals)</span
      >
    </h2>
    <DataTable
      columns={[
        { label: "band" },
        { label: "", align: "end", width: "minmax(9rem, auto)" },
      ]}
      items={summaryRows}
      emptyMessage="No spend today."
    >
      {#snippet row(item)}
        <span>{item.label}</span>
        <span class="num {item.tone ? `tone-${item.tone}` : ''}">
          {item.value}{#if item.note}<span class="hint">
              · {item.note}</span
            >{/if}
        </span>
      {/snippet}
    </DataTable>
    {#if summaryNote}
      <p class="hint note">{summaryNote}</p>
    {/if}

    <div class="section-head">
      <h2 class="section-title">History by day</h2>
      <div class="seg" role="group" aria-label="History range">
        {#each RANGES as range (range.value)}
          <button
            type="button"
            class:on={String(days) === range.value}
            aria-pressed={String(days) === range.value}
            onclick={() => chooseRange(range.value)}
          >
            {range.label}
            <span class="hint count">{rangeCount(range.value)}</span>
          </button>
        {/each}
      </div>
    </div>

    {#if averages}
      <p class="avgline hint">
        <b>{averages.label}</b> · avg spend/day
        <b>{moneyShort(averages.spend, currency)}</b>
        · avg usage/day <b>{duration(averages.usage)}</b>
        · avg cost {averages.cost == null
          ? "—"
          : `${minorInt(averages.cost)} ${minorUnit(currency)}/h`}
      </p>
    {:else}
      <p class="avgline hint">
        No complete days of history yet — the bar is today’s projection.
      </p>
    {/if}

    {#each charts as chart (chart.key)}
      <div class="card chart-card">
        <BarSeries
          title={chart.title}
          unit={chart.unit}
          note={chart.note}
          bars={chart.bars}
          axisFormat={chart.axisFormat}
        />
      </div>
    {/each}

    <div class="section-head">
      <h2 class="section-title">Token usage — last {TOKEN_DAYS} days</h2>
      {#if tokenNote}<span class="hint">{tokenNote}</span>{/if}
    </div>

    {#if tokenError}
      <p class="error">Token usage failed to load: {tokenError}</p>
    {:else if !tokenData}
      <p class="hint">Loading…</p>
    {:else if !tokenData.available}
      <p class="hint">
        {tokenData.configured
          ? "No token usage synced from Phoenix yet."
          : "Token usage needs Phoenix (set PHOENIX_BASE_URL)."}
      </p>
    {:else}
      <StatStrip stats={tokenStats} />
      <div class="card chart-card">
        <BarSeries
          title="Tokens per day"
          unit="tokens"
          note="From Phoenix LLM spans, in your local days. Today is hollow while still in progress."
          bars={tokenChart}
          axisFormat={axisTokens}
        />
      </div>
      <DataTable
        columns={tokenColumns}
        items={tokenRows}
        emptyMessage="No token usage in the last week."
      >
        {#snippet row(item)}
          <span class="when tokday"
            >{item.date}{#if item.partial}<span class="hint">
                · so far</span
              >{/if}</span
          >
          <span class="num"
            ><span class="cell-label">requests</span>{integer(
              item.requests,
            )}</span
          >
          <span class="num" title={integer(item.uncached)}
            ><span class="cell-label">uncached in</span>{tokenCount(
              item.uncached,
            )}</span
          >
          <span class="num" title={integer(item.cache)}
            ><span class="cell-label">cache read</span>{tokenCount(
              item.cache,
            )}</span
          >
          <span class="num" title={integer(item.output)}
            ><span class="cell-label">output</span>{tokenCount(
              item.output,
            )}</span
          >
          <span class="num" title={integer(item.total)}
            ><span class="cell-label">total</span>{tokenCount(item.total)}</span
          >
        {/snippet}
      </DataTable>
      <p class="hint note">
        Total = uncached input + cache read + output. Prompt tokens served from
        the prompt cache are counted under cache read, not input.
      </p>
    {/if}

    <div class="section-head">
      <h2 class="section-title">Why were recent intervals unusually high?</h2>
      <div class="seg" role="group" aria-label="Diagnosis status">
        {#each STATUSES as entry (entry.value)}
          <button
            type="button"
            class:on={status === entry.value}
            aria-pressed={status === entry.value}
            onclick={() => chooseStatus(entry.value)}
          >
            {entry.label}
          </button>
        {/each}
      </div>
    </div>

    {#if analysisError}
      <p class="error">Analysis failed to load: {analysisError}</p>
    {:else}
      <DataTable
        columns={analysisColumns}
        items={analysisRows}
        emptyMessage={analysisEmpty}
      >
        {#snippet row(item)}
          <span class="when">{whenCell(item.start_local)}</span>
          <span class="num">{money(item.spend, currency)}</span>
          <span class="num">{integer(item.requests)}</span>
          <span class="num"
            >{item.cache_pct == null ? "—" : `${item.cache_pct}%`}</span
          >
          <span class="num" title="traced cost ÷ balance drop">
            {item.explained_pct == null ? "—" : `${item.explained_pct}%`}
          </span>
          <span class="wrap diag">
            <b>{item.label}</b>
            <div class="hint">{item.summary}</div>
          </span>
          <span
            ><span class="pill {item.status.tone}">{item.status.label}</span
            ></span
          >
        {/snippet}
      </DataTable>

      <div class="pager">
        <button
          type="button"
          class="btn"
          disabled={!analysis?.has_more || loadingAnalysis}
          onclick={older}
        >
          ← Older
        </button>
        <span class="hint">
          {#if analysis?.has_more}
            Showing the most recent intervals. Newest first.
          {:else if analysisRows.length}
            That is every recorded interval.
          {/if}
        </span>
      </div>
    {/if}
  {/if}
  <p class="hint buildline">Built {buildStamp(__BUILD_TIME__)}</p>
</AppShell>

<style>
  .slice {
    font-size: 11px;
    text-transform: none;
    letter-spacing: 0;
  }

  .section-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    margin-top: 8px;
  }

  .section-head .section-title {
    margin-bottom: 0;
  }

  .seg button .count {
    margin-left: 4px;
    font-variant-numeric: tabular-nums;
  }

  .avgline {
    margin: 10px 0 12px;
  }

  .avgline b {
    color: var(--ink-dim);
    font-variant-numeric: tabular-nums;
  }

  .chart-card {
    padding: 12px 14px 4px;
    margin-bottom: 12px;
  }

  .note {
    margin: -6px 0 12px;
    font-size: 11px;
  }

  .error {
    color: var(--bad);
  }

  .pager {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 10px 0 24px;
  }

  /* The diagnosis cell is the one cell in the table that is prose, so it opts
     out of the block's one-line truncation — including its inner <div>, which
     the block's global rule would otherwise clamp. */
  /* DataTable drops its header row under 600px; the per-cell label replaces it
     so a wrapped phone row still says which number is which. */
  .cell-label {
    display: none;
  }

  @media (max-width: 600px) {
    .cell-label {
      display: inline;
      margin-right: 4px;
      color: var(--ink-muted);
    }

    .tokday {
      flex-basis: 100%;
    }
  }

  .buildline {
    text-align: center;
    margin: 20px 0 8px;
    font-size: 11px;
  }

  .diag :global(div) {
    white-space: normal;
    overflow: visible;
  }
</style>
