/** Builds chart-ready data from the plan, the verified financials and competitor lookups. No LLM involved. */
import {
  SCORE_DIMENSIONS,
  SECTION_KEYS,
  SECTION_TITLES,
  type AccountPlan,
  type ChartBundle,
  type FinancialData,
  type Level,
  type SourceKind,
} from "@/lib/schemas";
import { getMarketCap } from "@/lib/tools/finance";

export async function buildCharts(plan: AccountPlan, fin: FinancialData | null): Promise<ChartBundle> {
  const notes: string[] = [];
  const charts: ChartBundle = {
    confidence: { counts: { HIGH: 0, MEDIUM: 0, LOW: 0 }, sections: [] },
    sourceMix: [],
    notes,
  };

  // ── Verified market data (public companies) ───────────────────────────────
  if (fin?.isPublic && fin.ticker) {
    const currency = fin.currency ?? "USD";
    if (fin.history.length > 2) {
      charts.priceHistory = { ticker: fin.ticker, currency, points: fin.history };
    }
    if (fin.annual.length > 0) {
      charts.annual = { currency, rows: fin.annual };
    }
  } else {
    notes.push(`${plan.company} has no public market data, so price and revenue charts are not shown.`);
  }

  // ── Competitor radar (LLM estimates, labelled as such in the UI) ──────────
  const competitors = (plan.competitors ?? []).filter((c) => c.scores).slice(0, 3);
  if (plan.company_scores && competitors.length) {
    const dims = SCORE_DIMENSIONS;
    charts.radar = {
      dimensions: dims.map((d) => d.label),
      series: [
        { name: plan.company, isTarget: true, values: dims.map((d) => plan.company_scores![d.key]) },
        ...competitors.map((c) => ({
          name: c.name,
          isTarget: false,
          values: dims.map((d) => c.scores![d.key]),
        })),
      ],
    };
  } else {
    notes.push("Competitor scores were not available, so the radar chart is not shown.");
  }

  // ── Real market caps for the target and any listed competitors ────────────
  const names = (plan.competitors ?? []).slice(0, 6).map((c) => c.name);
  const lookups = await Promise.all(names.map((n) => getMarketCap(n)));
  const rows: { name: string; ticker: string; marketCap: number; isTarget: boolean }[] = [];
  if (fin?.isPublic && fin.marketCap && fin.ticker && (fin.currency ?? "USD") === "USD") {
    rows.push({ name: plan.company, ticker: fin.ticker, marketCap: fin.marketCap, isTarget: true });
  }
  const seen = new Set(rows.map((r) => r.ticker));
  for (const l of lookups) {
    if (l && !seen.has(l.ticker)) {
      seen.add(l.ticker);
      rows.push({ name: l.name, ticker: l.ticker, marketCap: l.marketCap, isTarget: false });
    }
  }
  if (rows.length >= 2) {
    charts.marketCaps = { rows: rows.sort((a, b) => b.marketCap - a.marketCap) };
  } else if (names.length) {
    notes.push("Fewer than two USD-listed companies were found, so the market-cap comparison is not shown.");
  }

  // ── Confidence breakdown ──────────────────────────────────────────────────
  for (const key of SECTION_KEYS) {
    const value = plan[key];
    const has = Array.isArray(value) ? value.length > 0 : !!value;
    if (!has) continue;
    const level: Level = plan.confidence?.[key]?.level ?? "MEDIUM";
    charts.confidence.counts[level] += 1;
    charts.confidence.sections.push({ key, title: SECTION_TITLES[key], level });
  }

  // ── Source mix (only sources actually cited, else all) ────────────────────
  const cited = new Set<number>(Object.values(plan.citations ?? {}).flat());
  const used = plan.sources.filter((s) => cited.size === 0 || cited.has(s.id));
  const counts = new Map<SourceKind, number>();
  for (const s of used) counts.set(s.kind, (counts.get(s.kind) ?? 0) + 1);
  charts.sourceMix = [...counts.entries()].map(([kind, count]) => ({ kind, count }));

  return charts;
}
