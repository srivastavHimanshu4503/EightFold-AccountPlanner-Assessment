/** Structured market data from Yahoo Finance (public companies only). */
import YahooFinance from "yahoo-finance2";
import type { FinancialData } from "@/lib/schemas";

const g = globalThis as unknown as { __yf?: InstanceType<typeof YahooFinance> };
const yf = (g.__yf ??= new YahooFinance({ suppressNotices: ["yahooSurvey"] }));

const STOP = new Set(["inc", "inc.", "corp", "corporation", "co", "co.", "ltd", "limited", "plc", "llc", "the", "company", "group", "holdings", "sa", "ag", "nv", "se", "limited."]);
const tokens = (s: string) =>
  s
    .toLowerCase()
    .replace(/[^a-z0-9 ]+/g, " ")
    .split(/\s+/)
    .filter((t) => t && !STOP.has(t));

/** Every meaningful word of the query must appear in the listed name; avoids "Stripe" -> some unrelated ticker. */
function nameMatches(query: string, candidate: string): boolean {
  const q = tokens(query);
  const c = new Set(tokens(candidate));
  return q.length > 0 && q.every((t) => c.has(t));
}

function withTimeout<T>(p: Promise<T>, ms: number): Promise<T> {
  return Promise.race([p, new Promise<T>((_, rej) => setTimeout(() => rej(new Error("timeout")), ms))]);
}

export async function resolveTicker(company: string): Promise<{ symbol: string; name: string } | null> {
  const res = await withTimeout(yf.search(company, { quotesCount: 6, newsCount: 0 }), 8000);
  for (const q of res.quotes as unknown as { symbol?: string; quoteType?: string; shortname?: string; longname?: string }[]) {
    if (q.quoteType !== "EQUITY" || !q.symbol) continue;
    const name = q.longname || q.shortname || "";
    if (nameMatches(company, name)) return { symbol: q.symbol, name };
  }
  return null;
}

const num = (v: unknown): number | undefined => (typeof v === "number" && Number.isFinite(v) ? v : undefined);

export async function getFinancials(company: string): Promise<FinancialData> {
  const empty: FinancialData = { isPublic: false, history: [], annual: [] };
  let match: { symbol: string; name: string } | null;
  try {
    match = await resolveTicker(company);
  } catch {
    return empty;
  }
  if (!match) return empty;
  const { symbol, name } = match;
  const fiveYears = new Date(Date.now() - 5 * 365 * 864e5);

  const [quote, summary, chart, series] = await Promise.allSettled([
    withTimeout(yf.quote(symbol), 10_000),
    withTimeout(yf.quoteSummary(symbol, { modules: ["financialData", "summaryProfile"] }), 10_000),
    withTimeout(yf.chart(symbol, { period1: fiveYears, interval: "1mo" }), 12_000),
    withTimeout(yf.fundamentalsTimeSeries(symbol, { period1: fiveYears, type: "annual", module: "financials" }), 12_000),
  ]);

  const q = quote.status === "fulfilled" ? (quote.value as unknown as Record<string, unknown>) : {};
  const fd = summary.status === "fulfilled" ? summary.value.financialData : undefined;
  const sp = summary.status === "fulfilled" ? summary.value.summaryProfile : undefined;

  const history =
    chart.status === "fulfilled"
      ? chart.value.quotes
          .filter((p) => typeof p.close === "number")
          .map((p) => ({ date: new Date(p.date).toISOString().slice(0, 7), close: Math.round((p.close as number) * 100) / 100 }))
      : [];

  const annual =
    series.status === "fulfilled"
      ? (series.value as unknown as Record<string, unknown>[])
          .map((r) => ({
            year: new Date(r.date as string | Date).getFullYear().toString(),
            revenue: num(r.totalRevenue) ?? num(r.operatingRevenue),
            netIncome: num(r.netIncome),
          }))
          .filter((r) => r.revenue !== undefined || r.netIncome !== undefined)
          .sort((a, b) => a.year.localeCompare(b.year))
      : [];

  return {
    isPublic: true,
    ticker: symbol,
    name,
    currency: (q.currency as string) ?? (q.financialCurrency as string) ?? "USD",
    price: num(q.regularMarketPrice),
    marketCap: num(q.marketCap),
    revenueTTM: num(fd?.totalRevenue),
    revenueGrowth: num(fd?.revenueGrowth),
    grossMargins: num(fd?.grossMargins),
    employees: num(sp?.fullTimeEmployees),
    sector: sp?.sector,
    industry: sp?.industry,
    location: [sp?.city, sp?.country].filter(Boolean).join(", ") || undefined,
    history,
    annual,
  };
}

/** Lightweight market cap lookup for competitor charts. Returns null for private companies. */
export async function getMarketCap(company: string): Promise<{ name: string; ticker: string; marketCap: number } | null> {
  try {
    const match = await resolveTicker(company);
    if (!match) return null;
    const q = (await withTimeout(yf.quote(match.symbol), 8000)) as unknown as { marketCap?: number; currency?: string };
    if (!q.marketCap || (q.currency && q.currency !== "USD")) return null;
    return { name: match.name, ticker: match.symbol, marketCap: q.marketCap };
  } catch {
    return null;
  }
}

export function formatMoney(n: number | undefined, currency = "USD"): string {
  if (n === undefined) return "n/a";
  const abs = Math.abs(n);
  const unit = abs >= 1e12 ? [1e12, "T"] : abs >= 1e9 ? [1e9, "B"] : abs >= 1e6 ? [1e6, "M"] : [1, ""];
  const sym = currency === "USD" ? "$" : `${currency} `;
  return `${n < 0 ? "-" : ""}${sym}${(abs / (unit[0] as number)).toFixed(unit[1] ? 2 : 0)}${unit[1]}`;
}

/** Plain-text facts handed to the synthesis model, labelled as verified. */
export function financialFacts(f: FinancialData): string {
  if (!f.isPublic) return "No public market data found (likely a private company). Do not invent exact revenue or valuation figures; label any estimate as (estimated).";
  const lines = [
    `Ticker: ${f.ticker} (${f.name})`,
    f.price !== undefined && `Share price: ${f.price} ${f.currency}`,
    f.marketCap !== undefined && `Market cap: ${formatMoney(f.marketCap, f.currency)}`,
    f.revenueTTM !== undefined && `Revenue (TTM): ${formatMoney(f.revenueTTM, f.currency)}`,
    f.revenueGrowth !== undefined && `YoY revenue growth: ${(f.revenueGrowth * 100).toFixed(1)}%`,
    f.grossMargins !== undefined && `Gross margin: ${(f.grossMargins * 100).toFixed(1)}%`,
    f.employees !== undefined && `Employees: ${f.employees.toLocaleString("en-US")}`,
    f.sector && `Sector: ${f.sector}${f.industry ? ` / ${f.industry}` : ""}`,
    f.location && `Headquarters: ${f.location}`,
    f.annual.length &&
      `Annual revenue: ${f.annual.map((a) => `${a.year}: ${formatMoney(a.revenue, f.currency)}`).join(", ")}`,
  ].filter(Boolean);
  return lines.join("\n");
}
