/** Structured market data from Yahoo Finance (public companies only). */
import YahooFinance from "yahoo-finance2";
import { formatMoney } from "@/lib/format";
import type { FinancialData } from "@/lib/schemas";
import { bestListing, type ListingMatch } from "./listing";

const g = globalThis as unknown as { __yf?: InstanceType<typeof YahooFinance> };
const yf = (g.__yf ??= new YahooFinance({ suppressNotices: ["yahooSurvey"] }));

function withTimeout<T>(p: Promise<T>, ms: number): Promise<T> {
  return Promise.race([p, new Promise<T>((_, rej) => setTimeout(() => rej(new Error("timeout")), ms))]);
}

/**
 * The listing that best fits `company` (see lib/tools/listing.ts). `maxExtras` limits how many distinguishing words
 * the listing's name may have beyond the company's own name; callers that cannot check the listing against any
 * research pass a small number.
 */
export async function resolveTicker(company: string, maxExtras = Infinity): Promise<ListingMatch | null> {
  const res = await withTimeout(yf.search(company, { quotesCount: 6, newsCount: 0 }), 8000);
  const equities = (res.quotes as unknown as { symbol?: string; quoteType?: string; shortname?: string; longname?: string }[])
    .filter((q) => q.quoteType === "EQUITY" && q.symbol)
    .map((q) => ({ symbol: q.symbol as string, name: q.longname || q.shortname || "" }));
  return bestListing(company, equities, maxExtras);
}

const num = (v: unknown): number | undefined => (typeof v === "number" && Number.isFinite(v) ? v : undefined);

export async function getFinancials(company: string): Promise<FinancialData> {
  const empty: FinancialData = { isPublic: false, history: [], annual: [] };
  let match: ListingMatch | null;
  try {
    match = await resolveTicker(company);
  } catch {
    return empty;
  }
  if (!match) return empty;
  const { symbol, name, extras } = match;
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
    matchExtras: extras,
    website: sp?.website,
    description: sp?.longBusinessSummary ? sp.longBusinessSummary.slice(0, 700) : undefined,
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
    // No research text to check the listing against here, so only accept a name that is (almost) the same.
    const match = await resolveTicker(company, 1);
    if (!match) return null;
    const q = (await withTimeout(yf.quote(match.symbol), 8000)) as unknown as { marketCap?: number; currency?: string };
    if (!q.marketCap || (q.currency && q.currency !== "USD")) return null;
    return { name: match.name, ticker: match.symbol, marketCap: q.marketCap };
  } catch {
    return null;
  }
}

export { formatMoney };

/** Plain-text facts handed to the synthesis model, labelled as verified. */
export function financialFacts(f: FinancialData): string {
  if (!f.isPublic) return "No public market data found (likely a private company). Do not invent exact revenue or valuation figures; label any estimate as (estimated).";
  const lines = [
    `Ticker: ${f.ticker} (${f.name})`,
    f.matchExtras?.length &&
      `Caution: the listed name has words the company name does not (${f.matchExtras.join(", ")}). Confirm it is the same company before relying on these figures.`,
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
