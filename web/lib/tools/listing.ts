/**
 * Deciding whether a stock listing is really the company being researched.
 *
 * "Notion" the software company is private, but Yahoo also lists "Notion Vtec Berhad", a Malaysian electronics
 * maker. Matching on "the listing's name contains every word of the query" attached that company's revenue and
 * market cap to the plan as verified data. Wrong figures labelled "verified" are worse than no figures, so:
 *
 *  1. among the listings that match, take the one with the fewest extra distinguishing words, and
 *  2. if it still has extras ("vtec", "berhad"), keep it only when the research itself backs it up: the extras
 *     appear in the pages the agent read, or the listing's website is one of the sites it found.
 *
 * Pure functions with no dependencies, so they can be tested without the Yahoo client.
 */
import type { FinancialData } from "@/lib/schemas";

/** Corporate-form words that carry no identity ("Apple Inc." and "Apple" are the same company). */
const STOP = new Set(["inc", "inc.", "corp", "corporation", "co", "co.", "ltd", "limited", "plc", "llc", "the", "company", "group", "holdings", "sa", "ag", "nv", "se", "limited."]);

export const nameTokens = (s: string): string[] =>
  s
    .toLowerCase()
    .replace(/[^a-z0-9 ]+/g, " ")
    .split(/\s+/)
    .filter((t) => t && !STOP.has(t));

/**
 * The distinguishing words a listing's name has that the query lacks, or null when the listing does not contain
 * every word of the query (so it cannot be the same company). Single letters, such as the S and A of "S.A.",
 * are not distinguishing.
 */
export function extraWords(query: string, listing: string): string[] | null {
  const q = nameTokens(query);
  const l = nameTokens(listing);
  const inListing = new Set(l);
  if (q.length === 0 || !q.every((t) => inListing.has(t))) return null;
  const inQuery = new Set(q);
  return [...new Set(l.filter((t) => !inQuery.has(t) && t.length > 1))];
}

export interface Listing {
  symbol: string;
  name: string;
}
export interface ListingMatch extends Listing {
  /** Distinguishing words in the listing's name that the company name did not have. Empty for a clean match. */
  extras: string[];
}

/**
 * The best listing for `query`: the one with the fewest extra words (ties keep the search engine's order).
 * `maxExtras` drops listings with more extras than that. Returns null when nothing fits.
 */
export function bestListing(query: string, candidates: Listing[], maxExtras = Infinity): ListingMatch | null {
  let best: ListingMatch | null = null;
  for (const c of candidates) {
    const extras = extraWords(query, c.name);
    if (extras === null || extras.length > maxExtras) continue;
    if (!best || extras.length < best.extras.length) best = { ...c, extras };
  }
  return best;
}

export interface Evidence {
  /** Text the agent read: titles, snippets and page text. */
  text: string;
  /** Addresses of the pages it found. */
  urls: string[];
}

export function evidenceFrom(parts: { title?: string; snippet?: string; text?: string; url?: string }[]): Evidence {
  return {
    text: parts.map((p) => [p.title, p.snippet, p.text].filter(Boolean).join(" ")).join("\n"),
    urls: parts.map((p) => p.url).filter((u): u is string => !!u),
  };
}

/** The main label of a site's host: "https://investor.atmeta.com/x" and "atmeta.com" both give "atmeta". */
function siteLabel(url: string): string | null {
  try {
    const labels = new URL(url.includes("://") ? url : `https://${url}`).hostname.toLowerCase().replace(/^www\./, "").split(".");
    return labels.length >= 2 ? labels[labels.length - 2] : (labels[0] ?? null);
  } catch {
    return null;
  }
}

export interface Rejection {
  ticker: string;
  name: string;
  /** Extra words in the listing's name that the research never mentions. */
  missing: string[];
}

/**
 * Keeps market data only when the research backs it up. A listing with no extra words is accepted as is. One with
 * extras is accepted when every extra word appears in the evidence, or when its website is one of the pages found.
 * Otherwise it is treated as a different company and the plan falls back to "not listed".
 */
export function corroborateFinancials(fin: FinancialData | null | undefined, evidence: Evidence): { fin: FinancialData | null; rejected?: Rejection } {
  if (!fin || !fin.isPublic || !fin.matchExtras?.length) return { fin: fin ?? null };

  const seen = new Set(nameTokens(evidence.text));
  const missing = fin.matchExtras.filter((w) => !seen.has(w));
  if (missing.length === 0) return { fin: { ...fin, matchExtras: [] } };

  const site = fin.website ? siteLabel(fin.website) : null;
  if (site && evidence.urls.some((u) => siteLabel(u) === site)) return { fin: { ...fin, matchExtras: [] } };

  return {
    fin: { isPublic: false, history: [], annual: [] },
    rejected: { ticker: fin.ticker ?? "", name: fin.name ?? "", missing },
  };
}
