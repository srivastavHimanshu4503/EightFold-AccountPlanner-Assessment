/**
 * Web search with provider fallback.
 *
 *   exa  ->  brave  ->  serpapi (legacy, only if its key is set)  ->  duckduckgo (no key)
 *
 * Exa is first because an independent 2026 benchmark (AIMultiple, 10 Nov 2026) found it near the top on answer
 * accuracy with sub-second latency, and because it returns extracted page text in the same call, which lets the
 * agent skip re-fetching pages. Brave has its own index and the highest excerpt fidelity in that test, so it is
 * the natural second source. Order is configurable with SEARCH_PROVIDERS.
 *
 * A provider that errors is skipped for a while instead of being retried on every query.
 */
import { parseHTML } from "linkedom";
import { env, type SearchProviderId } from "@/lib/env";
import type { Source, SourceKind } from "@/lib/schemas";

export interface SearchHit {
  title: string;
  url: string;
  snippet: string;
  date?: string;
  /** Page text the search provider already extracted. When long enough, the page reader does not fetch the page again. */
  text?: string;
}

export interface SearchResult {
  hits: SearchHit[];
  provider: string;
  error?: string;
}

const UA = "Mozilla/5.0 (compatible; AccountPlanner/1.0; +research-agent)";
const MAX_TEXT = 6_000; // per page; keeps prompts and memory bounded whatever a provider returns

async function request(url: string, init: RequestInit = {}, timeoutMs = 12_000): Promise<unknown> {
  const res = await fetch(url, { ...init, signal: AbortSignal.timeout(timeoutMs), cache: "no-store" });
  if (!res.ok) {
    let detail = "";
    try {
      const body = (await res.text()).replace(/\s+/g, " ").slice(0, 160);
      detail = body ? `: ${body}` : "";
    } catch {
      /* body unreadable */
    }
    throw new Error(`HTTP ${res.status} from ${new URL(url).hostname}${detail}`);
  }
  return res.json();
}

const clip = (s: unknown, n: number) => (typeof s === "string" ? s.replace(/\s+/g, " ").trim().slice(0, n) : "");
const isHttp = (u: unknown): u is string => typeof u === "string" && /^https?:\/\//i.test(u);

// ── Exa ─────────────────────────────────────────────────────────────────────

interface ExaResult {
  title?: string;
  url?: string;
  publishedDate?: string;
  text?: string;
  highlights?: string[];
}

async function exaSearch(query: string, news: boolean): Promise<SearchHit[]> {
  const json = (await request(
    "https://api.exa.ai/search",
    {
      method: "POST",
      headers: { "Content-Type": "application/json", "x-api-key": env.exaKey },
      body: JSON.stringify({
        query,
        numResults: 8,
        // "lite" is the low-latency mode. The older "fast" and "instant" values are deprecated aliases for it.
        type: "lite",
        ...(news ? { category: "news" } : {}),
        contents: { text: { maxCharacters: 4000 }, highlights: true },
      }),
    },
    15_000,
  )) as { results?: ExaResult[] };

  return (json.results ?? [])
    .filter((r) => isHttp(r.url) && r.title)
    .map((r) => ({
      title: clip(r.title, 200),
      url: r.url!,
      // Highlights are the passages most relevant to the query, so they make the best snippet.
      snippet: clip(r.highlights?.join(" … ") || r.text, 400),
      date: r.publishedDate?.slice(0, 10),
      text: r.text ? r.text.replace(/\s+/g, " ").trim().slice(0, MAX_TEXT) : undefined,
    }));
}

// ── Brave ───────────────────────────────────────────────────────────────────

interface BraveResult {
  title?: string;
  url?: string;
  description?: string;
  extra_snippets?: string[];
  age?: string;
  page_age?: string;
}

async function braveSearch(query: string, news: boolean): Promise<SearchHit[]> {
  const params = new URLSearchParams({ q: query, count: "8", extra_snippets: "true", safesearch: "moderate" });
  const json = (await request(
    `https://api.search.brave.com/res/v1/${news ? "news" : "web"}/search?${params}`,
    { headers: { Accept: "application/json", "X-Subscription-Token": env.braveKey } },
    10_000,
  )) as { web?: { results?: BraveResult[] }; results?: BraveResult[] };

  // The news endpoint puts results at the top level; the web endpoint nests them under web.
  const rows = json.web?.results ?? json.results ?? [];
  return rows
    .filter((r) => isHttp(r.url) && r.title)
    .map((r) => ({
      title: clip(r.title?.replace(/<[^>]+>/g, ""), 200), // Brave marks matches with <strong> tags
      url: r.url!,
      snippet: clip([r.description, ...(r.extra_snippets ?? [])].filter(Boolean).join(" … ").replace(/<[^>]+>/g, ""), 400),
      date: r.page_age?.slice(0, 10) ?? r.age,
    }));
}

// ── SerpAPI (legacy) ────────────────────────────────────────────────────────

async function serpSearch(query: string, news: boolean): Promise<SearchHit[]> {
  const params = new URLSearchParams({ engine: "google", q: query, num: "8", hl: "en", api_key: env.serpKey });
  if (news) params.set("tbm", "nws");
  const json = (await request(`https://serpapi.com/search.json?${params}`)) as {
    organic_results?: { title?: string; link?: string; snippet?: string; date?: string }[];
    news_results?: { title?: string; link?: string; snippet?: string; date?: string }[];
    error?: string;
  };
  if (json.error) throw new Error(`SerpAPI: ${json.error}`);
  const rows = (news ? json.news_results : json.organic_results) ?? json.organic_results ?? [];
  return rows.filter((r) => isHttp(r.link) && r.title).map((r) => ({ title: r.title!, url: r.link!, snippet: r.snippet ?? "", date: r.date }));
}

// ── DuckDuckGo (no key) ─────────────────────────────────────────────────────

async function ddgSearch(query: string): Promise<SearchHit[]> {
  const res = await fetch("https://html.duckduckgo.com/html/", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded", "User-Agent": UA },
    body: new URLSearchParams({ q: query }),
    signal: AbortSignal.timeout(6_000),
    cache: "no-store",
  });
  if (!res.ok) throw new Error(`DuckDuckGo HTTP ${res.status}`);
  const { document } = parseHTML(await res.text());
  const hits: SearchHit[] = [];
  document.querySelectorAll(".result").forEach((el: Element) => {
    const a = el.querySelector("a.result__a");
    const snippet = el.querySelector(".result__snippet")?.textContent?.trim() ?? "";
    let href = a?.getAttribute("href") ?? "";
    // DuckDuckGo wraps targets as //duckduckgo.com/l/?uddg=<encoded>
    const m = href.match(/uddg=([^&]+)/);
    if (m) href = decodeURIComponent(m[1]);
    if (a && /^https?:\/\//.test(href)) hits.push({ title: a.textContent?.trim() ?? href, url: href, snippet });
  });
  return hits.slice(0, 8);
}

// ── Provider table and circuit breaker ──────────────────────────────────────

const PROVIDERS: Record<SearchProviderId, { configured: () => boolean; run: (q: string, news: boolean) => Promise<SearchHit[]> }> = {
  exa: { configured: () => !!env.exaKey, run: exaSearch },
  brave: { configured: () => !!env.braveKey, run: braveSearch },
  serpapi: { configured: () => !!env.serpKey, run: serpSearch },
  duckduckgo: { configured: () => true, run: (q) => ddgSearch(q) },
};

type Breaker = Map<SearchProviderId, { until: number; reason: string }>;
const g = globalThis as unknown as { __searchBreaker?: Breaker };
const breaker: Breaker = (g.__searchBreaker ??= new Map());

/** Bad key, no credits or rate limit: skip the provider for a while instead of paying the round trip on every query. */
export function tripSearchProvider(id: SearchProviderId, err: unknown) {
  const msg = err instanceof Error ? err.message : String(err);
  const permanent = /\b(401|402|403)\b|api key|unauthor|forbidden|payment|credit|quota|subscription/i.test(msg);
  const rateLimited = /\b429\b|rate.?limit|too many/i.test(msg);
  breaker.set(id, { until: Date.now() + (permanent ? 10 * 60_000 : rateLimited ? 30_000 : 15_000), reason: msg.slice(0, 200) });
}

export function searchProviderState(id: SearchProviderId) {
  const entry = breaker.get(id);
  const tripped = !!entry && entry.until > Date.now();
  return { configured: PROVIDERS[id].configured(), tripped, reason: tripped ? entry!.reason : undefined };
}

export function resetSearchBreaker() {
  breaker.clear();
}

/** Providers to try for a query, in order: configured and not tripped. DuckDuckGo needs no key, so it is always the last resort. */
function chain(): SearchProviderId[] {
  const order = env.searchOrder();
  const usable = order.filter((id) => PROVIDERS[id].configured() && !searchProviderState(id).tripped);
  return usable.length ? usable : order.filter((id) => PROVIDERS[id].configured());
}

/**
 * Runs one query through the first provider that returns results. Never throws; returns no hits on total failure.
 * A provider that answers with zero results is treated as a genuine "nothing found" only when no other provider
 * could be asked, because search APIs occasionally return nothing for a long natural-language query.
 */
export async function webSearch(query: string, opts: { news?: boolean } = {}): Promise<SearchResult> {
  const first = await searchOnce(query, !!opts.news);
  if (first.hits.length) return first;
  const short = query.split(/\s+/).slice(0, 6).join(" ");
  if (short !== query) {
    const retry = await searchOnce(short, !!opts.news);
    if (retry.hits.length) return retry;
  }
  return first;
}

async function searchOnce(query: string, news: boolean): Promise<SearchResult> {
  let lastError = "";
  for (const id of chain()) {
    try {
      const hits = await PROVIDERS[id].run(query, news);
      if (hits.length) return { hits, provider: id };
      lastError = `${id}: no results`;
    } catch (err) {
      lastError = `${id}: ${err instanceof Error ? err.message : String(err)}`;
      tripSearchProvider(id, err);
    }
  }
  return { hits: [], provider: "none", error: lastError || "no search provider is available" };
}

// ── Source classification ───────────────────────────────────────────────────

const NEWS = /(reuters|bloomberg|ft\.com|wsj|cnbc|forbes|techcrunch|businessinsider|fortune|economist|theinformation|axios|venturebeat|zdnet|theverge|wired|barrons|marketwatch|cnn|bbc|nytimes|washingtonpost|yahoo\.com\/news|finance\.yahoo)/i;
const FILING = /(sec\.gov|investor\.|ir\.|annualreport|10-k|edgar)/i;
const REFERENCE = /(wikipedia|crunchbase|linkedin|glassdoor|pitchbook|statista|g2\.com|owler|zoominfo|dnb\.com)/i;

export function classifySource(url: string, companyHint = ""): SourceKind {
  let host = "";
  try {
    host = new URL(url).hostname.toLowerCase().replace(/^www\./, "");
  } catch {
    return "other";
  }
  const full = host + new URL(url).pathname.toLowerCase();
  if (FILING.test(full)) return "filing";
  if (NEWS.test(full)) return "news";
  if (REFERENCE.test(host)) return "reference";
  const token = companyHint.toLowerCase().replace(/[^a-z0-9]/g, "");
  if (token.length > 2 && host.replace(/[^a-z0-9]/g, "").includes(token)) return "official";
  return "other";
}

export function toSource(hit: SearchHit, id: number, companyHint: string): Source {
  let domain = hit.url;
  try {
    domain = new URL(hit.url).hostname.replace(/^www\./, "");
  } catch {
    /* keep raw */
  }
  return { id, title: hit.title.slice(0, 140), url: hit.url, domain, kind: classifySource(hit.url, companyHint) };
}
