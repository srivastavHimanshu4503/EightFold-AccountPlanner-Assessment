/** Web search with provider fallback: SerpAPI -> Tavily -> DuckDuckGo (no key). */
import { parseHTML } from "linkedom";
import { env } from "@/lib/env";
import type { Source, SourceKind } from "@/lib/schemas";

export interface SearchHit {
  title: string;
  url: string;
  snippet: string;
  date?: string;
}

const UA = "Mozilla/5.0 (compatible; AccountPlanner/1.0; +research-agent)";

async function fetchJson(url: string, init: RequestInit = {}, timeoutMs = 12_000): Promise<unknown> {
  const res = await fetch(url, { ...init, signal: AbortSignal.timeout(timeoutMs), cache: "no-store" });
  if (!res.ok) throw new Error(`HTTP ${res.status} from ${new URL(url).hostname}`);
  return res.json();
}

async function serpSearch(query: string, news: boolean): Promise<SearchHit[]> {
  const params = new URLSearchParams({
    engine: "google",
    q: query,
    num: "8",
    hl: "en",
    api_key: env.serpKey,
  });
  if (news) params.set("tbm", "nws");
  const json = (await fetchJson(`https://serpapi.com/search.json?${params}`)) as {
    organic_results?: { title?: string; link?: string; snippet?: string; date?: string }[];
    news_results?: { title?: string; link?: string; snippet?: string; date?: string }[];
    error?: string;
  };
  if (json.error) throw new Error(`SerpAPI: ${json.error}`);
  const rows = (news ? json.news_results : json.organic_results) ?? json.organic_results ?? [];
  return rows
    .filter((r) => r.link && r.title)
    .map((r) => ({ title: r.title!, url: r.link!, snippet: r.snippet ?? "", date: r.date }));
}

async function tavilySearch(query: string, news: boolean): Promise<SearchHit[]> {
  const json = (await fetchJson("https://api.tavily.com/search", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${env.tavilyKey}` },
    body: JSON.stringify({ query, max_results: 8, topic: news ? "news" : "general" }),
  })) as { results?: { title: string; url: string; content: string; published_date?: string }[] };
  return (json.results ?? []).map((r) => ({
    title: r.title,
    url: r.url,
    snippet: r.content?.slice(0, 300) ?? "",
    date: r.published_date,
  }));
}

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

/** Runs one query through the first provider that works. Never throws; returns [] on total failure. */
export async function webSearch(query: string, opts: { news?: boolean } = {}): Promise<{ hits: SearchHit[]; provider: string; error?: string }> {
  const first = await searchOnce(query, !!opts.news);
  if (first.hits.length) return first;
  // Google occasionally returns nothing for long natural-language queries. Retry once, shorter.
  const short = query.split(/\s+/).slice(0, 6).join(" ");
  if (short !== query) {
    const retry = await searchOnce(short, !!opts.news);
    if (retry.hits.length) return retry;
  }
  return first;
}

async function searchOnce(query: string, news: boolean): Promise<{ hits: SearchHit[]; provider: string; error?: string }> {
  const keyed: [string, () => Promise<SearchHit[]>][] = [];
  if (env.serpKey) keyed.push(["serpapi", () => serpSearch(query, news)]);
  if (env.tavilyKey) keyed.push(["tavily", () => tavilySearch(query, news)]);

  let lastError = "";
  let answeredEmpty = false;
  for (const [provider, run] of keyed) {
    try {
      const hits = await run();
      if (hits.length) return { hits, provider };
      answeredEmpty = true;
      lastError = `${provider}: no results`;
    } catch (err) {
      lastError = `${provider}: ${err instanceof Error ? err.message : String(err)}`;
    }
  }
  // DuckDuckGo needs no key but is slow and rate limited. Use it only when no keyed provider is
  // configured or every keyed provider errored. An empty answer from a working provider is final.
  if (keyed.length && answeredEmpty) return { hits: [], provider: "none", error: lastError };
  try {
    const hits = await ddgSearch(query);
    if (hits.length) return { hits, provider: "duckduckgo" };
    lastError = "duckduckgo: no results";
  } catch (err) {
    lastError = `duckduckgo: ${err instanceof Error ? err.message : String(err)}`;
  }
  return { hits: [], provider: "none", error: lastError };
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
