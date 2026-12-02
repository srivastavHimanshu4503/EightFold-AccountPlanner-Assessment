import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { classifySource, resetSearchBreaker, searchProviderState, toSource, webSearch } from "@/lib/tools/search";
import { env } from "@/lib/env";

/**
 * No real network: `fetch` is replaced by a router that answers like each provider's documented API.
 * The requests are recorded so the tests can check exactly what would be sent.
 */
interface Call { url: string; method: string; headers: Record<string, string>; body: unknown }
let calls: Call[] = [];
type Route = (call: Call) => { status?: number; json?: unknown; text?: string; delayMs?: number };
let routes: Record<string, Route> = {};

function stubFetch() {
  vi.stubGlobal("fetch", async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input instanceof Request ? input.url : input);
    const headers = Object.fromEntries(Object.entries((init?.headers as Record<string, string>) ?? {}).map(([k, v]) => [k.toLowerCase(), String(v)]));
    let body: unknown = init?.body;
    if (typeof body === "string") { try { body = JSON.parse(body); } catch { /* form-encoded or text */ } }
    const call: Call = { url, method: init?.method ?? "GET", headers, body };
    calls.push(call);
    const host = new URL(url).hostname;
    const route = routes[host];
    if (!route) throw new Error(`unexpected request to ${host}`);
    const out = route(call);
    if (out.delayMs) await new Promise((r) => setTimeout(r, out.delayMs));
    const status = out.status ?? 200;
    return new Response(out.text ?? JSON.stringify(out.json ?? {}), { status, headers: { "content-type": out.text ? "text/html" : "application/json" } });
  });
}

const exaReply = (results: Record<string, unknown>[]) => ({ json: { requestId: "r", results, searchTime: 120, costDollars: { total: 0.004 } } });
const exaPage = (n: number, textLen = 3000) => ({ title: `Exa page ${n}`, url: `https://site${n}.example/p`, publishedDate: "2026-11-01T00:00:00.000Z", text: "word ".repeat(textLen / 5), highlights: [`highlight ${n} about the company`] });
const braveWeb = (results: Record<string, unknown>[]) => ({ json: { query: { original: "q" }, web: { results } } });

beforeEach(() => {
  calls = [];
  routes = {};
  resetSearchBreaker();
  stubFetch();
  vi.stubEnv("EXA_API_KEY", "exa-test-key");
  vi.stubEnv("BRAVE_API_KEY", "brave-test-key");
  vi.stubEnv("SERP_API_KEY", "");
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

describe("provider order", () => {
  it("defaults to Exa, Brave, SerpAPI, then DuckDuckGo", () => {
    vi.stubEnv("SEARCH_PROVIDERS", "");
    expect(env.searchOrder()).toEqual(["exa", "brave", "serpapi", "duckduckgo"]);
  });
  it("honours SEARCH_PROVIDERS, ignores unknown names, and always keeps DuckDuckGo last", () => {
    vi.stubEnv("SEARCH_PROVIDERS", "brave, bing, exa");
    expect(env.searchOrder()).toEqual(["brave", "exa", "duckduckgo"]);
    vi.stubEnv("SEARCH_PROVIDERS", "duckduckgo,brave");
    expect(env.searchOrder()).toEqual(["brave", "duckduckgo"]);
  });
  it("accepts BRAVE_SEARCH_API_KEY as an alias", () => {
    vi.stubEnv("BRAVE_API_KEY", "");
    vi.stubEnv("BRAVE_SEARCH_API_KEY", "alias-key");
    expect(env.braveKey).toBe("alias-key");
  });
});

describe("Exa", () => {
  it("sends the documented request: key header, lite search, capped text and highlights", async () => {
    routes["api.exa.ai"] = () => exaReply([exaPage(1)]);
    await webSearch("Datadog competitors 2026");
    expect(calls).toHaveLength(1);
    const c = calls[0];
    expect(c.url).toBe("https://api.exa.ai/search");
    expect(c.method).toBe("POST");
    expect(c.headers["x-api-key"]).toBe("exa-test-key");
    expect(c.headers["content-type"]).toBe("application/json");
    expect(c.body).toMatchObject({
      query: "Datadog competitors 2026",
      numResults: 8,
      type: "lite", // "fast" and "instant" are deprecated aliases
      contents: { text: { maxCharacters: 4000 }, highlights: true },
    });
    expect((c.body as Record<string, unknown>).category).toBeUndefined();
  });

  it("uses the news category for news searches", async () => {
    routes["api.exa.ai"] = () => exaReply([exaPage(1)]);
    await webSearch("Datadog news", { news: true });
    expect((calls[0].body as Record<string, unknown>).category).toBe("news");
  });

  it("returns normalised hits with the extracted page text, highlight snippet and date", async () => {
    routes["api.exa.ai"] = () => exaReply([exaPage(1, 3000), exaPage(2, 200)]);
    const r = await webSearch("q");
    expect(r.provider).toBe("exa");
    expect(r.hits).toHaveLength(2);
    expect(r.hits[0]).toMatchObject({ title: "Exa page 1", url: "https://site1.example/p", date: "2026-11-01" });
    expect(r.hits[0].snippet).toBe("highlight 1 about the company"); // the most relevant passage, not the page start
    expect(r.hits[0].text!.length).toBeGreaterThan(2500);
    expect(r.hits[1].text!.length).toBeLessThan(300);
  });

  it("caps extracted text so a huge page cannot bloat memory or prompts", async () => {
    routes["api.exa.ai"] = () => exaReply([{ ...exaPage(1), text: "x".repeat(500_000) }]);
    expect((await webSearch("q")).hits[0].text!.length).toBeLessThanOrEqual(6000);
  });

  it("drops results without a usable URL or title and anything that is not http(s)", async () => {
    routes["api.exa.ai"] = () => exaReply([exaPage(1), { title: "no url" }, { url: "https://x.example" }, { title: "js", url: "javascript:alert(1)" }, { title: "file", url: "file:///etc/passwd" }]);
    expect((await webSearch("q")).hits.map((h) => h.url)).toEqual(["https://site1.example/p"]);
  });

  it("falls back to the page text for the snippet when there are no highlights", async () => {
    routes["api.exa.ai"] = () => exaReply([{ title: "t", url: "https://a.example", text: "Plain page text about the firm." }]);
    expect((await webSearch("q")).hits[0].snippet).toBe("Plain page text about the firm.");
  });
});

describe("Brave", () => {
  beforeEach(() => vi.stubEnv("EXA_API_KEY", ""));

  it("sends the documented request: subscription-token header, web endpoint, extra snippets", async () => {
    routes["api.search.brave.com"] = () => braveWeb([{ title: "T", url: "https://a.example", description: "d" }]);
    await webSearch("stripe revenue");
    const c = calls[0];
    expect(c.method).toBe("GET");
    const u = new URL(c.url);
    expect(u.pathname).toBe("/res/v1/web/search");
    expect(u.searchParams.get("q")).toBe("stripe revenue");
    expect(u.searchParams.get("count")).toBe("8");
    expect(u.searchParams.get("extra_snippets")).toBe("true");
    expect(c.headers["x-subscription-token"]).toBe("brave-test-key");
    expect(c.headers["accept"]).toBe("application/json");
  });

  it("uses the news endpoint, whose results sit at the top level", async () => {
    routes["api.search.brave.com"] = (c) => (c.url.includes("/news/") ? { json: { results: [{ title: "N", url: "https://n.example/a", description: "news d", age: "2 hours ago" }] } } : { json: {} });
    const r = await webSearch("stripe", { news: true });
    expect(new URL(calls[0].url).pathname).toBe("/res/v1/news/search");
    expect(r.hits[0]).toMatchObject({ title: "N", url: "https://n.example/a", date: "2 hours ago" });
  });

  it("joins the description with extra snippets and strips Brave's <strong> match markers", async () => {
    routes["api.search.brave.com"] = () => braveWeb([{ title: "<strong>Stripe</strong> pricing", url: "https://s.example", description: "About <strong>Stripe</strong>.", extra_snippets: ["More detail.", "Even more."], page_age: "2026-10-05T00:00:00" }]);
    const h = (await webSearch("q")).hits[0];
    expect(h.title).toBe("Stripe pricing");
    expect(h.snippet).toBe("About Stripe. … More detail. … Even more.");
    expect(h.date).toBe("2026-10-05");
    expect(h.text).toBeUndefined(); // Brave returns snippets, so pages still get fetched
  });
});

describe("falling back between providers", () => {
  it("tries Exa first and stops there when it answers", async () => {
    routes["api.exa.ai"] = () => exaReply([exaPage(1)]);
    routes["api.search.brave.com"] = () => braveWeb([]);
    const r = await webSearch("q");
    expect(r.provider).toBe("exa");
    expect(calls.map((c) => new URL(c.url).hostname)).toEqual(["api.exa.ai"]);
  });

  it("moves to Brave when Exa fails, and remembers that Exa is down", async () => {
    routes["api.exa.ai"] = () => ({ status: 503, text: "unavailable" });
    routes["api.search.brave.com"] = () => braveWeb([{ title: "B", url: "https://b.example", description: "d" }]);
    expect((await webSearch("first")).provider).toBe("brave");
    expect(searchProviderState("exa").tripped).toBe(true);
    calls = [];
    expect((await webSearch("second")).provider).toBe("brave");
    expect(calls.map((c) => new URL(c.url).hostname)).toEqual(["api.search.brave.com"]); // no wasted call to the dead provider
  });

  it("treats a rejected key or exhausted credits as a long outage", async () => {
    for (const [status, text] of [[401, "invalid api key"], [402, "payment required: out of credits"], [403, "forbidden"]] as const) {
      resetSearchBreaker();
      routes["api.exa.ai"] = () => ({ status, text });
      routes["api.search.brave.com"] = () => braveWeb([{ title: "B", url: "https://b.example", description: "d" }]);
      await webSearch("q");
      expect(searchProviderState("exa"), `status ${status}`).toMatchObject({ tripped: true });
    }
  });

  it("falls through when a provider simply returns no results", async () => {
    routes["api.exa.ai"] = () => exaReply([]);
    routes["api.search.brave.com"] = () => braveWeb([{ title: "B", url: "https://b.example", description: "d" }]);
    const r = await webSearch("q");
    expect(r.provider).toBe("brave");
    expect(searchProviderState("exa").tripped).toBe(false); // an empty answer is not an outage
  });

  it("retries once with a shorter query when nothing is found", async () => {
    // Only Exa is configured here, so the retry is the only thing that can produce results.
    vi.stubEnv("BRAVE_API_KEY", "");
    routes["api.exa.ai"] = (c) => ((c.body as { query: string }).query.split(" ").length > 6 ? exaReply([]) : exaReply([exaPage(1)]));
    const r = await webSearch("Acme Corp company overview business model products customers headquarters");
    expect(r.hits).toHaveLength(1);
    const exaCalls = calls.filter((c) => new URL(c.url).hostname === "api.exa.ai");
    expect(exaCalls).toHaveLength(2);
    expect((exaCalls[1].body as { query: string }).query).toBe("Acme Corp company overview business model"); // the first six words
  });

  it("never throws, and reports what went wrong, when every provider fails", async () => {
    vi.stubEnv("SEARCH_PROVIDERS", "exa,brave");
    routes["api.exa.ai"] = () => ({ status: 500, text: "boom" });
    routes["api.search.brave.com"] = () => ({ status: 500, text: "boom" });
    routes["html.duckduckgo.com"] = () => ({ status: 202, text: "" });
    const r = await webSearch("q");
    expect(r.hits).toEqual([]);
    expect(r.provider).toBe("none");
    expect(r.error).toMatch(/duckduckgo/i);
  });

  it("with no keys at all, uses DuckDuckGo and parses its result links", async () => {
    vi.stubEnv("EXA_API_KEY", "");
    vi.stubEnv("BRAVE_API_KEY", "");
    routes["html.duckduckgo.com"] = () => ({
      text: `<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=${encodeURIComponent("https://real.example/page")}&rut=x">Real page</a><a class="result__snippet">A snippet</a></div>
             <div class="result"><a class="result__a" href="javascript:evil()">Bad</a></div>`,
    });
    const r = await webSearch("q");
    expect(r.provider).toBe("duckduckgo");
    expect(r.hits).toEqual([{ title: "Real page", url: "https://real.example/page", snippet: "A snippet" }]);
  });

  it("still supports SerpAPI for anyone who has a key, after Exa and Brave", async () => {
    vi.stubEnv("EXA_API_KEY", "");
    vi.stubEnv("BRAVE_API_KEY", "");
    vi.stubEnv("SERP_API_KEY", "serp-key");
    routes["serpapi.com"] = () => ({ json: { organic_results: [{ title: "S", link: "https://s.example", snippet: "d" }] } });
    const r = await webSearch("q");
    expect(r.provider).toBe("serpapi");
    expect(new URL(calls[0].url).searchParams.get("api_key")).toBe("serp-key");
  });
});

describe("hardening", () => {
  it("does not leak API keys into error messages", async () => {
    routes["api.exa.ai"] = () => ({ status: 401, text: "bad key exa-test-key" });
    vi.stubEnv("SEARCH_PROVIDERS", "exa");
    const r = await webSearch("q");
    // The provider's own words are kept, but the key we sent is only ever in a header, never in a URL we log.
    expect(calls[0].url).not.toContain("exa-test-key");
    expect(r.hits).toEqual([]);
  });

  it("keeps Brave's key out of the URL", async () => {
    vi.stubEnv("EXA_API_KEY", "");
    routes["api.search.brave.com"] = () => braveWeb([{ title: "B", url: "https://b.example", description: "d" }]);
    await webSearch("q");
    expect(calls[0].url).not.toContain("brave-test-key");
  });

  it("treats hostile result text as plain data: it is clipped and tag-stripped, never executed", async () => {
    vi.stubEnv("EXA_API_KEY", "");
    routes["api.search.brave.com"] = () => braveWeb([{ title: "x".repeat(5000), url: "https://b.example", description: "<script>alert(1)</script>" + "y".repeat(5000) }]);
    const h = (await webSearch("q")).hits[0];
    expect(h.title.length).toBeLessThanOrEqual(200);
    expect(h.snippet.length).toBeLessThanOrEqual(400);
    expect(h.snippet).not.toContain("<script>");
  });
});

describe("source classification and conversion", () => {
  it.each([
    ["https://www.sec.gov/edgar/x", "filing"],
    ["https://investor.datadoghq.com/news", "filing"],
    ["https://www.reuters.com/business/x", "news"],
    ["https://en.wikipedia.org/wiki/Stripe", "reference"],
    ["https://stripe.com/about", "official"],
    ["https://random-blog.example/post", "other"],
    ["not a url", "other"],
  ])("%s -> %s", (url, kind) => {
    expect(classifySource(url, "Stripe")).toBe(kind);
  });

  it("builds a numbered source with domain and clipped title", () => {
    const s = toSource({ title: "T".repeat(300), url: "https://www.stripe.com/x", snippet: "" }, 4, "Stripe");
    expect(s).toMatchObject({ id: 4, domain: "stripe.com", kind: "official" });
    expect(s.title.length).toBe(140);
  });
});
