import { describe, expect, it } from "vitest";
import { clean, diffPlans, listDelta, parseVerified, urlKey } from "@/lib/diff";
import type { AccountPlan, ChartBundle } from "@/lib/schemas";
import { EMPTY_CHARTS, makePlan } from "./fixtures";

const diff = (before: Partial<AccountPlan>, after: Partial<AccountPlan>, bc: ChartBundle = EMPTY_CHARTS, ac: ChartBundle = EMPTY_CHARTS) =>
  diffPlans({ plan: makePlan(before), charts: bc }, { plan: makePlan(after), charts: ac });

const section = (d: ReturnType<typeof diff>, key: string) => d.sections.find((s) => s.key === key);

describe("identical and reworded plans", () => {
  it("reports nothing for the same plan", () => {
    const d = diff({}, {});
    expect(d.total).toBe(0);
    expect(d.sections).toEqual([]);
    expect(d.numbers).toEqual([]);
  });

  it("ignores case, punctuation, word order of stopwords, plurals and citation markers", () => {
    const d = diff(
      { company_overview: "Acme builds payment software for enterprises. [1]", pain_points: ["Rising chargebacks"] },
      { company_overview: "ACME builds payment software for the enterprise [3, 4].", pain_points: ["rising chargebacks!"] },
    );
    expect(d.total).toBe(0);
  });

  it("ignores citation ids that shifted between versions", () => {
    expect(diff({ market_revenue: "Payments TAM of $2.5T in 2026 [2]." }, { market_revenue: "Payments TAM of $2.5T in 2026 [7]." }).total).toBe(0);
    expect(clean("Revenue grew [1, 2] last year [3].")).toBe("Revenue grew last year.");
  });

  it("does not count metadata that is not part of the plan content (id, version, timestamps, models)", () => {
    expect(diff({}, { id: "33333333-3333-4333-8333-333333333333", version: 5, updatedAt: "2027-01-01T00:00:00Z", models: { fast: "x" } }).total).toBe(0);
  });
});

describe("prose sections", () => {
  it("flags a changed number even when almost every word is the same", () => {
    const d = diff({ market_revenue: "Payments TAM of $2.5T in 2026." }, { market_revenue: "Payments TAM of $3.1T in 2026." });
    const s = section(d, "market_revenue")!;
    expect(s.updated).toHaveLength(1);
    expect(s.updated[0].before).toContain("2.5T");
    expect(s.updated[0].after).toContain("3.1T");
  });

  it("flags a changed number in a long sentence where nearly every word is shared", () => {
    const s = (pct: number) => `Acme reported revenue growth of ${pct} percent across its enterprise payments business throughout the United States market this year.`;
    const d = diff({ company_overview: s(12) }, { company_overview: s(19) });
    expect(section(d, "company_overview")!.updated).toHaveLength(1);
    // The same sentence with the number untouched but one filler word swapped is just rewording.
    expect(diff({ company_overview: s(12) }, { company_overview: s(12).replace("throughout", "across") }).total).toBe(0);
  });

  it("reports added and removed sentences", () => {
    const d = diff(
      { company_overview: "Acme builds payment software. It is based in Austin." },
      { company_overview: "Acme builds payment software. It acquired FraudCo for $400M in 2026." },
    );
    const s = section(d, "company_overview")!;
    expect(s.added).toEqual(["It acquired FraudCo for $400M in 2026."]);
    expect(s.removed).toEqual(["It is based in Austin."]);
  });

  it("treats a section that was empty as fully added", () => {
    const d = diff({ value_proposition: "" }, { value_proposition: "Cut chargebacks by 35%." });
    expect(section(d, "value_proposition")!.added).toEqual(["Cut chargebacks by 35%."]);
  });
});

describe("list sections", () => {
  it("finds added and removed items", () => {
    const d = diff(
      { pain_points: ["Rising chargebacks", "Cross-border fraud", "Manual reviews"] },
      { pain_points: ["Rising chargebacks", "Cross-border fraud", "Legacy core banking integration"] },
    );
    const s = section(d, "pain_points")!;
    expect(s.added).toEqual(["Legacy core banking integration"]);
    expect(s.removed).toEqual(["Manual reviews"]);
    expect(s.updated).toEqual([]);
  });

  it("pairs a changed item as an update rather than a remove plus an add", () => {
    const d = listDelta(["Expand to Asia in 2026"], ["Expand to Asia in 2027"]);
    expect(d.updated).toEqual([{ before: "Expand to Asia in 2026", after: "Expand to Asia in 2027" }]);
    expect(d.added).toEqual([]);
    expect(d.removed).toEqual([]);
  });

  it("does not depend on item order", () => {
    expect(listDelta(["Alpha initiative launch", "Beta rollout plan"], ["Beta rollout plan", "Alpha initiative launch"])).toEqual({ added: [], removed: [], updated: [] });
  });

  it("copes with undefined and empty lists", () => {
    expect(listDelta(undefined, undefined)).toEqual({ added: [], removed: [], updated: [] });
    expect(listDelta(undefined, ["New item"]).added).toEqual(["New item"]);
    expect(listDelta(["", "  "], [])).toEqual({ added: [], removed: [], updated: [] });
  });
});

describe("competitors and executives", () => {
  const scores = (n: number) => ({ market_presence: n, product_breadth: n, enterprise_fit: n, innovation: n, pricing_power: n });

  it("detects added and removed competitors and matches names despite a legal suffix", () => {
    const d = diff(
      { competitors: [{ name: "Rival One", differentiation: "Cheaper" }, { name: "Rival Two", differentiation: "EU focus" }] },
      { competitors: [{ name: "Rival One Inc.", differentiation: "Cheaper" }, { name: "Newcomer", differentiation: "AI-native fraud engine" }] },
    );
    const s = section(d, "competitors")!;
    expect(s.added).toEqual(["Newcomer \u2014 AI-native fraud engine"]);
    expect(s.removed).toEqual(["Rival Two \u2014 EU focus"]);
    expect(s.updated).toEqual([]);
  });

  it("reports a competitor's changed positioning and score moves of a point or more, not half a point", () => {
    const d = diff(
      { competitors: [{ name: "Rival One", differentiation: "Cheaper, fewer features", scores: scores(6) }] },
      { competitors: [{ name: "Rival One", differentiation: "Now bundles fraud tooling and costs more", scores: { ...scores(6), innovation: 8, pricing_power: 6.5 } }] },
    );
    const labels = section(d, "competitors")!.updated.map((u) => u.label);
    expect(labels).toContain("Rival One");
    expect(labels).toContain("Rival One \u00b7 Innovation");
    expect(labels).not.toContain("Rival One \u00b7 Pricing power");
  });

  it("reports an executive's new title but not unchanged relevance", () => {
    const d = diff(
      { key_executives: [{ name: "Jane Doe", title: "CFO", relevance: "Final decision maker" }] },
      { key_executives: [{ name: "Jane Doe", title: "CEO", relevance: "Final decision maker" }] },
    );
    expect(section(d, "key_executives")!.updated).toEqual([{ label: "Jane Doe", before: "Title: CFO", after: "Title: CEO" }]);
  });
});

describe("verified numbers", () => {
  const line = (rev: string, cap: string) => `Revenue (TTM): ${rev}  |  Market cap: ${cap}  |  YoY growth: 12.0%  (ACME)\nGrowth is steady.`;

  it("parses the verified line and leaves the prose", () => {
    const { facts, prose } = parseVerified(line("$4.10B", "$30.00B"));
    expect(Object.fromEntries(facts)).toEqual({ "Revenue (TTM)": "$4.10B", "Market cap": "$30.00B", "YoY growth": "12.0%" });
    expect(prose).toBe("Growth is steady.");
  });

  it("reports changed figures once, as numbers, and not again as changed prose", () => {
    const d = diff(
      { isPublic: true, ticker: "ACME", financial_snapshot: line("$4.10B", "$30.00B") },
      { isPublic: true, ticker: "ACME", financial_snapshot: line("$4.60B", "$30.00B") },
    );
    expect(d.numbers).toEqual([{ label: "Revenue (TTM)", before: "$4.10B", after: "$4.60B" }]);
    expect(section(d, "financial_snapshot")).toBeUndefined();
  });

  it("reports a company that went public", () => {
    const d = diff({ isPublic: false, ticker: null }, { isPublic: true, ticker: "ACME" });
    expect(d.numbers).toContainEqual({ label: "Listing", before: "Private", after: "Public (ACME)" });
  });

  it("compares annual revenue by year, including a newly reported year", () => {
    const rows = (r: { year: string; revenue?: number; netIncome?: number }[]): ChartBundle => ({ ...EMPTY_CHARTS, annual: { currency: "USD", rows: r } });
    const d = diff(
      {},
      {},
      rows([{ year: "2024", revenue: 3e9, netIncome: 1e8 }]),
      rows([{ year: "2024", revenue: 3e9, netIncome: 1e8 }, { year: "2025", revenue: 3.6e9, netIncome: 2e8 }]),
    );
    expect(d.numbers).toEqual([
      { label: "Revenue 2025", before: undefined, after: "$3.60B" },
      { label: "Net income 2025", before: undefined, after: "$200.00M" },
    ]);
  });

  it("ignores tiny rounding differences in annual figures", () => {
    const rows = (rev: number): ChartBundle => ({ ...EMPTY_CHARTS, annual: { currency: "USD", rows: [{ year: "2024", revenue: rev }] } });
    expect(diff({}, {}, rows(3_000_000_000), rows(3_000_000_100)).numbers).toEqual([]);
  });
});

describe("confidence, scores, sources, warnings, goal", () => {
  it("reports a confidence level that moved", () => {
    const d = diff(
      { confidence: { competitors: { level: "MEDIUM", rationale: "a" } } },
      { confidence: { competitors: { level: "HIGH", rationale: "b" } } },
    );
    expect(section(d, "competitors")!.confidence).toEqual({ before: "MEDIUM", after: "HIGH" });
    expect(d.total).toBe(1);
  });

  it("does not report a rationale rewrite or a level that appeared from nothing", () => {
    const d = diff(
      { confidence: { competitors: { level: "MEDIUM", rationale: "one source" } } },
      { confidence: { competitors: { level: "MEDIUM", rationale: "single source, agrees" }, pain_points: { level: "LOW", rationale: "" } } },
    );
    expect(d.sections).toEqual([]);
  });

  it("reports company score moves of a point or more", () => {
    const base = { market_presence: 8, product_breadth: 7, enterprise_fit: 8, innovation: 8, pricing_power: 7 };
    const d = diff({ company_scores: base }, { company_scores: { ...base, innovation: 6, pricing_power: 7.5 } });
    expect(d.scores).toEqual([{ label: "Innovation", before: 8, after: 6 }]);
  });

  it("compares sources by page, ignoring tracking parameters, www and trailing slashes", () => {
    const src = (id: number, url: string) => ({ id, title: `t${id}`, url, domain: "x", kind: "news" as const });
    const d = diff(
      { sources: [src(1, "https://www.news.example/acme/?utm_source=x"), src(2, "https://old.example/a")] },
      { sources: [src(1, "https://news.example/acme"), src(2, "https://new.example/b")] },
    );
    expect(d.sources.added.map((s) => s.url)).toEqual(["https://new.example/b"]);
    expect(d.sources.removed.map((s) => s.url)).toEqual(["https://old.example/a"]);
    expect(urlKey("https://A.example/p/?b=2&a=1&utm_medium=z#frag")).toBe("a.example/p?a=1&b=2");
    expect(urlKey("not a url ")).toBe("not a url");
  });

  it("reports warnings that appeared or went away", () => {
    const d = diff({ warnings: ["Acme is private; figures are estimates."] }, { warnings: ["Two sources disagree on headcount."] });
    expect(d.warnings.added).toEqual(["Two sources disagree on headcount."]);
    expect(d.warnings.removed).toEqual(["Acme is private; figures are estimates."]);
  });

  it("reports a changed goal but not a reworded one", () => {
    expect(diff({ goal: "Sell fraud detection" }, { goal: "Sell our analytics platform" }).goal).toEqual({ before: "Sell fraud detection", after: "Sell our analytics platform" });
    expect(diff({ goal: "Sell fraud detection" }, { goal: "sell fraud detection." }).goal).toBeUndefined();
  });
});

describe("evidence count", () => {
  const src = (id: number, url: string) => ({ id, title: `t${id}`, url, domain: "x", kind: "news" as const });

  it("counts new sources and changed verified figures, not rewritten prose", () => {
    const line = (rev: string) => `Revenue (TTM): ${rev}  |  Market cap: $30.00B  (ACME)\nGrowth is steady.`;
    const d = diff(
      { isPublic: true, ticker: "ACME", financial_snapshot: line("$4.10B"), pain_points: ["Manual reviews"], sources: [src(1, "https://a.example/x")] },
      {
        isPublic: true,
        ticker: "ACME",
        financial_snapshot: line("$4.60B"),
        pain_points: ["Legacy core banking integration", "Slow onboarding"],
        sources: [src(1, "https://a.example/x"), src(2, "https://b.example/y"), src(3, "https://c.example/z")],
      },
    );
    expect(d.evidence).toBe(3); // one changed figure + two new sources
    expect(d.total).toBeGreaterThan(d.evidence); // the pain-point rewrites are counted separately
  });

  it("does not count a source that disappeared, or one that only changed its tracking parameters", () => {
    const d = diff({ sources: [src(1, "https://a.example/x?utm_source=a"), src(2, "https://gone.example/q")] }, { sources: [src(1, "https://www.a.example/x/")] });
    expect(d.evidence).toBe(0);
    expect(d.sources.removed).toHaveLength(1);
  });

  it("is zero when only the wording differs", () => {
    expect(diff({ pain_points: ["Manual reviews"] }, { pain_points: ["Legacy core banking integration"] }).evidence).toBe(0);
  });
});

describe("totals", () => {
  it("counts every individual change once", () => {
    const d = diff(
      { pain_points: ["Manual reviews"], warnings: [], strategic_priorities: ["Expand to Asia"] },
      { pain_points: ["Legacy core banking integration"], warnings: ["Two sources disagree on headcount."], strategic_priorities: ["Expand to Asia", "Launch embedded finance in Brazil"] },
    );
    expect(d.total).toBe(4); // pain points: 1 added + 1 removed; strategic priorities: 1 added; warnings: 1 added
    expect(d.sections.map((s) => s.key)).toEqual(["strategic_priorities", "pain_points"]);
  });

  it("copes with a plan that has almost nothing in it", () => {
    const empty = { id: "x", version: 1, company: "X", goal: "", ticker: null, isPublic: false, sources: [], updatedAt: "", models: {} } as AccountPlan;
    const d = diffPlans({ plan: empty }, { plan: makePlan() });
    expect(d.total).toBeGreaterThan(5);
    expect(() => diffPlans({ plan: makePlan() }, { plan: empty })).not.toThrow();
  });
});
