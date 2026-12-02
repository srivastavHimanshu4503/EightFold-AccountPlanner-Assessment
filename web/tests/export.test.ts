import { describe, expect, it } from "vitest";
import { pdfSafe, planToPdf } from "@/lib/export/pdf";
import { planToPptx } from "@/lib/export/pptx";
import { planToMarkdown } from "@/lib/export/markdown";
import type { AccountPlan, ChartBundle } from "@/lib/schemas";
import { EMPTY_CHARTS, makePlan } from "./fixtures";

const CHARTS: ChartBundle = {
  ...EMPTY_CHARTS,
  priceHistory: { ticker: "ACME", currency: "USD", points: Array.from({ length: 24 }, (_, i) => ({ date: `2025-${String((i % 12) + 1).padStart(2, "0")}`, close: 100 + i })) },
  annual: { currency: "USD", rows: [{ year: "2024", revenue: 1e9, netIncome: 1e8 }, { year: "2025", revenue: 1.2e9, netIncome: 1.5e8 }] },
  radar: { dimensions: ["A", "B", "C", "D", "E"], series: [{ name: "Acme", isTarget: true, values: [8, 7, 8, 8, 7] }, { name: "Rival", isTarget: false, values: [6, 6, 6, 6, 6] }] },
  confidence: { counts: { HIGH: 1, MEDIUM: 1, LOW: 0 }, sections: [{ key: "company_overview", title: "Company overview", level: "HIGH" }, { key: "competitors", title: "Competitors", level: "MEDIUM" }] },
};

// Every character that crashed the old Python exporter, plus a few more.
const HOSTILE = "\u201cquoted\u201d it\u2019s \u2026 \u2192 \u2248 \u2713 \u20ac \u20b9 \u2705 \u26a0\ufe0f \U0001f680 \u65e5\u672c";

describe("PDF export", () => {
  it("replaces glyphs the font lacks instead of throwing", () => {
    const out = pdfSafe(HOSTILE);
    expect(out).toContain("\u201cquoted\u201d");
    expect(out).toContain("\u20b9");
    expect(out).toContain("[ok]");
    expect(out).not.toContain("\u2705");
    expect(out).not.toContain("\u65e5");
    expect(pdfSafe(null)).toBe("");
    expect(pdfSafe({ a: "x", b: "y" })).toBe('{"a":"x","b":"y"}');
  });

  it("breaks very long unbroken tokens so lines can wrap", () => {
    expect(pdfSafe("https://example.com/" + "a".repeat(300))).toMatch(/\s/);
  });

  it("produces a valid multi-page PDF for a normal plan", async () => {
    const pdf = await planToPdf(makePlan(), CHARTS);
    expect(pdf.subarray(0, 4).toString()).toBe("%PDF");
    expect(pdf.length).toBeGreaterThan(5_000);
  });

  it.each<[string, Partial<AccountPlan>]>([
    ["hostile characters everywhere", { company: `Soci\u00e9t\u00e9 ${HOSTILE}`, company_overview: HOSTILE, pain_points: [HOSTILE, "ok"] }],
    ["a 400-character URL", { company_overview: "see https://example.com/" + "a".repeat(400) }],
    ["huge text", { company_overview: "word ".repeat(8000) }],
    ["empty sections", { company_overview: "", competitors: [], pain_points: [], action_plan: [] }],
    ["no sources and no warnings", { sources: [], warnings: [] }],
    ["a 200-character company name", { company: "A".repeat(200) }],
  ])("does not crash on %s", async (_n, over) => {
    const pdf = await planToPdf(makePlan(over), CHARTS);
    expect(pdf.subarray(0, 4).toString()).toBe("%PDF");
  });
});

describe("PowerPoint and Markdown export", () => {
  it("builds a .pptx archive, with and without market data", async () => {
    const withCharts = await planToPptx(makePlan({ ticker: "ACME", isPublic: true }), CHARTS);
    const without = await planToPptx(makePlan(), EMPTY_CHARTS);
    for (const f of [withCharts, without]) expect(f.subarray(0, 2).toString()).toBe("PK");
    expect(withCharts.length).toBeGreaterThan(without.length); // extra chart slides
  });

  it("survives hostile text", async () => {
    const f = await planToPptx(makePlan({ company_overview: HOSTILE, pain_points: [HOSTILE] }), CHARTS);
    expect(f.subarray(0, 2).toString()).toBe("PK");
  });

  it("renders Markdown with tables, confidence and linked sources", () => {
    const md = planToMarkdown(makePlan({ competitors: [{ name: "A|B", differentiation: "line\nbreak" }] }));
    expect(md).toContain("# Account plan: Acme");
    expect(md).toContain("(HIGH confidence)");
    expect(md).toContain("[Acme overview](https://acme.example/about)");
    expect(md).toContain("A\\|B"); // pipes cannot break the table
    expect(md).not.toMatch(/\| line\nbreak/);
  });
});
