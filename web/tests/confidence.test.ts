import { describe, expect, it } from "vitest";
import { describeEvidence, explainConfidence } from "@/lib/confidence";
import type { Source } from "@/lib/schemas";
import { makePlan } from "./fixtures";

const src = (id: number, domain: string, kind: Source["kind"] = "news"): Source => ({ id, title: `T${id}`, url: `https://${domain}/p${id}`, domain, kind });

describe("explaining a section's confidence", () => {
  it("returns null when the section has no rating", () => {
    expect(explainConfidence(makePlan(), "pain_points")).toBeNull();
    expect(explainConfidence(makePlan({ confidence: undefined }), "company_overview")).toBeNull();
  });

  it("lists the cited sources in id order with their kinds and distinct sites", () => {
    const plan = makePlan({
      sources: [src(1, "acme.example", "official"), src(2, "news.example"), src(3, "www.news.example")],
      citations: { company_overview: [3, 1, 2, 2] },
      confidence: { company_overview: { level: "HIGH", rationale: "Two sources agree." } },
    });
    const e = explainConfidence(plan, "company_overview")!;
    expect(e.sources.map((s) => s.id)).toEqual([1, 2, 3]);
    expect(e.sites).toBe(2); // news.example and www.news.example are one site
    expect(e.kinds).toEqual({ official: 1, news: 2 });
    expect(e.caution).toBeUndefined();
    expect(describeEvidence(e)).toBe("3 sources from 2 sites: 1 official, 2 news");
  });

  it("cautions when HIGH rests on a single site", () => {
    const plan = makePlan({
      sources: [src(1, "news.example"), src(2, "www.news.example")],
      citations: { company_overview: [1, 2] },
      confidence: { company_overview: { level: "HIGH", rationale: "x" } },
    });
    expect(explainConfidence(plan, "company_overview")!.caution).toMatch(/one site/);
  });

  it("does not caution for MEDIUM or LOW on a single site", () => {
    const plan = makePlan({
      sources: [src(1, "news.example")],
      citations: { company_overview: [1], competitors: [1] },
      confidence: { company_overview: { level: "MEDIUM", rationale: "" }, competitors: { level: "LOW", rationale: "" } },
    });
    expect(explainConfidence(plan, "company_overview")!.caution).toBeUndefined();
    expect(explainConfidence(plan, "competitors")!.caution).toBeUndefined();
  });

  it("cautions when a section has a rating but cites nothing", () => {
    const plan = makePlan({ citations: {}, confidence: { competitors: { level: "MEDIUM", rationale: "inferred" } } });
    const e = explainConfidence(plan, "competitors")!;
    expect(e.sources).toEqual([]);
    expect(e.caution).toMatch(/No sources are cited/);
    expect(describeEvidence(e)).toBe("No cited sources");
  });

  it("ignores citations that point at sources that no longer exist", () => {
    const plan = makePlan({ sources: [src(1, "a.example")], citations: { competitors: [1, 99] }, confidence: { competitors: { level: "MEDIUM", rationale: "" } } });
    expect(explainConfidence(plan, "competitors")!.sources.map((s) => s.id)).toEqual([1]);
  });

  it("treats a public company's HIGH financial snapshot as verified market data, with no caution", () => {
    const plan = makePlan({ isPublic: true, ticker: "ACME", citations: {}, confidence: { financial_snapshot: { level: "HIGH", rationale: "Verified market data from Yahoo Finance." } } });
    const e = explainConfidence(plan, "financial_snapshot")!;
    expect(e.verified).toBe(true);
    expect(e.caution).toBeUndefined();
    expect(describeEvidence(e)).toBe("Verified market data");
  });

  it("does not call a private company's financials verified", () => {
    const plan = makePlan({ isPublic: false, citations: {}, confidence: { financial_snapshot: { level: "HIGH", rationale: "" } } });
    const e = explainConfidence(plan, "financial_snapshot")!;
    expect(e.verified).toBe(false);
    expect(e.caution).toBeDefined();
  });

  it("copes with a missing rationale and missing sources/citations", () => {
    const plan = makePlan({ confidence: { competitors: { level: "LOW" } as never } });
    delete (plan as { sources?: unknown }).sources;
    delete (plan as { citations?: unknown }).citations;
    const e = explainConfidence(plan, "competitors")!;
    expect(e.rationale).toBe("");
    expect(e.sources).toEqual([]);
  });
});
