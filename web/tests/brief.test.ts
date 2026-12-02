/** The one-page meeting brief: what it picks from a plan, and that its PDF really is one page. */
import { describe, expect, it } from "vitest";
import { BRIEF_LIMITS, buildBrief, clip, firstSentences, statsLine } from "@/lib/brief";
import { planToBriefPdf } from "@/lib/export/brief-pdf";
import type { AccountPlan } from "@/lib/schemas";
import { makePlan } from "./fixtures";

const pages = (pdf: Uint8Array) => (new TextDecoder("latin1").decode(pdf).match(/\/Type \/Page\b/g) ?? []).length;

const full = (over: Partial<AccountPlan> = {}) =>
  makePlan({
    company_overview: "Acme builds payment software for enterprises [1]. It is headquartered in Austin. It has 2,000 staff.",
    fit_assessment: "Strong fit: Acme is expanding cross-border [2].",
    fit_score: 8,
    confidence: { fit_assessment: { level: "MEDIUM", rationale: "x" }, financial_snapshot: { level: "MEDIUM", rationale: "x" } },
    strategic_priorities: ["Expand to Asia", "Launch embedded finance", "Cut costs", "A fourth one"],
    contacts: ["VP of Risk - owns losses [2]", "CEO - final say", "Head of Payments - checkout", "CFO - budget"],
    discovery_questions: ["Q1?", "Q2?", "Q3?", "Q4?", "Q5?"],
    call_opener: "I saw Acme is expanding [2].",
    objections: ["We use Riskified - ask what it misses", "No budget - shadow test", "Third"],
    tailoredTo: "Sift: Fraud API",
    stats: { kind: "full", seconds: 25, searches: 7, pagesRead: 4, sources: 2, at: "2026-12-01T00:00:00Z" },
    ...over,
  });

describe("what the brief picks from the plan", () => {
  it("keeps the first two sentences of the overview, with their citations", () => {
    expect(buildBrief(full()).overview).toBe("Acme builds payment software for enterprises [1]. It is headquartered in Austin.");
  });

  it("caps every list so the page cannot overflow", () => {
    const b = buildBrief(full());
    expect(b.priorities).toHaveLength(BRIEF_LIMITS.priorities);
    expect(b.contacts).toHaveLength(BRIEF_LIMITS.contacts);
    expect(b.questions).toHaveLength(BRIEF_LIMITS.questions);
    expect(b.objections).toHaveLength(BRIEF_LIMITS.objections);
    expect(b.contacts[0]).toBe("VP of Risk - owns losses [2]"); // in the plan's order
  });

  it("lists only the sources the brief itself cites", () => {
    const b = buildBrief(full());
    expect(b.sources.map((s) => s.id)).toEqual([1, 2]);
    expect(buildBrief(full({ company_overview: "No citations here.", fit_assessment: "None.", contacts: [], call_opener: "Hi." })).sources).toEqual([]);
  });

  it("shows the verified market-data line for a listed company, and a plain first sentence otherwise", () => {
    const listed = buildBrief(full({ isPublic: true, financial_snapshot: "Revenue (TTM): $1.2B  |  Market cap: $9B  (ACME)\nGrowing fast. Margins improved.", confidence: { financial_snapshot: { level: "HIGH", rationale: "Verified" } } }));
    expect(listed.numbers).toEqual({ text: "Revenue (TTM): $1.2B | Market cap: $9B (ACME)", verified: true }); // spacing collapsed
    const private_ = buildBrief(full({ financial_snapshot: "Revenue about $1B (estimated). Up 20%." }));
    expect(private_.numbers).toEqual({ text: "Revenue about $1B (estimated).", verified: false });
  });

  it("works for a plan made before outreach existed", () => {
    const b = buildBrief(makePlan());
    expect(b.fit).toBeUndefined();
    expect(b.contacts).toEqual([]);
    expect(b.opener).toBeUndefined();
    expect(b.overview).toMatch(/Acme/);
  });

  it("carries the first warning and says how many more there are", () => {
    const b = buildBrief(full({ warnings: ["Acme is private.", "Figures conflict.", "Old sources."] }));
    expect(b.caution).toEqual({ text: "Acme is private.", total: 3 });
  });
});

describe("shortening text", () => {
  it("cuts at a word end and never leaves half a citation marker", () => {
    expect(clip("one two three four", 10)).toBe("one two\u2026");
    expect(clip("Revenue grew [12] fast", 15)).toBe("Revenue grew\u2026");
    expect(clip("short", 10)).toBe("short");
  });

  it("splits sentences after their citations, and not inside a number", () => {
    expect(firstSentences("Revenue was $1.5B in 2025 [1]. Margins rose [2]. Third.", 2)).toBe("Revenue was $1.5B in 2025 [1]. Margins rose [2].");
    expect(firstSentences("", 2)).toBe("");
  });
});

describe("how the run is described", () => {
  it("states measured numbers only", () => {
    expect(statsLine({ kind: "full", seconds: 25, searches: 7, pagesRead: 4, sources: 12, at: "" })).toBe("Researched in 25 s from 12 sources (7 searches, 4 pages read)");
    expect(statsLine({ kind: "update", seconds: 150, searches: 1, pagesRead: 1, sources: 1, at: "" })).toBe("Last updated in 3 min from 1 source (1 search, 1 page read)");
    expect(statsLine(undefined)).toBe("");
    expect(statsLine({ kind: "full", seconds: 0, searches: 0, pagesRead: 0, sources: 0, at: "" })).toBe(""); // nothing measured
  });
});

describe("the brief as a PDF", () => {
  it("is a real PDF of exactly one page", async () => {
    const pdf = await planToBriefPdf(full());
    expect(new TextDecoder().decode(pdf.slice(0, 5))).toBe("%PDF-");
    expect(pages(pdf)).toBe(1);
  });

  it("stays on one page when every section is as long as the model could make it", async () => {
    const long = (n: number) => Array.from({ length: n }, (_, i) => `Item ${i} ${"with a great deal of detailed explanation ".repeat(12)}`);
    const pdf = await planToBriefPdf(
      full({
        company: "A".repeat(200),
        goal: "g".repeat(600),
        company_overview: "Sentence one is long. ".repeat(80),
        fit_assessment: "Reason. ".repeat(200),
        strategic_priorities: long(10),
        pain_points: long(10),
        contacts: long(10),
        discovery_questions: long(10),
        call_opener: "Opener. ".repeat(200),
        objections: long(10),
        warnings: long(5),
        sources: Array.from({ length: 40 }, (_, i) => ({ id: i + 1, title: `Source ${i + 1} ${"title ".repeat(20)}`, url: `https://s${i}.example`, domain: `s${i}.example`, kind: "news" as const })),
      }),
    );
    expect(pages(pdf)).toBe(1);
  });

  it("does not crash on hostile or unusual characters, or on a plan with almost nothing in it", async () => {
    expect(pages(await planToBriefPdf(full({ company: "Ac\u0000me \u{1F680} \u202E<script>", call_opener: "\u3010source 1\u3011 emoji \u2705" })))).toBe(1);
    expect(pages(await planToBriefPdf(makePlan({ company_overview: "", strategic_priorities: [], pain_points: [], sources: [] })))).toBe(1);
  });
});
