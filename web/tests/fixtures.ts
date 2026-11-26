import type { AccountPlan, ChartBundle } from "@/lib/schemas";

export const UUID_A = "11111111-1111-4111-8111-111111111111";
export const UUID_B = "22222222-2222-4222-8222-222222222222";

export function makePlan(over: Partial<AccountPlan> = {}): AccountPlan {
  return {
    id: UUID_A,
    version: 1,
    company: "Acme",
    goal: "Sell fraud detection",
    ticker: null,
    isPublic: false,
    updatedAt: "2026-11-26T00:00:00.000Z",
    models: { fast: "groq/x", deep: "groq/x" },
    sources: [
      { id: 1, title: "Acme overview", url: "https://acme.example/about", domain: "acme.example", kind: "official" },
      { id: 2, title: "Acme raises", url: "https://news.example/acme", domain: "news.example", kind: "news" },
    ],
    company_overview: "Acme builds payment software for enterprises.",
    financial_snapshot: "Revenue about $1B (estimated).",
    market_revenue: "Payments TAM of $2.5T in 2026.",
    competitors: [
      { name: "Rival One", differentiation: "Cheaper, fewer features", scores: { market_presence: 7, product_breadth: 6, enterprise_fit: 7, innovation: 6, pricing_power: 5 } },
      { name: "Rival Two", differentiation: "Stronger in Europe", scores: { market_presence: 6, product_breadth: 7, enterprise_fit: 6, innovation: 7, pricing_power: 6 } },
      { name: "Rival Three", differentiation: "Focus on SMB", scores: { market_presence: 5, product_breadth: 5, enterprise_fit: 4, innovation: 5, pricing_power: 5 } },
    ],
    key_executives: [{ name: "Jane Doe", title: "CEO", relevance: "Final decision maker" }],
    strategic_priorities: ["Expand to Asia", "Launch embedded finance"],
    pain_points: ["Rising chargebacks", "Cross-border fraud", "Manual reviews"],
    value_proposition: "Cut chargebacks by 35% without adding friction at checkout.",
    action_plan: ["Meet the VP of Risk in Q1", "Run a 14-day shadow POC", "Present ROI to the CFO"],
    company_scores: { market_presence: 8, product_breadth: 7, enterprise_fit: 8, innovation: 8, pricing_power: 7 },
    confidence: {
      company_overview: { level: "HIGH", rationale: "Two sources agree." },
      financial_snapshot: { level: "MEDIUM", rationale: "Estimate from news." },
      competitors: { level: "MEDIUM", rationale: "Single source." },
    },
    citations: { company_overview: [1, 2], financial_snapshot: [2] },
    warnings: ["Acme is private; figures are estimates."],
    ...over,
  };
}

export const EMPTY_CHARTS: ChartBundle = {
  confidence: { counts: { HIGH: 1, MEDIUM: 2, LOW: 0 }, sections: [] },
  sourceMix: [],
  notes: [],
};
