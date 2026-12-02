/**
 * Shared schemas and types.
 * Client code must use `import type` from this file so zod is not bundled into the browser.
 */
import { z } from "zod";

// ── Sections ────────────────────────────────────────────────────────────────

export const SECTION_KEYS = [
  "company_overview",
  "financial_snapshot",
  "market_revenue",
  "competitors",
  "key_executives",
  "strategic_priorities",
  "pain_points",
  "value_proposition",
  "action_plan",
  // The outreach layer: what to do with the research. Shown on its own tab, written in the same pass.
  "fit_assessment",
  "contacts",
  "discovery_questions",
  "outreach_email",
  "call_opener",
  "objections",
] as const;
export type SectionKey = (typeof SECTION_KEYS)[number];

/** The sections on the Outreach tab. "outreach" as a section update rewrites all of them. */
export const OUTREACH_KEYS = ["fit_assessment", "contacts", "discovery_questions", "outreach_email", "call_opener", "objections"] as const satisfies readonly SectionKey[];
export const isOutreachKey = (k: string): boolean => (OUTREACH_KEYS as readonly string[]).includes(k);

export const SECTION_TITLES: Record<SectionKey, string> = {
  company_overview: "Company overview",
  financial_snapshot: "Financial snapshot",
  market_revenue: "Market size (TAM)",
  competitors: "Competitors",
  key_executives: "Key executives",
  strategic_priorities: "Strategic priorities",
  pain_points: "Pain points",
  value_proposition: "Value proposition",
  action_plan: "Action plan",
  fit_assessment: "Fit",
  contacts: "Who to contact",
  discovery_questions: "Discovery questions",
  outreach_email: "First email",
  call_opener: "Call opener",
  objections: "Objections and answers",
};

export const SCORE_DIMENSIONS = [
  { key: "market_presence", label: "Market presence" },
  { key: "product_breadth", label: "Product breadth" },
  { key: "enterprise_fit", label: "Enterprise fit" },
  { key: "innovation", label: "Innovation" },
  { key: "pricing_power", label: "Pricing power" },
] as const;

// ── Lenient LLM-output helpers ──────────────────────────────────────────────
// Models sometimes return a string where a list is expected, or an object where a
// string is expected. Coerce instead of failing the whole run.

const stringify = (v: unknown): string => {
  if (v == null) return "";
  if (typeof v === "string") return v.trim();
  if (typeof v === "number" || typeof v === "boolean") return String(v);
  if (Array.isArray(v)) return v.map(stringify).filter(Boolean).join("; ");
  if (typeof v === "object") {
    return Object.values(v as Record<string, unknown>)
      .map(stringify)
      .filter(Boolean)
      .join(" - ");
  }
  return String(v);
};

export const looseString = z.preprocess(stringify, z.string());
export const looseStringList = z.preprocess((v) => {
  if (v == null) return [];
  const arr = Array.isArray(v) ? v : [v];
  return arr.map(stringify).filter(Boolean);
}, z.array(z.string()));

const score = z.preprocess((v) => {
  const n = typeof v === "string" ? Number(v) : v;
  return typeof n === "number" && Number.isFinite(n) ? Math.min(10, Math.max(0, n)) : 5;
}, z.number());

export const ScoresSchema = z.object({
  market_presence: score,
  product_breadth: score,
  enterprise_fit: score,
  innovation: score,
  pricing_power: score,
});
export type Scores = z.infer<typeof ScoresSchema>;

export const LevelSchema = z.preprocess(
  (v) => (typeof v === "string" ? v.trim().toUpperCase().split(/[^A-Z]/)[0] : v),
  z.enum(["HIGH", "MEDIUM", "LOW"]),
);
export type Level = z.infer<typeof LevelSchema>;

/** A bare string ("Cisco" or "Cisco - network security") becomes {name, ...} instead of failing the plan. */
const fromText = (fields: [string, string]) => (v: unknown) => {
  if (typeof v !== "string") return v;
  const [head, ...rest] = v.split(/\s+[-\u2013\u2014:]\s+|:\s+/);
  return { [fields[0]]: head.trim(), [fields[1]]: rest.join(" - ").trim() };
};

export const CompetitorSchema = z.preprocess(
  fromText(["name", "differentiation"]),
  z.object({
    name: looseString,
    differentiation: looseString.optional().default(""),
    scores: ScoresSchema.optional(),
  }),
);
export const ExecutiveSchema = z.preprocess(
  fromText(["name", "title"]),
  z.object({
    name: looseString,
    title: looseString.optional().default(""),
    relevance: looseString.optional().default(""),
  }),
);
export const ConfidenceSchema = z.object({
  level: LevelSchema,
  rationale: looseString.optional().default(""),
});

const objectList = <T extends z.ZodType>(item: T) =>
  z.preprocess((v) => (v == null ? [] : Array.isArray(v) ? v : [v]), z.array(item));

/** Source ids arrive as 1, "1", "[2]", "S3" or "source 4". Keep the digits; drop anything unusable. */
const sourceId = z.preprocess((v) => {
  const n =
    typeof v === "number" ? Math.round(v)
    : typeof v === "string" ? (v.match(/\d+/) ? Number(v.match(/\d+/)![0]) : NaN)
    : NaN;
  // Source numbers start at 1. A model that writes 0 or -1 has made a mistake about one citation, not about the
  // whole plan, so that citation is dropped instead of failing the entire reply.
  return Number.isFinite(n) && n > 0 ? n : undefined;
}, z.number().int().positive().optional());

const citationList = z.preprocess(
  (v) => (v == null ? [] : Array.isArray(v) ? v : [v]),
  z.array(sourceId).transform((a) => [...new Set(a.filter((n): n is number => typeof n === "number"))]),
);

/** What the synthesis model must return. All fields optional so section updates can return a subset. */
export const PlanDraftSchema = z
  .object({
    company_overview: looseString,
    financial_snapshot: looseString,
    market_revenue: looseString,
    competitors: objectList(CompetitorSchema),
    key_executives: objectList(ExecutiveSchema),
    strategic_priorities: looseStringList,
    pain_points: looseStringList,
    value_proposition: looseString,
    action_plan: looseStringList,
    fit_assessment: looseString,
    /** 0-10: how well the seller's product fits this account. */
    fit_score: score,
    contacts: looseStringList,
    discovery_questions: looseStringList,
    outreach_email: looseString,
    call_opener: looseString,
    objections: looseStringList,
    company_scores: ScoresSchema,
    confidence: z.record(z.string(), ConfidenceSchema),
    citations: z.record(z.string(), citationList),
    warnings: looseStringList,
  })
  .partial();
export type PlanDraft = z.infer<typeof PlanDraftSchema>;

export type Competitor = z.infer<typeof CompetitorSchema>;
export type Executive = z.infer<typeof ExecutiveSchema>;
export type Confidence = z.infer<typeof ConfidenceSchema>;

/** A model's yes/no answer. Models write true, "true", "yes" or "Yes."; anything else counts as no. */
export const SameCompanySchema = z.object({
  same: z.preprocess((v) => (typeof v === "string" ? /^\s*(true|yes|y)\b/i.test(v) : v === true), z.boolean()),
  reason: looseString.optional().default(""),
});

// ── Routing ─────────────────────────────────────────────────────────────────

export const INTENTS = ["NEW_COMPANY", "SECTION_UPDATE", "FOLLOWUP", "COMPARE", "OTHER"] as const;
export type Intent = (typeof INTENTS)[number];

export const RouteSchema = z.object({
  intent: z.enum(INTENTS),
  company: looseString.optional().default(""),
  goal: looseString.optional().default(""),
  section: looseString.optional().default(""),
  compare_with: looseString.optional().default(""),
});
export type RouteDecision = z.infer<typeof RouteSchema>;

export const CritiqueSchema = z.object({
  score: z.preprocess((v) => Number(v) || 0, z.number()),
  weak_sections: objectList(
    z.object({ section: looseString, issue: looseString }),
  ),
});
export type Critique = z.infer<typeof CritiqueSchema>;

// ── Plan ────────────────────────────────────────────────────────────────────

export type SourceKind = "filing" | "news" | "official" | "reference" | "other";

export interface Source {
  id: number;
  title: string;
  url: string;
  domain: string;
  kind: SourceKind;
}

/** Measured, not estimated: how the latest version of a plan was produced. */
export interface RunStats {
  /** "full": researched from scratch. "update": one section, or the outreach, rewritten. */
  kind: "full" | "update";
  /** Wall-clock time of the run, from routing to saving. */
  seconds: number;
  /** Web searches run (the planned queries plus the news search). */
  searches: number;
  /** Pages the agent opened and read. */
  pagesRead: number;
  /** Sources the plan cites or lists, after the run. */
  sources: number;
  at: string;
}

export interface AccountPlan extends PlanDraft {
  id: string;
  version: number;
  company: string;
  goal: string;
  ticker: string | null;
  isPublic: boolean;
  sources: Source[];
  updatedAt: string;
  models: Record<string, string>;
  /** What the run that produced this version measured. Absent on plans made before it was recorded. */
  stats?: RunStats;
  /** The seller profile the plan was written against ("Sift: fraud detection API"). Absent: written for the goal only. */
  tailoredTo?: string;
}

// ── Financial data & charts ─────────────────────────────────────────────────

export interface FinancialData {
  isPublic: boolean;
  ticker?: string;
  name?: string;
  /**
   * Distinguishing words in the listing's name that the company name did not have ("vtec", "berhad" for a
   * "Notion" search). Non-empty means the listing is not yet confirmed to be the same company.
   */
  matchExtras?: string[];
  /** The listing's own website, used to confirm it against the sites the research found. */
  website?: string;
  /** What the listing's business does, from its profile. Lets a model judge whether it is the company being researched. */
  description?: string;
  currency?: string;
  price?: number;
  marketCap?: number;
  revenueTTM?: number;
  revenueGrowth?: number;
  grossMargins?: number;
  employees?: number;
  sector?: string;
  industry?: string;
  location?: string;
  history: { date: string; close: number }[];
  annual: { year: string; revenue?: number; netIncome?: number }[];
}

export interface ChartBundle {
  priceHistory?: { ticker: string; currency: string; points: { date: string; close: number }[] };
  annual?: { currency: string; rows: { year: string; revenue?: number; netIncome?: number }[] };
  radar?: {
    dimensions: string[];
    series: { name: string; isTarget: boolean; values: number[] }[];
  };
  marketCaps?: { rows: { name: string; ticker: string; marketCap: number; isTarget: boolean }[] };
  confidence: {
    counts: Record<Level, number>;
    sections: { key: string; title: string; level: Level }[];
  };
  sourceMix: { kind: SourceKind; count: number }[];
  notes: string[];
}

export interface Comparison {
  companyA: string;
  companyB: string;
  summary: string;
  recommendation: string;
  dimensions: { name: string; a: string; b: string; winner: "A" | "B" | "TIE" }[];
  metrics: { label: string; a?: number; b?: number; unit?: string }[];
  radar?: ChartBundle["radar"];
  sources: Source[];
}

export const ComparisonDraftSchema = z.object({
  summary: looseString,
  recommendation: looseString,
  dimensions: objectList(
    z.object({
      name: looseString,
      a: looseString,
      b: looseString,
      winner: z.preprocess(
        (v) => (typeof v === "string" ? v.trim().toUpperCase() : v),
        z.enum(["A", "B", "TIE"]).catch("TIE"),
      ),
    }),
  ),
  scores_a: ScoresSchema.optional(),
  scores_b: ScoresSchema.optional(),
});

// ── Streaming events (server → browser) ─────────────────────────────────────

export type NodeId =
  | "route"
  | "plan_queries"
  | "search"
  | "scrape"
  | "financials"
  | "synthesize"
  | "critic"
  | "refine"
  | "visualize"
  | "finalize"
  | "agent"
  | "tools"
  | "compare"
  | "reply";

export type AgentEvent =
  | { type: "node"; node: NodeId; status: "start" | "end" | "error"; ms?: number; provider?: string; model?: string; detail?: string }
  | { type: "log"; node: NodeId; text: string }
  | { type: "token"; text: string }
  | { type: "reply"; text: string }
  /** A plan section that has just been written, sent while synthesis is still running. Not final: `plan` follows. */
  | { type: "partial"; company: string; goal: string; sources: Source[]; fields: Partial<PlanDraft> }
  /** The model provider failed mid-way and another is starting over: discard every partial field shown so far. */
  | { type: "partial_reset" }
  | { type: "plan"; plan: AccountPlan; charts: ChartBundle }
  | { type: "comparison"; comparison: Comparison }
  | { type: "error"; message: string }
  | { type: "done" };
