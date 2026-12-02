/** LangGraph nodes. Each node streams progress to the browser through `config.writer`. */
import { randomUUID } from "node:crypto";
import type { LangGraphRunnableConfig } from "@langchain/langgraph";
import { AIMessage, HumanMessage, SystemMessage, ToolMessage } from "@langchain/core/messages";
import {
  ComparisonDraftSchema,
  CritiqueSchema,
  OUTREACH_KEYS,
  isOutreachKey,
  PlanDraftSchema,
  RouteSchema,
  SameCompanySchema,
  SECTION_KEYS,
  SECTION_TITLES,
  type AccountPlan,
  type AgentEvent,
  type Comparison,
  type Critique,
  type NodeId,
  type PlanDraft,
  type SectionKey,
  type Source,
} from "@/lib/schemas";
import { z } from "zod";
import { callJson, callText, streamWithTools, type LLMMeta } from "@/lib/llm/providers";
import { webSearch, toSource, type SearchHit } from "@/lib/tools/search";
import { readPage, type PageDoc } from "@/lib/tools/scrape";
import { financialFacts, formatMoney, getFinancials } from "@/lib/tools/finance";
import { corroborateFinancials, evidenceFrom } from "@/lib/tools/listing";
import type { FinancialData } from "@/lib/schemas";
import { buildCharts } from "@/lib/charts/build";
import { getPlan, getProfile, savePlan } from "@/lib/db";
import { profileForPrompt, profileLabel } from "@/lib/profile";
import { extractIds, normalizeCitations } from "./citations";
import { UserFacingError } from "./errors";
import { DATA_RULE, sanitize } from "./sanitize";
import { makeTools } from "./tools";
import type { State } from "./state";

type Cfg = LangGraphRunnableConfig;
const emit = (cfg: Cfg, ev: AgentEvent) => cfg.writer?.(ev);
const today = () => new Date().toISOString().slice(0, 10);
const year = () => new Date().getFullYear();

// ── Tracing wrapper ─────────────────────────────────────────────────────────

interface Ctx {
  llm: (m: LLMMeta) => void;
  detail: (s: string) => void;
  log: (s: string) => void;
}

async function step<T>(cfg: Cfg, node: NodeId, fn: (c: Ctx) => Promise<T>): Promise<T> {
  const t0 = Date.now();
  let meta: LLMMeta | undefined;
  let detail: string | undefined;
  emit(cfg, { type: "node", node, status: "start" });
  try {
    const out = await fn({
      llm: (m) => (meta = m),
      detail: (s) => (detail = s),
      log: (text) => emit(cfg, { type: "log", node, text }),
    });
    emit(cfg, { type: "node", node, status: "end", ms: Date.now() - t0, provider: meta?.provider, model: meta?.model, detail });
    return out;
  } catch (err) {
    emit(cfg, {
      type: "node",
      node,
      status: "error",
      ms: Date.now() - t0,
      detail: err instanceof Error ? err.message.slice(0, 200) : String(err),
    });
    throw err;
  }
}

const label = (m: LLMMeta) => `${m.provider}/${m.model}`;

// ── Helpers ─────────────────────────────────────────────────────────────────

const SYNONYMS: [RegExp, SectionKey][] = [
  // Outreach sections first: "people to contact" must not fall through to key_executives, "objection" to pain_points.
  [/contact|who to (call|reach|email)|stakeholder|buying committee/i, "contacts"],
  [/discovery|question/i, "discovery_questions"],
  [/objection|pushback/i, "objections"],
  [/email|cold mail/i, "outreach_email"],
  [/opener|call script|cold call/i, "call_opener"],
  [/\bfit(?:\b|_)|qualif/i, "fit_assessment"],
  [/competitor|rival|alternative/i, "competitors"],
  [/exec|leader|ceo|cfo|cto|cio|management|people/i, "key_executives"],
  [/financ|revenue|valuation|funding|earning/i, "financial_snapshot"],
  [/tam|market size|market_revenue|market/i, "market_revenue"],
  [/priorit|strateg|roadmap/i, "strategic_priorities"],
  [/pain|challenge|problem|risk/i, "pain_points"],
  [/value|pitch|proposition/i, "value_proposition"],
  [/action|next step|plan of/i, "action_plan"],
  [/overview|about|summary|business/i, "company_overview"],
];

export function toSectionKey(raw: string): SectionKey | null {
  const s = (raw ?? "").trim().toLowerCase();
  if (!s) return null;
  const direct = SECTION_KEYS.find((k) => k === s.replace(/\s+/g, "_") || SECTION_TITLES[k].toLowerCase() === s);
  if (direct) return direct;
  return SYNONYMS.find(([re]) => re.test(s))?.[1] ?? null;
}

/** The section value that means "the whole outreach layer". */
export const OUTREACH = "outreach";
const OUTREACH_GROUP = /^(?:the\s+|my\s+)?(?:outreach|meeting prep|sales kit)(?:\s+(?:section|layer|kit|pack|tab))?(?:\s+for\s+(?:this|the)\s+(?:plan|account))?\.?$/i;

/** One section key, every outreach key for "outreach", or nothing. */
export function toSectionKeys(raw: string): SectionKey[] {
  const s = (raw ?? "").trim();
  if (!s) return [];
  if (s.toLowerCase() === OUTREACH || OUTREACH_GROUP.test(s)) return [...OUTREACH_KEYS];
  const k = toSectionKey(s);
  return k ? [k] : [];
}
const sectionsLabel = (keys: SectionKey[]) => (keys.length > 1 ? "Outreach" : keys[0] ? SECTION_TITLES[keys[0]] : "");

const SECTION_FACETS: Record<SectionKey, string> = {
  company_overview: "company overview business model products customers headquarters",
  financial_snapshot: `revenue valuation funding growth profitability ${year()}`,
  market_revenue: "market size TAM industry analysis forecast",
  competitors: "top competitors alternatives market share comparison",
  key_executives: "CEO CFO CTO leadership team executives hires",
  strategic_priorities: `strategy priorities roadmap announcements initiatives ${year()}`,
  pain_points: "challenges risks problems regulation pressure criticism",
  value_proposition: "customer needs buying criteria vendor selection",
  action_plan: "procurement partnerships vendor announcements decision makers",
  fit_assessment: "technology stack vendors initiatives budget",
  contacts: "VP head of director leadership hires appointed",
  discovery_questions: "initiatives challenges priorities interview",
  outreach_email: `news announcement launch expansion ${year()}`,
  call_opener: `latest news ${year()}`,
  objections: "current vendor partnership uses technology provider",
};

function heuristicRoute(input: string, plan: AccountPlan | null) {
  const text = input.trim();
  const cmp = text.match(/compare\s+(.+?)\s+(?:vs\.?|versus|and|with|to)\s+(.+)/i);
  if (cmp) return { intent: "COMPARE" as const, company: cmp[1].trim(), goal: "", section: "", compare_with: cmp[2].trim() };
  const update = text.match(/\b(update|refresh|regenerate|redo|rewrite|write)\b\s+(?:the\s+)?(.+)/i);
  if (update && plan && toSectionKeys(update[2]).length) {
    const keys = toSectionKeys(update[2]);
    return { intent: "SECTION_UPDATE" as const, company: plan.company, goal: plan.goal, section: keys.length > 1 ? OUTREACH : keys[0], compare_with: "" };
  }
  const target = extractCompany(text);
  if (target) return { intent: "NEW_COMPANY" as const, company: target, goal: "", section: "", compare_with: "" };
  if (/\?\s*$/.test(text) || /^(who|what|when|where|why|how|which|tell me)\b/i.test(text)) {
    return { intent: "FOLLOWUP" as const, company: plan?.company ?? "", goal: "", section: "", compare_with: "" };
  }
  return { intent: "OTHER" as const, company: "", goal: "", section: "", compare_with: "" };
}

/**
 * Pulls a company name out of "Research Acme, I'm pitching X" without a model. Used only when every LLM
 * provider is unavailable, so it favours predictable behaviour over cleverness.
 */
export function extractCompany(text: string): string | null {
  const m = text.match(/\b(?:research|analy[sz]e|profile|account plan (?:for|on)|plan (?:for|on)|look up|investigate)\b\s+(?:on\s+|for\s+|into\s+)?(.+)/i);
  if (!m) return null;
  // The name ends at the first separator or at words that start the seller's goal.
  let name = m[1].split(/\s*[,;:()\u2014\u2013]\s*|\s+-\s+|\.\s|\s+(?:and\s+)?(?:i\s*['\u2019]?\s*m|i\s+am|we\s*['\u2019]?\s*re|we\s+are|we|goal|to\s+sell|so\s+(?:that\s+)?i|because|since|for\s+(?:me|us|my|our|a|an|the)\b|please\b|thanks?\b|as\s+(?:a|an)\b|pitching|selling)\b/i)[0];
  name = name.replace(/[.!?]+$/, "").replace(/^(?:the\s+company\s+|company\s+)/i, "").trim();
  if (name.length < 2 || name.length > 60 || name.split(/\s+/).length > 5) return null;
  // Keep the user's own capitalisation (IBM, iRobot); only title-case a name typed entirely in lowercase.
  return name === name.toLowerCase() ? name.replace(/\b([a-z])/g, (c) => c.toUpperCase()) : name;}
function recentConversation(state: State, n = 4): string {
  return state.messages
    .slice(-n)
    .map((m) => `${m.getType() === "human" ? "User" : "Assistant"}: ${sanitize(String(m.content), 300)}`)
    .join("\n");
}

function sourceBlock(hits: SearchHit[], pages: PageDoc[], limitChars = 2200): string {
  const byUrl = new Map(pages.map((p) => [p.url.replace(/\/$/, ""), p]));
  return hits
    .map((h, i) => {
      const page = byUrl.get(h.url.replace(/\/$/, "")) ?? pages.find((p) => p.url.startsWith(h.url.split("?")[0]));
      const body = page ? `${sanitize(h.snippet, 300)}\nPAGE EXCERPT: ${sanitize(page.text, limitChars)}` : sanitize(h.snippet, 300);
      return `<source id="${i + 1}" url="${sanitize(h.url, 300)}">\n${sanitize(h.title, 200)}${h.date ? ` (${h.date})` : ""}\n${body}\n</source>`;
    })
    .join("\n");
}

// ── 1. Route ────────────────────────────────────────────────────────────────

/**
 * Set only by the scheduler (lib/refresh.ts), never from a request: the plan to re-research in place.
 * The chat route builds its own run config, so a visitor cannot supply these.
 */
function refreshTarget(cfg: Cfg): { planId: string; company: string; goal: string } | null {
  const c = cfg.configurable ?? {};
  return typeof c.refresh_of === "string" && c.refresh_of
    ? { planId: c.refresh_of, company: String(c.refresh_company ?? ""), goal: String(c.refresh_goal ?? "") }
    : null;
}

/** The owner's seller profile. A database hiccup must not stop the research, so it degrades to "no profile". */
async function loadSeller(cfg: Cfg, log: (t: string) => void) {
  const owner = String(cfg.configurable?.owner_id ?? "");
  if (!owner) return null;
  try {
    return await getProfile(owner);
  } catch (err) {
    log(`Could not load your product profile (${err instanceof Error ? err.message.slice(0, 80) : "error"}); writing a general plan.`);
    return null;
  }
}

/** The Outreach tab's button: unambiguous, so it skips the router model. */
const WRITE_OUTREACH = /^\s*(?:write|update|refresh|regenerate|rewrite)\s+(?:the\s+)?outreach(?:\s+for\s+this\s+(?:plan|account))?\.?\s*$/i;

export async function routeNode(state: State, cfg: Cfg) {
  return step(cfg, "route", async (c) => {
    const plan = state.plan ?? null;
    const input = state.userInput;
    const startedAt = Date.now();
    const seller = await loadSeller(cfg, c.log);

    // A scheduled refresh already knows what to do, so it skips the model call and cannot be misrouted.
    const refresh = refreshTarget(cfg);
    if (refresh?.company) {
      const goal = refresh.goal || "General account research";
      c.detail(`REFRESH · ${refresh.company}`);
      return {
        routing: { intent: "NEW_COMPANY" as const, company: refresh.company, goal, section: "", compare_with: "" },
        company: refresh.company,
        goal,
        section: "",
        models: state.models ?? {},
        seller,
        startedAt,
      };
    }
    if (plan && WRITE_OUTREACH.test(input)) {
      c.detail(`SECTION_UPDATE · ${plan.company} · outreach`);
      return {
        routing: { intent: "SECTION_UPDATE" as const, company: plan.company, goal: plan.goal, section: OUTREACH, compare_with: "" },
        company: plan.company,
        goal: plan.goal,
        section: OUTREACH,
        models: state.models ?? {},
        seller,
        startedAt,
      };
    }
    let decision;
    let routeMeta: LLMMeta | undefined;
    try {
      const { data, meta } = await callJson({
        role: "fast",
        schema: RouteSchema,
        maxTokens: 600,
        temperature: 0,
        system: `You are the intent router for an enterprise sales research assistant. ${DATA_RULE}
Classify the user's message into exactly one intent and extract fields.

INTENTS
- NEW_COMPANY: the user wants an account plan for a company (or a new goal for the current company). Extract "company" and "goal" (their sales objective, else "General account research"). If they only change the goal, keep the current company.
- SECTION_UPDATE: they want one section of the CURRENT plan refreshed. "section" must be one of: ${SECTION_KEYS.join(", ")}, or "${OUTREACH}" for every outreach section at once (fit, contacts, questions, email, call opener, objections).
- FOLLOWUP: a question that needs an answer (about the current company, its people, news, numbers, or any named company). Put the company in "company" if named.
- COMPARE: compare two companies. Extract "company" and "compare_with".
- OTHER: greetings, thanks, questions about what you can do, export requests, anything else.

Return ONLY JSON: {"intent": "...", "company": "", "goal": "", "section": "", "compare_with": ""}`,
        user: `Current plan company: ${plan ? plan.company : "none"}
Recent conversation:
${recentConversation(state) || "(none)"}

<user_input>
${sanitize(input, 1500)}
</user_input>`,
      });
      c.llm(meta);
      routeMeta = meta;
      decision = data;
    } catch {
      decision = heuristicRoute(input, plan);
      c.log("LLM routing unavailable; used rule-based routing.");
    }

    // Guard rails.
    let { intent, company, goal } = decision;
    const sectionKeys = toSectionKeys(decision.section);
    const sectionValue = sectionKeys.length > 1 ? OUTREACH : (sectionKeys[0] ?? "");
    if (intent === "SECTION_UPDATE" && (!plan || !sectionKeys.length)) intent = plan ? "FOLLOWUP" : "OTHER";
    if (intent === "NEW_COMPANY" && !company && plan) company = plan.company;
    if (intent === "NEW_COMPANY" && !company) intent = "OTHER";
    if (intent === "COMPARE" && (!company || !decision.compare_with)) intent = "OTHER";
    if (intent === "SECTION_UPDATE" && plan) {
      company = plan.company;
      goal = goal || plan.goal;
    }
    goal = goal?.trim() || plan?.goal || "General account research";

    c.detail(`${intent}${company ? ` · ${company}` : ""}${sectionValue && intent === "SECTION_UPDATE" ? ` · ${sectionValue}` : ""}`);
    return {
      routing: { ...decision, intent, company, goal },
      company,
      goal,
      section: intent === "SECTION_UPDATE" ? sectionValue : "",
      models: llmModels(state, "fast", routeMeta),
      seller,
      startedAt,
    };
  });
}

function llmModels(state: State, role: "fast" | "deep", meta: LLMMeta | undefined) {
  const m = { ...(state.models ?? {}) };
  if (meta) m[role] = label(meta);
  return m;
}

export function afterRoute(state: State): "plan_queries" | "agent" | "compare" | "reply" {
  switch (state.routing?.intent) {
    case "NEW_COMPANY":
    case "SECTION_UPDATE":
      return "plan_queries";
    case "FOLLOWUP":
      return "agent";
    case "COMPARE":
      return "compare";
    default:
      return "reply";
  }
}

// ── 2. Plan queries ─────────────────────────────────────────────────────────

export async function planQueriesNode(state: State, cfg: Cfg) {
  return step(cfg, "plan_queries", async (c) => {
    const { company, goal, section } = state;
    const keys = toSectionKeys(section);
    const key = keys.length === 1 ? keys[0] : null;
    // Signs that the account already buys from one of the seller's competitors: the most useful fact for outreach.
    const rivals = (state.seller?.competitors ?? []).slice(0, 3);
    const incumbentQuery = rivals.length ? `${company} ${rivals.map((r) => `"${r}"`).join(" OR ")}` : null;
    if (keys.length > 1) {
      const outreachQueries = [
        // The search step adds a news query of its own.
        `${company} VP head of director appointed ${year()}`,
        `${company} challenges priorities initiatives ${year()}`,
        ...(incumbentQuery ? [incumbentQuery] : [`${company} technology vendors partners`]),
      ];
      c.detail(`${outreachQueries.length} outreach queries`);
      return { queries: outreachQueries };
    }
    const deterministic = key
      ? [
          `${company} ${SECTION_FACETS[key]}`,
          `${company} ${SECTION_FACETS[key]} analysis`,
          `${company} ${key === "competitors" ? "vs competitors market share" : "latest news " + year()}`,
        ]
      : [
          `${company} company overview business model products customers`,
          `${company} revenue valuation funding growth ${year()}`,
          `${company} top competitors market share`,
          `${company} CEO CFO CTO leadership team`,
          `${company} strategy priorities challenges ${year()}`,
          `${company} ${goal.slice(0, 80)}`,
          ...(incumbentQuery ? [incumbentQuery] : []),
        ];
    if (key) {
      c.detail(`${deterministic.length} targeted queries`);
      return { queries: deterministic };
    }
    try {
      const { data, meta } = await callJson({
        role: "fast",
        maxTokens: 700,
        temperature: 0.2,
        schema: z.object({ queries: z.array(z.string()).min(3).max(8) }),
        system: `You plan web research for an enterprise sales account plan. ${DATA_RULE}
Write 6 distinct, specific Google queries (max 12 words each) covering: business overview, financials/funding, competitors, leadership, strategy and challenges, and one query linking the company to what the seller sells. Today is ${today()}; prefer ${year()} information. Return ONLY JSON: {"queries": ["..."]}`,
        user: `Company: ${sanitize(company, 100)}\n<user_input>\nSeller goal: ${sanitize(goal, 300)}\n</user_input>${state.seller ? `\n<seller_profile>\n${sanitize(profileForPrompt(state.seller), 1200)}\n</seller_profile>` : ""}`,
      });
      c.llm(meta);
      // The incumbent check is added by hand: a model asked for 6 queries does not reliably think of it.
      const planned = [...data.queries.slice(0, 6).map((q) => sanitize(q, 160)), ...(incumbentQuery ? [incumbentQuery] : [])];
      c.detail(`${planned.length} queries`);
      return { queries: planned, models: llmModels(state, "fast", meta) };
    } catch {
      c.detail("6 template queries");
      return { queries: deterministic };
    }
  });
}

// ── 3a. Search (parallel with financials) ───────────────────────────────────

export async function searchNode(state: State, cfg: Cfg) {
  return step(cfg, "search", async (c) => {
    const queries = state.queries ?? [];
    const jobs = [
      ...queries.map((q) => webSearch(q)),
      webSearch(`${state.company} news ${year()}`, { news: true }),
    ];
    const results = await Promise.all(jobs);
    const providers = [...new Set(results.map((r) => r.provider).filter((p) => p !== "none"))];
    const errors = results.filter((r) => r.error).map((r) => r.error);

    // Interleave results across queries, max 2 per domain, dedupe by URL.
    const seen = new Set<string>();
    const perDomain = new Map<string, number>();
    const hits: SearchHit[] = [];
    const maxLen = Math.max(0, ...results.map((r) => r.hits.length));
    for (let i = 0; i < maxLen && hits.length < 12; i++) {
      for (const r of results) {
        const h = r.hits[i];
        if (!h) continue;
        const key = h.url.split("#")[0].replace(/\/$/, "");
        let domain = "";
        try {
          domain = new URL(h.url).hostname.replace(/^www\./, "");
        } catch {
          continue;
        }
        if (seen.has(key) || (perDomain.get(domain) ?? 0) >= 2) continue;
        seen.add(key);
        perDomain.set(domain, (perDomain.get(domain) ?? 0) + 1);
        hits.push(h);
        if (hits.length >= 12) break;
      }
    }
    c.detail(`${hits.length} sources via ${providers.join(", ") || "no provider"}`);
    if (!hits.length) c.log(`Search returned nothing. ${errors[0] ?? ""}`);
    return { hits };
  });
}

// ── 3b. Financials (parallel with search) ───────────────────────────────────

export async function financialsNode(state: State, cfg: Cfg) {
  return step(cfg, "financials", async (c) => {
    try {
      const fin = await getFinancials(state.company);
      c.detail(fin.isPublic ? `${fin.ticker} · ${formatMoney(fin.marketCap, fin.currency)} market cap` : "private / not listed");
      return { fin };
    } catch {
      c.detail("market data unavailable");
      return { fin: { isPublic: false, history: [], annual: [] } };
    }
  });
}

// ── 4. Scrape top pages ─────────────────────────────────────────────────────

/** Search-extracted text shorter than this is a snippet, not a page, so the page is fetched as before. */
const MIN_PREFETCHED_CHARS = 800;
const SKIP_DOMAINS = /(linkedin|youtube|facebook|instagram|twitter|x\.com|tiktok|reddit|pinterest|quora)\./i;

export async function scrapeNode(state: State, cfg: Cfg) {
  return step(cfg, "scrape", async (c) => {
    const targets = (state.hits ?? []).filter((h) => !SKIP_DOMAINS.test(h.url) && !/\.pdf($|\?)/i.test(h.url)).slice(0, 4);
    const pages: PageDoc[] = [];
    // A search provider that already extracted the page text (Exa does) saves a network round trip and a failure mode.
    const pending: typeof targets = [];
    for (const h of targets) {
      if (h.text && h.text.length >= MIN_PREFETCHED_CHARS) pages.push({ url: h.url, title: h.title, text: h.text.slice(0, 5000) });
      else pending.push(h);
    }
    const reused = pages.length;
    const settled = await Promise.allSettled(pending.map((h) => readPage(h.url, 5000)));
    settled.forEach((r, i) => {
      if (r.status === "fulfilled") pages.push(r.value);
      else c.log(`Skipped ${new URL(pending[i].url).hostname}: ${r.reason instanceof Error ? r.reason.message : "failed"}`);
    });
    c.detail(`${pages.length}/${targets.length} pages${reused ? ` (${reused} from search results)` : " read"}`);
    return { pages };
  });
}

// ── 5. Synthesize ───────────────────────────────────────────────────────────

const planShape = (isPublic: boolean) => `{
  "company_overview": "3-5 sentences: what the company does, scale, HQ, business model",
  "financial_snapshot": "${isPublic ? "ONE sentence on the trend. Verified figures are inserted automatically, so do not repeat them" : "key figures and trend; mark every estimate (estimated)"}",
  "market_revenue": "market size / TAM with a number and year, and the growth rate if known",
  "competitors": [{"name": "", "differentiation": "how they differ from the target", "scores": {"market_presence": 0, "product_breadth": 0, "enterprise_fit": 0, "innovation": 0, "pricing_power": 0}}],
  "key_executives": [{"name": "", "title": "", "relevance": "why they matter for the seller's goal"}],
  "strategic_priorities": ["3-5 items"],
  "pain_points": ["3-5 items, each tied to the seller's goal and to evidence"],
  "value_proposition": "2-3 sentences tailored to the goal",
  "action_plan": ["4-6 concrete steps naming roles and timing"],
  "fit_assessment": "2-3 sentences: how well what the seller sells fits this account right now, and the main reason",
  "fit_score": 0,
  "contacts": ["3-5 items, each: role to contact (and the person's name only if the evidence says they hold it) - why them - the angle to use"],
  "discovery_questions": ["4-6 open questions for the first call, each tied to a priority or pain point found in the evidence"],
  "outreach_email": "Subject: <subject line>\\n\\n<body, at most 120 words, opening with one specific fact about the account with its citation, no placeholders except [First name]>",
  "call_opener": "2-3 sentences to open a cold call, anchored on one cited fact",
  "objections": ["3-4 items, each: likely objection - how to answer it (name the incumbent vendor when the evidence shows one)"],
  "company_scores": {"market_presence": 0, "product_breadth": 0, "enterprise_fit": 0, "innovation": 0, "pricing_power": 0},
  "confidence": {"<section_key>": {"level": "HIGH|MEDIUM|LOW", "rationale": "one sentence"}},
  "citations": {"<section_key>": [1, 2]},
  "warnings": ["data-quality caveats, e.g. private company, conflicting figures, stale sources"]
}`;

const nonEmpty = (v: unknown) => (Array.isArray(v) ? v.length > 0 : typeof v === "string" ? v.trim().length > 0 : !!v);

async function runSynthesis(
  state: State,
  opts: { only?: SectionKey[]; feedback?: string; onField?: (key: string, value: unknown) => void; onReset?: () => void },
): Promise<{ data: PlanDraft; meta: LLMMeta }> {
  const only = opts.only?.length ? opts.only : null;
  const fin = state.fin;
  const facts = fin ? financialFacts(fin) : "No market data.";
  // The current plan, for context in a section update. Its [n] markers are removed: they number the plan's sources,
  // not the evidence below, and a copied [2] would point at the wrong page. The outreach needs the whole plan.
  const existing = state.plan && only ? JSON.stringify(compactPlan(state.plan)).replace(/\s?\[\d{1,3}\]/g, "").slice(0, only.some(isOutreachKey) ? 12000 : 5000) : "";

  const schema = only
    ? PlanDraftSchema.refine((d) => only.every((k) => nonEmpty(d[k])), { message: `Missing requested sections: ${only.join(", ")}` })
    : PlanDraftSchema.refine((d) => nonEmpty(d.company_overview) && nonEmpty(d.competitors) && nonEmpty(d.action_plan), {
        message: "Plan must include company_overview, competitors and action_plan",
      });

  const scope = only
    ? `Return ONLY these keys: ${[...only, ...(only.includes("competitors") ? ["company_scores"] : []), ...(only.includes("fit_assessment") ? ["fit_score"] : []), "confidence", "citations", "warnings"].join(", ")}. Keep everything else out of the JSON.`
    : "Return every key.";
  const seller = state.seller ? sanitize(profileForPrompt(state.seller), 2500) : "";

  return callJson({
    role: "deep",
    schema,
    onField: opts.onField,
    onReset: opts.onReset,
    // The outreach sections roughly double a full reply.
    maxTokens: only ? 3500 : 9000,
    temperature: 0.2,
    system: `You are a senior enterprise sales analyst building an account plan. Today is ${today()}. ${DATA_RULE}

Rules
- Use ONLY the evidence provided. If something is unknown say so; never invent names, numbers, or quotes. Mark estimates "(estimated)".
- Every claim should be traceable to a source id. List the source ids you used per section in "citations".
- key_executives: only people the evidence explicitly says work at the target company. Never borrow a person from another company mentioned in a source.
- Be specific: real figures, named people, named products. No filler like "leading provider of innovative solutions".
- Scores are 0-10 relative analyst estimates for the 5 dimensions; competitors are compared with the target company.
- confidence: HIGH only when two or more independent sources agree or the data is verified market data; MEDIUM for a single credible source; LOW when inferred.

Outreach sections (fit_assessment, fit_score, contacts, discovery_questions, outreach_email, call_opener, objections)
- They are for the seller described in <seller_profile>${seller ? "" : " (none given: use the seller goal instead)"}. Connect what the seller sells to this account's priorities and pain points.
- Claims about the SELLER's product (features, compliance, integrations, speed of deployment, prices, results) may only repeat what the profile says. When the profile does not cover an objection, answer it with a question for the buyer instead of a claim.
- Every factual hook about the account must cite a source id like [3]. Do not invent news, people, numbers or customer results. Use the customer proof only as written in the profile; if there is none, use no proof.
- contacts: name a person only if the evidence says they hold that role at the target company; otherwise give the role alone.
- fit_score: 0-10. 8+ only with clear evidence of the need; 3 or less when the evidence points to a poor fit. Say so plainly in fit_assessment when the fit is weak.
- objections: when the evidence shows the account already uses one of the seller's competitors, the first objection is "we already use <vendor>".
- Plain, specific language a seller could send as is. No hype words. The email ends after its last sentence: no sign-off and no signature, which the seller adds.
- ${scope}

JSON shape:
${planShape(!!fin?.isPublic)}

Return ONLY the JSON object.`,
    user: `Target company: ${sanitize(state.company, 100)}
Seller goal: ${sanitize(state.goal, 300)}
${seller ? `\n<seller_profile>\n${seller}\n</seller_profile>\n` : ""}${existing ? `\n<plan>\n${existing}\n</plan>\n` : ""}${opts.feedback ? `\n<critique>\nFix these problems:\n${sanitize(opts.feedback, 1200)}\n</critique>\n` : ""}
<financial_facts>
${facts}
</financial_facts>

<evidence>
${sourceBlock(state.hits ?? [], state.pages ?? [])}
</evidence>`,
  });
}

/**
 * True when the draft is essentially an admission that the target could not be identified: most sections are
 * low confidence AND the overview or a warning says there is no reliable information or that it is fictional.
 */
export function looksUnidentified(d: PlanDraft): boolean {
  const levels = Object.entries(d.confidence ?? {}).filter(([k]) => (SECTION_KEYS as readonly string[]).includes(k)).map(([, v]) => v.level);
  if (levels.length < 4) return false;
  const lowShare = levels.filter((l) => l === "LOW").length / levels.length;
  const admits = /\b(fictional|fictitious|no (?:reliable|credible|verifiable|public|usable) (?:public )?(?:information|data|sources?)|(?:could not|couldn.t|cannot|can.t|unable to)(?: be)? (?:identif(?:y|ied)|verif(?:y|ied)|find(?: any)?|locate|determine who)|not (?:a )?real (?:company|enterprise))\b/i;
  const said = [d.company_overview ?? "", ...(d.warnings ?? [])].some((s) => admits.test(s));
  return lowShare >= 0.5 && said;
}

/**
 * Returns the name of a different company when the overview leads with one that does not match the request
 * ("Acme Corp" requested, overview begins "Acme United Corporation ..."). Returns null when the names agree
 * or when the first sentence does not clearly start with a company name.
 */
export function mismatchedCompany(requested: string, overview: string): string | null {
  const norm = (s: string) => s.toLowerCase().replace(/[^a-z0-9 ]+/g, " ").split(/\s+/).filter((w) => w && !["inc", "corp", "corporation", "co", "company", "ltd", "llc", "plc", "group", "the"].includes(w));
  const asked = norm(requested);
  if (!asked.length) return null;
  const lead = overview.trim().match(/^((?:[A-Z][\w&.\-]*(?:\s+|$)){1,6}?)(?:\(|,|\s(?:is|was|are|provides|builds|develops|operates|sells|makes|designs|offers|manufactures|has|creates|delivers|runs)\b)/);
  if (!lead) return null;
  const named = norm(lead[1]);
  if (!named.length) return null;
  const covers = asked.every((w) => named.includes(w)); // every requested word appears in the name
  const extra = named.filter((w) => !asked.includes(w));
  // Same name, or a pure abbreviation/pronoun lead ("It", "The firm"), is fine. A different name with extra words is not.
  return covers && extra.length === 0 ? null : covers && extra.length > 0 ? lead[1].trim() : named.some((w) => asked.includes(w)) ? lead[1].trim() : null;
}

/**
 * Live view of a plan being written. Each field the model finishes is validated with the same schema as the final
 * plan, has its citations normalised, and is sent to the browser right away. Nothing here is saved: the finished
 * plan replaces it. A field that does not validate is skipped, because the final parse may still repair it.
 */
export function makePartialEmitter(state: State, send: (ev: AgentEvent) => void) {
  const hits = state.hits ?? [];
  const sources = hits.map((h, i) => toSource(h, i + 1, state.company));
  const shown = new Set<string>(SECTION_KEYS);
  shown.add("confidence");
  const cite = (text: string) => normalizeCitations(text, (n) => (n >= 1 && n <= hits.length ? n : null));
  const citeValue = (v: unknown): unknown =>
    typeof v === "string" ? cite(v) : Array.isArray(v) ? v.map(citeValue) : v && typeof v === "object" ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, citeValue(x)])) : v;
  const verified = verifiedSummary(state);

  return {
    onField(key: string, value: unknown) {
      if (!shown.has(key)) return;
      const parsed = PlanDraftSchema.safeParse({ [key]: value });
      if (!parsed.success) return;
      let cleaned = citeValue((parsed.data as Record<string, unknown>)[key]);
      if (!nonEmpty(cleaned)) return;
      if (key === "financial_snapshot" && verified && typeof cleaned === "string") cleaned = `${verified}\n${cleaned}`;
      if (key === "confidence") {
        cleaned = Object.fromEntries(Object.entries(cleaned as Record<string, unknown>).filter(([k]) => (SECTION_KEYS as readonly string[]).includes(k)));
      }
      send({ type: "partial", company: state.company, goal: state.goal, sources, fields: { [key]: cleaned } as Partial<PlanDraft> });
    },
    onReset() {
      send({ type: "partial_reset" });
    },
  };
}

/** Only hostnames are echoed back (parsed from URLs), never page text, so nothing untrusted reaches the UI. */
function insufficientEvidenceMessage(state: State): string {
  const domains = [...new Set((state.hits ?? []).map((h) => { try { return new URL(h.url).hostname.replace(/^www\./, ""); } catch { return ""; } }).filter(Boolean))].slice(0, 4);
  const found = domains.length ? ` The search mostly returned ${domains.join(", ")}.` : " The search returned no results.";
  return `I could not find enough reliable information about "${state.company.slice(0, 80)}" to build an account plan.${found} The name may be unknown, ambiguous or fictional. Try the full company name, add its website (for example "acme.com"), or say what it does.`;
}

function compactPlan(plan: AccountPlan) {
  // Bookkeeping the model has no use for (and must not copy into its reply).
  const { id: _i, sources: _s, models: _m, version: _v, updatedAt: _u, stats: _st, ...rest } = plan;
  void _i; void _s; void _m; void _v; void _u; void _st;
  return rest;
}

function verifiedSummary(state: State): string {
  const f = state.fin;
  if (!f?.isPublic) return "";
  const bits = [
    f.revenueTTM !== undefined && `Revenue (TTM): ${formatMoney(f.revenueTTM, f.currency)}`,
    f.marketCap !== undefined && `Market cap: ${formatMoney(f.marketCap, f.currency)}`,
    f.revenueGrowth !== undefined && `YoY growth: ${(f.revenueGrowth * 100).toFixed(1)}%`,
    f.grossMargins !== undefined && `Gross margin: ${(f.grossMargins * 100).toFixed(1)}%`,
    f.employees !== undefined && `Employees: ${f.employees.toLocaleString("en-US")}`,
  ].filter(Boolean);
  return bits.length ? `${bits.join("  |  ")}  (${f.ticker})` : "";
}

function assemble(state: State, draft: PlanDraft, only: SectionKey[] | null): AccountPlan {
  const base = only && state.plan ? state.plan : null;
  const fin = state.fin;
  const sources: Source[] = base && only && !(state.hits?.length)
    ? base.sources
    : (state.hits ?? []).map((h, i) => toSource(h, i + 1, state.company));

  const merged = {
    ...(base ? compactPlan(base) : {}),
    id: base?.id ?? randomUUID(),
    version: (base?.version ?? 0) + 1,
    company: base?.company ?? state.company,
    goal: state.goal || base?.goal || "General account research",
    ticker: fin?.isPublic ? (fin.ticker ?? null) : (base?.ticker ?? null),
    isPublic: fin?.isPublic ?? base?.isPublic ?? false,
    sources: only ? mergeSources(base?.sources ?? [], sources) : sources,
    updatedAt: new Date().toISOString(),
    models: state.models ?? {},
  } as AccountPlan;

  // The model cites the evidence numbers it was shown (1..n, in search-hit order). In a section update the
  // merged plan keeps older sources under their old ids, so translate by URL before anything is saved.
  const finalByUrl = new Map(merged.sources.map((s) => [s.url, s.id]));
  const evidenceToFinal = (n: number): number | null => {
    const hit = state.hits?.[n - 1];
    return hit ? (finalByUrl.get(hit.url) ?? null) : null;
  };
  const cite = (text: string) => normalizeCitations(text, evidenceToFinal);
  const citeValue = (v: unknown): unknown =>
    typeof v === "string" ? cite(v) : Array.isArray(v) ? v.map(citeValue) : v && typeof v === "object" ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, citeValue(x)])) : v;

  const keys = only ?? [...SECTION_KEYS];
  for (const k of keys) {
    const v = citeValue(draft[k]);
    if (nonEmpty(v)) (merged as unknown as Record<string, unknown>)[k] = v;
  }
  if (draft.company_scores && (!only || only.includes("competitors"))) merged.company_scores = draft.company_scores;
  if (typeof draft.fit_score === "number" && (!only || only.includes("fit_assessment"))) merged.fit_score = draft.fit_score;
  if (merged.outreach_email) merged.outreach_email = stripSignature(merged.outreach_email);
  // Record which profile the outreach was written for. A section update outside the outreach keeps the old label.
  if (!only || only.some(isOutreachKey)) {
    if (state.seller) merged.tailoredTo = profileLabel(state.seller);
    else delete merged.tailoredTo;
  }
  const validKeys = new Set<string>(SECTION_KEYS);
  const onlyValid = <T,>(rec: Record<string, T> | undefined) =>
    Object.fromEntries(Object.entries(rec ?? {}).filter(([k]) => validKeys.has(k))) as Record<string, T>;
  // Rationales and warnings also quote evidence numbers, so they get the same translation as the sections.
  const citedConfidence = Object.fromEntries(
    Object.entries(onlyValid(draft.confidence)).map(([k, v]) => [k, { ...v, rationale: cite(v.rationale ?? "") }]),
  ) as typeof draft.confidence & object;
  merged.confidence = { ...(base?.confidence ?? {}), ...citedConfidence };
  const translated = Object.fromEntries(
    Object.entries(onlyValid(draft.citations)).map(([k, ids]) => [k, [...new Set(ids.map(evidenceToFinal).filter((n): n is number => n !== null))]]),
  );
  merged.citations = { ...(base?.citations ?? {}), ...translated };
  for (const k of keys) {
    const inText = extractIds(JSON.stringify(merged[k] ?? ""));
    const all = [...new Set([...(merged.citations[k] ?? []), ...inText])].filter((id) => merged.sources.some((s) => s.id === id)).sort((a, b) => a - b);
    if (all.length) merged.citations[k] = all;
    else delete merged.citations[k];
  }
  merged.warnings = dedupeWarnings([...(only ? (base?.warnings ?? []) : []), ...(draft.warnings ?? []).map(cite)]);

  // Verified numbers beat model prose.
  const verified = verifiedSummary(state);
  if (verified && (!only || only.includes("financial_snapshot"))) {
    const prose = cite((draft.financial_snapshot ?? "").trim());
    merged.financial_snapshot = prose && !prose.includes(verified) ? `${verified}\n${prose}` : verified;
    merged.confidence.financial_snapshot = { level: "HIGH", rationale: "Verified market data from Yahoo Finance." };
  } else if (!fin?.isPublic) {
    const c = merged.confidence.financial_snapshot;
    if (c?.level === "HIGH") merged.confidence.financial_snapshot = { level: "MEDIUM", rationale: c.rationale };
    if (!only && !merged.warnings.some((w) => /private|not listed|estimate/i.test(w))) {
      merged.warnings.push(`${merged.company} appears to be privately held, so financial figures are estimates from secondary sources.`);
    }
  }
  return merged;
}

/**
 * Removes a sign-off the model added anyway ("Best,\n[Your Name]"): placeholders other than [First name] would be sent
 * as is, and the seller's mail client adds their own signature.
 */
export function stripSignature(email: string): string {
  const lines = email.replace(/\s+$/, "").split("\n");
  // A line made only of bracketed placeholders ("[Your name], [Title]"), other than the [First name] greeting.
  const isPlaceholder = (l: string) => /^\s*(?:\[[^\]\n]{1,40}\][\s,|\u00b7-]*)+$/.test(l) && !/first name/i.test(l);
  const signOff = /^\s*(best|best regards|regards|kind regards|thanks|thank you|cheers|sincerely|warm regards)[,.!]?\s*$/i;
  while (lines.length && (isPlaceholder(lines.at(-1)!) || lines.at(-1)!.trim() === "")) lines.pop();
  if (lines.length && signOff.test(lines.at(-1)!)) lines.pop();
  while (lines.length && lines.at(-1)!.trim() === "") lines.pop();
  return lines.join("\n");
}

/** Drops warnings that say nearly the same thing as an earlier one (models re-word them between passes). */
function dedupeWarnings(list: string[]): string[] {
  const words = (s: string) => new Set(s.toLowerCase().replace(/[^a-z0-9 ]+/g, " ").split(/\s+/).filter((w) => w.length > 3));
  const kept: { text: string; w: Set<string> }[] = [];
  for (const text of list.map((s) => s.trim()).filter(Boolean)) {
    const w = words(text);
    const dup = kept.some((k) => {
      const inter = [...w].filter((x) => k.w.has(x)).length;
      return inter / Math.max(1, Math.min(w.size, k.w.size)) >= 0.6;
    });
    if (!dup) kept.push({ text, w });
  }
  return kept.map((k) => k.text);
}

function mergeSources(old: Source[], fresh: Source[]): Source[] {
  const byUrl = new Map(old.map((s) => [s.url, s]));
  let next = Math.max(0, ...old.map((s) => s.id)) + 1;
  for (const s of fresh) if (!byUrl.has(s.url)) byUrl.set(s.url, { ...s, id: next++ });
  return [...byUrl.values()];
}

export async function synthesizeNode(state: State, cfg: Cfg) {
  return step(cfg, "synthesize", async (c) => {
    const updating = toSectionKeys(state.section);
    const only = updating.length ? updating : null;
    // Market data was looked up by name, in parallel with the search. Now that the research is in, check the listing
    // really is this company; otherwise a namesake's revenue would be shown as verified.
    const fin = await checkListing(state.company, state.fin, state.hits ?? [], state.pages ?? [], c.log);
    state = { ...state, fin };

    const refresh = refreshTarget(cfg);
    // Never replace researched content with text written from model memory alone.
    if (refresh && !(state.hits?.length)) {
      throw new UserFacingError(`No web sources were found for ${state.company}, so the existing plan was kept as it is.`);
    }
    if (only && state.plan && !(state.hits?.length)) {
      throw new UserFacingError(`The search found no sources just now, so "${sectionsLabel(only)}" was not rewritten and the plan is unchanged. Try again in a minute.`);
    }
    if (!(state.hits?.length)) c.log("No web sources were found. The plan will rely on model knowledge and be marked low confidence.");
    let result: Awaited<ReturnType<typeof runSynthesis>>;
    try {
      // Only the first full plan streams. A section update or refine pass replaces text already on screen,
      // and fields flickering in over the current plan would be more confusing than helpful.
      const live = only ? null : makePartialEmitter(state, (ev) => emit(cfg, ev));
      result = await runSynthesis(state, { only: only ?? undefined, onField: live?.onField, onReset: live?.onReset });
    } catch (err) {
      // The model answered but had nothing real to put in the required sections. That is a research
      // outcome (unknown, fictional or ambiguous company), not a provider outage, so say so plainly.
      if (!only && err instanceof Error && /Plan must include/.test(err.message)) {
        throw new UserFacingError(insufficientEvidenceMessage(state));
      }
      throw err;
    }
    const { data, meta } = result;
    c.llm(meta);
    // The model itself says it could not identify the company (fictional, ambiguous, or nothing found).
    // Delivering a plan that opens with "this company does not exist" as a success would mislead.
    if (!only && looksUnidentified(data)) throw new UserFacingError(insufficientEvidenceMessage(state));
    const plan = assemble({ ...state, models: llmModels(state, "deep", meta) }, data, only);
    // A scheduled refresh becomes the next version of the plan it re-researched, so the Changes tab can show what moved.
    if (refresh) {
      const prior = await getPlan(refresh.planId, String(cfg.configurable?.owner_id ?? ""));
      if (prior) {
        plan.id = prior.plan.id;
        plan.version = prior.plan.version + 1;
      }
    }
    const other = only ? null : mismatchedCompany(state.company, plan.company_overview ?? "");
    if (other) {
      plan.warnings = [`You asked for "${state.company}", but the sources describe "${other}". Check this is the company you meant; if not, try the full legal name or its website.`, ...(plan.warnings ?? [])];
    }
    if (!(state.hits?.length)) {
      plan.warnings = [...(plan.warnings ?? []), "No live web sources were available; treat this plan as low confidence."];
      for (const k of Object.keys(plan.confidence ?? {})) plan.confidence![k] = { level: "LOW", rationale: "No web evidence was retrieved." };
    }
    c.detail(`${Object.keys(data).filter((k) => nonEmpty((data as Record<string, unknown>)[k])).length} fields`);
    return { plan, draft: data, models: plan.models, fin };
  });
}

/**
 * Decides whether market data found by name belongs to the company being researched. Word checks come first
 * (cheap, no model); when they cannot confirm a listing whose name has extra words, one fast-model call compares
 * the listing's business with what the research found. Anything unclear counts as "not the same company", because
 * wrong figures shown as verified are worse than none.
 */
export async function checkListing(
  company: string,
  fin: FinancialData | null | undefined,
  hits: SearchHit[],
  pages: PageDoc[],
  log: (s: string) => void,
): Promise<FinancialData | null> {
  const checked = corroborateFinancials(fin, evidenceFrom([...hits, ...pages]));
  const rejected = checked.rejected;
  if (!rejected || !fin) return checked.fin;

  let same = false;
  if (fin.description) {
    try {
      const excerpt = hits.slice(0, 8).map((h) => `- ${sanitize(h.title, 120)}: ${sanitize(h.snippet, 220)}`).join("\n");
      const { data } = await callJson({
        role: "fast",
        schema: SameCompanySchema,
        maxTokens: 200,
        temperature: 0,
        system: `You decide whether a stock listing is the same company as the one being researched. ${DATA_RULE}
Unrelated companies can share a name (for example a private software startup and a listed electronics maker). Answer true only if the listing's business clearly matches what the research describes; if unsure, answer false.
Return ONLY JSON: {"same": true|false, "reason": "one sentence"}`,
        user: `Company being researched: ${sanitize(company, 100)}
Stock listing: ${sanitize(fin.name ?? "", 100)} (${sanitize(fin.ticker ?? "", 20)})
What the listing's business does: ${sanitize(fin.description, 700)}
<research>
${excerpt || "(nothing found)"}
</research>`,
      });
      same = data.same;
    } catch {
      same = false;
    }
  }
  if (same) {
    log(`Kept market data for ${rejected.name} (${rejected.ticker}): its business matches what the sources describe.`);
    return { ...fin, matchExtras: [] };
  }
  log(`Ignored market data for ${rejected.name} (${rejected.ticker}): the sources do not show it is the same company.`);
  return checked.fin;
}

// ── 6. Critic + refine ──────────────────────────────────────────────────────

const VAGUE = /\b(various|several|numerous|leading provider|innovative solutions?|cutting[- ]edge|n\/a|unknown|tbd|not available)\b/i;

function localIssues(plan: AccountPlan, only: SectionKey[] | null): { section: string; issue: string }[] {
  const out: { section: string; issue: string }[] = [];
  const minList: Partial<Record<SectionKey, number>> = {
    competitors: 3, pain_points: 3, action_plan: 3, strategic_priorities: 2, key_executives: 1,
    contacts: 2, discovery_questions: 3, objections: 2,
  };
  for (const k of SECTION_KEYS) {
    if (only && !only.includes(k)) continue;
    const v = plan[k];
    if (Array.isArray(v)) {
      const min = minList[k] ?? 1;
      if (v.length < min) out.push({ section: k, issue: `Only ${v.length} item(s); expected at least ${min}.` });
    } else if (typeof v === "string") {
      if (v.trim().length < 40) out.push({ section: k, issue: "Too short to be useful." });
      else if (VAGUE.test(v) && !/\d/.test(v)) out.push({ section: k, issue: "Vague wording with no concrete figures or names." });
    } else if (!v) out.push({ section: k, issue: "Missing." });
  }
  if (plan.isPublic && plan.financial_snapshot && !/\d/.test(plan.financial_snapshot)) {
    out.push({ section: "financial_snapshot", issue: "No numbers in the financial snapshot." });
  }
  return out;
}

export async function criticNode(state: State, cfg: Cfg) {
  return step(cfg, "critic", async (c) => {
    const plan = state.plan!;
    const updating = toSectionKeys(state.section);
    const only = updating.length ? updating : null;
    let issues = localIssues(plan, only);
    let score = Math.max(0, 100 - issues.length * 15);
    try {
      const { data, meta } = await callJson({
        role: "fast",
        schema: CritiqueSchema,
        maxTokens: 800,
        temperature: 0,
        system: `You are a skeptical reviewer of an enterprise account plan. ${DATA_RULE}
Flag sections whose claims are unsupported by the evidence titles/snippets, vague, internally inconsistent, or not tied to the seller's goal. Flag at most 3 sections. Valid section keys: ${SECTION_KEYS.join(", ")}.
Return ONLY JSON: {"score": 0-100, "weak_sections": [{"section": "", "issue": ""}]}. Return an empty list if the plan is solid.`,
        user: `Seller goal: ${sanitize(plan.goal, 300)}\n<plan>\n${JSON.stringify(compactPlan(plan)).slice(0, 8000)}\n</plan>\n<evidence>\n${(state.hits ?? []).map((h, i) => `[${i + 1}] ${sanitize(h.title, 120)} - ${sanitize(h.snippet, 160)}`).join("\n")}\n</evidence>`,
      });
      c.llm(meta);
      score = Math.round((score + data.score) / 2);
      issues = [...issues, ...data.weak_sections];
    } catch {
      c.log("LLM critic unavailable; used rule-based checks only.");
    }
    const seen = new Set<string>();
    const weak = issues
      .map((i) => ({ section: toSectionKey(i.section) ?? "", issue: i.issue }))
      .filter((i) => i.section && (!only || only.includes(i.section as SectionKey)) && !seen.has(i.section) && seen.add(i.section))
      .slice(0, 3);
    const critique: Critique = { score, weak_sections: weak };
    c.detail(weak.length ? `score ${score} · ${weak.length} weak: ${weak.map((w) => w.section).join(", ")}` : `score ${score} · no issues`);
    return { critique };
  });
}

export function afterCritic(state: State): "refine" | "visualize" {
  return state.critique?.weak_sections.length && !state.refined ? "refine" : "visualize";
}

export async function refineNode(state: State, cfg: Cfg) {
  return step(cfg, "refine", async (c) => {
    const weak = state.critique!.weak_sections
      .map((w) => ({ key: toSectionKey(w.section), issue: w.issue }))
      .filter((w): w is { key: SectionKey; issue: string } => !!w.key);
    const only = weak.map((w) => w.key);
    try {
      const { data, meta } = await runSynthesis(state, {
        only,
        feedback: weak.map((w) => `- ${w.key}: ${w.issue}`).join("\n"),
      });
      c.llm(meta);
      const plan = assemble({ ...state, models: llmModels(state, "deep", meta) }, { ...data, warnings: [] }, only);
      // assemble() bumps the version; a refine pass is part of the same run.
      plan.version = state.plan!.version;
      c.detail(`rewrote ${only.join(", ")}`);
      return { plan, refined: true, models: plan.models };
    } catch (err) {
      c.log(`Refinement skipped: ${err instanceof Error ? err.message.slice(0, 120) : "failed"}`);
      return { refined: true };
    }
  });
}

// ── 7. Visualize + finalize ─────────────────────────────────────────────────

export async function visualizeNode(state: State, cfg: Cfg) {
  return step(cfg, "visualize", async (c) => {
    const charts = await buildCharts(state.plan!, state.fin ?? null);
    const n = [charts.priceHistory, charts.annual, charts.radar, charts.marketCaps].filter(Boolean).length + 2;
    c.detail(`${n} charts`);
    return { charts };
  });
}

export async function finalizeNode(state: State, cfg: Cfg) {
  return step(cfg, "finalize", async (c) => {
    const ownerId = String(cfg.configurable?.owner_id ?? "");
    const sessionId = String(cfg.configurable?.session_id ?? "default");
    if (!ownerId) throw new Error("This run has no owner, so the plan cannot be saved.");
    const charts = state.charts!;
    const plan: AccountPlan = {
      ...state.plan!,
      stats: {
        kind: toSectionKeys(state.section).length ? "update" : "full",
        seconds: state.startedAt ? Math.max(1, Math.round((Date.now() - state.startedAt) / 1000)) : 0,
        // The search step runs every planned query plus one news search.
        searches: (state.queries?.length ?? 0) + 1,
        pagesRead: state.pages?.length ?? 0,
        sources: state.plan!.sources.length,
        at: new Date().toISOString(),
      },
    };
    await savePlan(plan, charts, ownerId, sessionId);
    emit(cfg, { type: "plan", plan, charts });
    const updated = sectionsLabel(toSectionKeys(state.section));
    const summary = updated
      ? `Updated "${updated}" for ${plan.company}.`
      : `Built account plan for ${plan.company} (goal: ${plan.goal}). Overview: ${(plan.company_overview ?? "").slice(0, 220)}`;
    c.detail(`saved v${plan.version}`);
    // The conversation state holds exactly what was saved, so the next update starts from the same plan.
    return { plan, messages: [new HumanMessage(state.userInput), new AIMessage(summary)] };
  });
}

// ── 8. Follow-up agent (tool-calling loop) ──────────────────────────────────

const MAX_TOOL_ROUNDS = 4;

export async function agentNode(state: State, cfg: Cfg) {
  return step(cfg, "agent", async (c) => {
    const plan = state.plan ?? null;
    const tools = makeTools(plan);
    const first = state.scratch.length === 0;
    const scratch = first
      ? [...state.messages.slice(-8), new HumanMessage(`<user_input>\n${sanitize(state.userInput, 2000)}\n</user_input>`)]
      : state.scratch;
    const system = new SystemMessage(`You are a senior enterprise sales research analyst answering follow-up questions. Today is ${today()}. ${DATA_RULE}
${plan ? `Current account plan (JSON):\n<plan>\n${JSON.stringify(compactPlan(plan)).slice(0, 3500)}\n</plan>` : "There is no account plan yet; answer from tools."}

How to work
- Prefer facts from the plan. For recent, missing, or contradicting facts call tools: web_search, then read_page on the best result; get_financials for public-company numbers.
- Use at most a few tool calls. If evidence is missing, say what you could not verify.
- Mention the source domain in brackets when you use web results, e.g. [reuters.com].
- Be concise. Use short Markdown bullets for lists.`);
    const { message, meta } = await streamWithTools({
      role: "fast",
      messages: [system, ...scratch],
      tools: state.steps < MAX_TOOL_ROUNDS ? tools : [],
      onToken: (text) => emit(cfg, { type: "token", text }),
    });
    c.llm(meta);
    c.detail(message.tool_calls?.length ? `calling ${message.tool_calls.map((t) => t.name).join(", ")}` : "answered");
    return { scratch: [...scratch, message], steps: (state.steps ?? 0) + 1, models: llmModels(state, "fast", meta) };
  });
}

export function afterAgent(state: State): "tools" | "remember" {
  const last = state.scratch.at(-1) as AIMessage | undefined;
  return last?.tool_calls?.length && state.steps <= MAX_TOOL_ROUNDS ? "tools" : "remember";
}

export async function toolsNode(state: State, cfg: Cfg) {
  return step(cfg, "tools", async (c) => {
    const tools = makeTools(state.plan ?? null);
    const last = state.scratch.at(-1) as AIMessage;
    const out: ToolMessage[] = [];
    await Promise.all(
      (last.tool_calls ?? []).map(async (call) => {
        const t = tools.find((x) => x.name === call.name);
        const arg = Object.values(call.args ?? {})[0];
        c.log(`${call.name}(${typeof arg === "string" ? JSON.stringify(arg.slice(0, 80)) : ""})`);
        let content: string;
        try {
          content = t ? String(await (t as { invoke: (a: unknown) => Promise<unknown> }).invoke(call.args)) : `Unknown tool ${call.name}`;
        } catch (err) {
          content = `<tool_result>Tool failed: ${err instanceof Error ? err.message : "error"}</tool_result>`;
        }
        out.push(new ToolMessage({ content, tool_call_id: call.id ?? call.name, name: call.name }));
      }),
    );
    c.detail(`${out.length} tool result(s)`);
    return { scratch: [...state.scratch, ...out] };
  });
}

export async function rememberNode(state: State, cfg: Cfg) {
  const last = state.scratch.at(-1) as AIMessage | undefined;
  const text = String(last?.content ?? "").trim() || "I could not produce an answer. Please try rephrasing.";
  emit(cfg, { type: "reply", text });
  return { messages: [new HumanMessage(state.userInput), new AIMessage(text)] };
}

// ── 9. Compare two companies ────────────────────────────────────────────────

export async function compareNode(state: State, cfg: Cfg) {
  return step(cfg, "compare", async (c) => {
    const A = state.routing!.company;
    const B = state.routing!.compare_with;
    c.log(`Researching ${A} and ${B} in parallel`);
    const gather = async (name: string) => {
      const [r1, r2, fin] = await Promise.all([
        webSearch(`${name} company overview revenue customers ${year()}`),
        webSearch(`${name} strengths weaknesses strategy competitors ${year()}`),
        getFinancials(name),
      ]);
      const seen = new Set<string>();
      const hits = [...r1.hits, ...r2.hits].filter((h) => !seen.has(h.url) && seen.add(h.url)).slice(0, 7);
      // A namesake listing (same words in the name, different company) must not supply this company's numbers.
      return { hits, fin: (await checkListing(name, fin, hits, [], c.log)) ?? fin };
    };
    const [a, b] = await Promise.all([gather(A), gather(B)]);
    const hitsAll = [...a.hits, ...b.hits];

    const { data, meta } = await callJson({
      role: "deep",
      schema: ComparisonDraftSchema,
      maxTokens: 5000,
      system: `You are a senior sales analyst comparing two companies for a seller. Today is ${today()}. ${DATA_RULE}
Use only the evidence. Return ONLY JSON:
{"summary": "3-4 sentences", "recommendation": "which account is the better target for the seller's goal and why",
 "dimensions": [{"name": "", "a": "company A finding", "b": "company B finding", "winner": "A|B|TIE"}] (6-8 dimensions: business model, scale, growth, customers, technology, risks, buying signals),
 "scores_a": {"market_presence":0,"product_breadth":0,"enterprise_fit":0,"innovation":0,"pricing_power":0},
 "scores_b": {same keys}}`,
      user: `Company A: ${sanitize(A, 100)}\nCompany B: ${sanitize(B, 100)}\nSeller goal context: ${sanitize(state.userInput, 400)}
<financial_facts>\nA: ${financialFacts(a.fin)}\nB: ${financialFacts(b.fin)}\n</financial_facts>
<evidence>\n${sourceBlock(hitsAll, [], 0)}\n</evidence>`,
    });
    c.llm(meta);

    const metrics: Comparison["metrics"] = [
      { label: "Market cap", unit: "$B", a: a.fin.marketCap && a.fin.marketCap / 1e9, b: b.fin.marketCap && b.fin.marketCap / 1e9 },
      { label: "Revenue (TTM)", unit: "$B", a: a.fin.revenueTTM && a.fin.revenueTTM / 1e9, b: b.fin.revenueTTM && b.fin.revenueTTM / 1e9 },
      { label: "Revenue growth", unit: "%", a: a.fin.revenueGrowth !== undefined ? a.fin.revenueGrowth * 100 : undefined, b: b.fin.revenueGrowth !== undefined ? b.fin.revenueGrowth * 100 : undefined },
      { label: "Gross margin", unit: "%", a: a.fin.grossMargins !== undefined ? a.fin.grossMargins * 100 : undefined, b: b.fin.grossMargins !== undefined ? b.fin.grossMargins * 100 : undefined },
    ]
      .map((m) => ({ ...m, a: m.a || undefined, b: m.b || undefined }))
      .filter((m) => m.a !== undefined || m.b !== undefined)
      .map((m) => ({ ...m, a: m.a === undefined ? undefined : Math.round(m.a * 10) / 10, b: m.b === undefined ? undefined : Math.round(m.b * 10) / 10 }));

    const dims = ["market_presence", "product_breadth", "enterprise_fit", "innovation", "pricing_power"] as const;
    const labels = ["Market presence", "Product breadth", "Enterprise fit", "Innovation", "Pricing power"];
    const comparison: Comparison = {
      companyA: A,
      companyB: B,
      summary: data.summary,
      recommendation: data.recommendation,
      dimensions: data.dimensions,
      metrics,
      radar:
        data.scores_a && data.scores_b
          ? {
              dimensions: labels,
              series: [
                { name: A, isTarget: true, values: dims.map((d) => data.scores_a![d]) },
                { name: B, isTarget: false, values: dims.map((d) => data.scores_b![d]) },
              ],
            }
          : undefined,
      sources: [...a.hits.map((h, i) => toSource(h, i + 1, A)), ...b.hits.map((h, i) => toSource(h, a.hits.length + i + 1, B))],
    };
    emit(cfg, { type: "comparison", comparison });
    c.detail(`${data.dimensions.length} dimensions`);
    return {
      models: llmModels(state, "deep", meta),
      messages: [new HumanMessage(state.userInput), new AIMessage(`Compared ${A} and ${B}. ${data.recommendation}`.slice(0, 600))],
    };
  });
}

// ── 10. Small talk / capabilities ───────────────────────────────────────────

export async function replyNode(state: State, cfg: Cfg) {
  return step(cfg, "reply", async (c) => {
    let text: string;
    try {
      const { text: t, meta } = await callText({
        role: "fast",
        maxTokens: 400,
        system: `You are Account Planner, an AI research agent that builds enterprise sales account plans. ${DATA_RULE}
You can: research a company for a seller's goal (e.g. "Research Stripe, I'm selling fraud detection"), refresh one section ("update competitors"), answer follow-up questions with live web search, compare two companies ("compare Netflix vs Disney"), show charts, and export PDF / PowerPoint / Markdown with the buttons above the plan.
Reply in at most 3 short sentences. If the user asked for an export, point them to the export buttons on the plan. If they did not name a company, ask which one.`,
        user: `${state.messages.length ? `Context: current plan is for ${state.plan?.company ?? "none"}.\n` : ""}<user_input>\n${sanitize(state.userInput, 800)}\n</user_input>`,
      });
      c.llm(meta);
      text = t;
    } catch {
      text = 'Tell me a company and your sales goal, for example: "Research Stripe, I am selling fraud detection".';
    }
    emit(cfg, { type: "reply", text });
    return { messages: [new HumanMessage(state.userInput), new AIMessage(text)] };
  });
}
