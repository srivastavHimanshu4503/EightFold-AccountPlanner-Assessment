/**
 * The one-page meeting brief: the few things a rep reads in the five minutes before a call, picked from the full plan.
 *
 * Pure and dependency-free so the web view, the share page and the PDF all show exactly the same selection.
 * Nothing here is written by a model: every line is taken from the plan, and shortened only at sentence or word ends.
 */
import { extractIds } from "./agent/citations";
import type { AccountPlan, Level, RunStats, Source } from "./schemas";

export const BRIEF_LIMITS = {
  overviewSentences: 2,
  priorities: 3,
  painPoints: 3,
  contacts: 3,
  questions: 4,
  objections: 2,
  /** Characters per list item, so one long model sentence cannot push the page onto a second sheet. */
  itemChars: 220,
  paragraphChars: 420,
} as const;

export interface Brief {
  company: string;
  goal: string;
  ticker: string | null;
  updatedAt: string;
  version: number;
  tailoredTo?: string;
  /** Two sentences on what the company is. */
  overview: string;
  /** The verified market-data line for a listed company, else the first sentence of the financial snapshot. */
  numbers?: { text: string; verified: boolean };
  fit?: { score?: number; reason: string; level?: Level };
  priorities: string[];
  painPoints: string[];
  contacts: string[];
  questions: string[];
  opener?: string;
  objections: string[];
  /** The first data-quality warning, if any, and how many there are in total. */
  caution?: { text: string; total: number };
  /** Only the sources the brief itself cites, in id order. */
  sources: Source[];
  stats?: RunStats;
}

const SENTENCE = /(?<=[.!?])(?:\s?\[\d{1,3}\])*\s+(?=[A-Z0-9"\u201c(])/;

/** The first `n` sentences, keeping each sentence's own citation markers. */
export function firstSentences(text: string | undefined, n: number): string {
  const clean = (text ?? "").replace(/\s+/g, " ").trim();
  if (!clean) return "";
  const out: string[] = [];
  let rest = clean;
  while (out.length < n && rest) {
    const m = SENTENCE.exec(rest);
    if (!m) {
      out.push(rest);
      break;
    }
    out.push(rest.slice(0, m.index + m[0].length).trim());
    rest = rest.slice(m.index + m[0].length);
  }
  return out.join(" ");
}

/** Shortens at a word end and adds an ellipsis. A citation marker is never cut in half. */
export function clip(text: string, max: number): string {
  const t = text.replace(/\s+/g, " ").trim();
  if (t.length <= max) return t;
  let cut = t.slice(0, max).replace(/\s+\S*$/, "");
  cut = cut.replace(/\s?\[\d{0,3}$/, ""); // a marker the cut landed inside
  return `${cut.replace(/[\s,;:\-\u2013\u2014]+$/, "")}\u2026`;
}

const items = (list: string[] | undefined, n: number) =>
  (list ?? [])
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, n)
    .map((s) => clip(s, BRIEF_LIMITS.itemChars));

export function buildBrief(plan: AccountPlan): Brief {
  const L = BRIEF_LIMITS;
  const fin = (plan.financial_snapshot ?? "").split("\n").map((s) => s.trim()).filter(Boolean);
  // For a listed company the first line is the verified market data the agent inserts (see assemble() in nodes.ts).
  const verified = plan.isPublic && plan.confidence?.financial_snapshot?.level === "HIGH" && fin.length > 0;
  const numbersText = verified ? fin[0] : firstSentences(fin.join(" "), 1);

  const brief: Brief = {
    company: plan.company,
    goal: plan.goal,
    ticker: plan.ticker,
    updatedAt: plan.updatedAt,
    version: plan.version,
    ...(plan.tailoredTo ? { tailoredTo: plan.tailoredTo } : {}),
    overview: clip(firstSentences(plan.company_overview, L.overviewSentences), L.paragraphChars),
    ...(numbersText ? { numbers: { text: clip(numbersText, L.paragraphChars), verified } } : {}),
    ...(plan.fit_assessment
      ? { fit: { reason: clip(plan.fit_assessment, L.paragraphChars), ...(plan.fit_score !== undefined ? { score: plan.fit_score } : {}), ...(plan.confidence?.fit_assessment ? { level: plan.confidence.fit_assessment.level } : {}) } }
      : {}),
    priorities: items(plan.strategic_priorities, L.priorities),
    painPoints: items(plan.pain_points, L.painPoints),
    contacts: items(plan.contacts, L.contacts),
    questions: items(plan.discovery_questions, L.questions),
    ...(plan.call_opener ? { opener: clip(plan.call_opener, L.paragraphChars) } : {}),
    objections: items(plan.objections, L.objections),
    ...(plan.warnings?.length ? { caution: { text: clip(plan.warnings[0], L.itemChars), total: plan.warnings.length } } : {}),
    sources: [],
    ...(plan.stats ? { stats: plan.stats } : {}),
  };

  const text = [brief.overview, brief.numbers?.text, brief.fit?.reason, brief.opener, brief.caution?.text, ...brief.priorities, ...brief.painPoints, ...brief.contacts, ...brief.questions, ...brief.objections].join(" ");
  const cited = new Set(extractIds(text));
  brief.sources = plan.sources.filter((s) => cited.has(s.id)).sort((a, b) => a.id - b.id);
  return brief;
}

/** "Built in 25 s from 12 sources (7 searches, 4 pages read)". Measured values only; empty when nothing was measured. */
export function statsLine(stats: RunStats | undefined): string {
  if (!stats || !stats.seconds) return "";
  const time = stats.seconds < 90 ? `${stats.seconds} s` : `${Math.round(stats.seconds / 60)} min`;
  const what = stats.kind === "full" ? "Researched" : "Last updated";
  const detail = [`${stats.searches} ${stats.searches === 1 ? "search" : "searches"}`, `${stats.pagesRead} ${stats.pagesRead === 1 ? "page" : "pages"} read`].join(", ");
  return `${what} in ${time} from ${stats.sources} ${stats.sources === 1 ? "source" : "sources"} (${detail})`;
}
