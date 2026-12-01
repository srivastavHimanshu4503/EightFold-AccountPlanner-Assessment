/**
 * "What changed since the last plan": compares two versions of an account plan.
 *
 * Pure functions, no I/O. The model rewrites prose every run, so a plain text diff would flag every sentence.
 * Items are therefore matched by meaning-ish similarity (shared words), and a pair only counts as a change
 * when the wording differs materially or a number differs.
 *
 * Client code must use `import type` from this file.
 */
import { SCORE_DIMENSIONS, SECTION_KEYS, SECTION_TITLES, type AccountPlan, type ChartBundle, type Level, type Scores, type SectionKey, type Source } from "@/lib/schemas";
import { formatMoney } from "@/lib/format";

// ── Types ───────────────────────────────────────────────────────────────────

export interface UpdatedItem {
  /** What the item belongs to (a competitor name, a score dimension). Empty for plain list items. */
  label?: string;
  before: string;
  after: string;
}

export interface ItemDelta {
  added: string[];
  removed: string[];
  updated: UpdatedItem[];
}

export interface SectionChange extends ItemDelta {
  key: SectionKey;
  title: string;
  /** Present only when the confidence level of the section moved. */
  confidence?: { before: Level; after: Level };
}

export interface NumberChange {
  label: string;
  before?: string;
  after?: string;
}

export interface ScoreChange {
  label: string;
  before: number;
  after: number;
}

export interface PlanDiff {
  sections: SectionChange[];
  numbers: NumberChange[];
  scores: ScoreChange[];
  sources: { added: Source[]; removed: Source[] };
  warnings: ItemDelta;
  goal?: { before: string; after: string };
  /** Number of individual differences, of any kind. */
  total: number;
  /**
   * Differences that reflect something found in the world rather than the model wording things differently:
   * changed verified figures plus newly found sources. Models rephrase and reshuffle prose between runs, so
   * `total` is noisy; this is the count worth alerting on.
   */
  evidence: number;
}

// ── Text similarity ─────────────────────────────────────────────────────────

const STOPWORDS = new Set([
  "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "by", "at", "as", "is", "are", "was", "were",
  "be", "its", "their", "our", "from", "that", "this", "it", "into", "over", "has", "have", "had",
]);

/** Two items with at least this word overlap are treated as the same item. */
const MATCH = 0.4;
/** Matched items at or above this overlap, with identical numbers, count as unchanged (just reworded). */
const SAME = 0.8;
/** Scores are 0-10 model estimates and wobble by a point between runs; smaller moves are noise. */
const SCORE_STEP = 1;

/** Lowercased words without stopwords, with a trailing plural "s" removed so "enterprise" and "enterprises" match. */
export function words(s: string): string[] {
  return (s.toLowerCase().match(/[\p{L}\p{N}]+(?:[.,][\p{N}]+)*/gu) ?? [])
    .filter((w) => !STOPWORDS.has(w))
    .map((w) => (w.length > 3 && w.endsWith("s") && !w.endsWith("ss") && !/\d/.test(w) ? w.slice(0, -1) : w));
}

const numbersIn = (ws: string[]) => ws.filter((w) => /\d/.test(w)).sort().join("|");

function similarity(a: string[], b: string[]): number {
  if (!a.length && !b.length) return 1;
  const sa = new Set(a);
  const sb = new Set(b);
  let both = 0;
  for (const w of sa) if (sb.has(w)) both++;
  return both / (sa.size + sb.size - both);
}

/** Citation markers like [3] or [1, 2] refer to ids that differ between versions, so they are ignored and not shown. */
export function clean(s: string): string {
  return s.replace(/\[\d+(?:\s*[,;\u2013-]\s*\d+)*\]/g, "").replace(/[ \t]+/g, " ").replace(/\s+([.,;:])/g, "$1").trim();
}

function isSame(before: string, after: string): boolean {
  const wb = words(before);
  const wa = words(after);
  if (wb.join(" ") === wa.join(" ")) return true;
  return similarity(wb, wa) >= SAME && numbersIn(wb) === numbersIn(wa);
}

interface Pairing {
  pairs: [number, number][];
  removed: number[];
  added: number[];
}

/** Greedy best-first one-to-one matching of two lists by word overlap. */
function pairUp(before: string[], after: string[], threshold = MATCH): Pairing {
  const wb = before.map(words);
  const wa = after.map(words);
  const cands: { i: number; j: number; sim: number }[] = [];
  for (let i = 0; i < before.length; i++) {
    for (let j = 0; j < after.length; j++) {
      const sim = similarity(wb[i], wa[j]);
      if (sim >= threshold) cands.push({ i, j, sim });
    }
  }
  cands.sort((x, y) => y.sim - x.sim || x.i - y.i || x.j - y.j);
  const usedB = new Set<number>();
  const usedA = new Set<number>();
  const pairs: [number, number][] = [];
  for (const c of cands) {
    if (usedB.has(c.i) || usedA.has(c.j)) continue;
    usedB.add(c.i);
    usedA.add(c.j);
    pairs.push([c.i, c.j]);
  }
  return {
    pairs,
    removed: before.map((_, i) => i).filter((i) => !usedB.has(i)),
    added: after.map((_, j) => j).filter((j) => !usedA.has(j)),
  };
}

const tidy = (list: readonly string[] | undefined) => (list ?? []).map(clean).filter((s) => words(s).length > 0);

export function listDelta(beforeRaw: readonly string[] | undefined, afterRaw: readonly string[] | undefined): ItemDelta {
  const before = tidy(beforeRaw);
  const after = tidy(afterRaw);
  const p = pairUp(before, after);
  return {
    added: p.added.map((j) => after[j]),
    removed: p.removed.map((i) => before[i]),
    updated: p.pairs.filter(([i, j]) => !isSame(before[i], after[j])).map(([i, j]) => ({ before: before[i], after: after[j] })),
  };
}

// ── Prose sections ──────────────────────────────────────────────────────────

/** The verified market-data line the agent puts at the top of a public company's financial snapshot. */
const VERIFIED_LINE = /^(?:Revenue \(TTM\)|Market cap|YoY growth|Gross margin|Employees):/;

function splitSentences(text: string): string[] {
  return text
    .split(/\r?\n+/)
    .map((l) => l.replace(/^\s*(?:[-*\u2022]|\d+[.)])\s+/, ""))
    .flatMap((l) => l.split(/(?<=[.!?])\s+(?=[\p{Lu}\p{N}"'(\[$])/u))
    .map((s) => s.trim())
    .filter(Boolean);
}

/** Splits a financial snapshot into the verified numbers (label -> value) and the remaining prose. */
export function parseVerified(text: string | undefined): { facts: Map<string, string>; prose: string } {
  const facts = new Map<string, string>();
  const rest: string[] = [];
  for (const line of (text ?? "").split(/\r?\n/)) {
    if (!VERIFIED_LINE.test(line.trim())) {
      rest.push(line);
      continue;
    }
    for (const part of line.split(/\s+\|\s+/)) {
      const m = part.replace(/\s*\([A-Z0-9.^-]{1,12}\)\s*$/, "").match(/^\s*([^:]+):\s*(.+?)\s*$/);
      if (m) facts.set(m[1].trim(), m[2].trim());
    }
  }
  return { facts, prose: rest.join("\n") };
}

/** Sections that are lists of sentences, compared item by item. */
const LIST_KEYS: ReadonlySet<SectionKey> = new Set(["strategic_priorities", "pain_points", "action_plan", "contacts", "discovery_questions", "objections"]);

function textDelta(key: SectionKey, before: AccountPlan, after: AccountPlan): ItemDelta {
  const get = (p: AccountPlan) => {
    const raw = (p[key] as string | undefined) ?? "";
    return splitSentences(key === "financial_snapshot" ? parseVerified(raw).prose : raw);
  };
  return listDelta(get(before), get(after));
}

// ── Entity sections (competitors, executives) ───────────────────────────────

const nameKey = (s: string) => words(clean(s)).join(" ");

/** "Adyen" and "Adyen N.V." are the same company; "Stripe" and "Square" are not. */
function sameName(a: string, b: string): boolean {
  const ka = nameKey(a);
  const kb = nameKey(b);
  if (!ka || !kb) return false;
  if (ka === kb) return true;
  const wa = new Set(ka.split(" "));
  const wb = new Set(kb.split(" "));
  const [small, big] = wa.size <= wb.size ? [wa, wb] : [wb, wa];
  return [...small].every((w) => big.has(w));
}

function pairByName<T extends { name: string }>(before: T[], after: T[]) {
  const usedB = new Set<number>();
  const pairs: [T, T][] = [];
  const added: T[] = [];
  for (const a of after) {
    const i = before.findIndex((b, idx) => !usedB.has(idx) && sameName(b.name, a.name));
    if (i < 0) added.push(a);
    else {
      usedB.add(i);
      pairs.push([before[i], a]);
    }
  }
  return { pairs, added, removed: before.filter((_, i) => !usedB.has(i)) };
}

const describe = (name: string, detail: string | undefined) => {
  const d = clean(detail ?? "");
  return d ? `${clean(name)} \u2014 ${d}` : clean(name);
};

/** A reworded sentence is not a change, so only report a text field that differs materially. */
function textChange(label: string, field: string, before: string, after: string): UpdatedItem | null {
  const b = clean(before);
  const a = clean(after);
  if (!b && !a) return null;
  if (b && a && isSame(b, a)) return null;
  return { label, before: b ? `${field}: ${b}` : `${field}: (none)`, after: a ? `${field}: ${a}` : `${field}: (none)` };
}

function scoreChanges(label: string, before: Scores | undefined, after: Scores | undefined): UpdatedItem[] {
  if (!before || !after) return [];
  return SCORE_DIMENSIONS.flatMap((d) =>
    Math.abs(after[d.key] - before[d.key]) >= SCORE_STEP
      ? [{ label: `${label} \u00b7 ${d.label}`, before: String(before[d.key]), after: String(after[d.key]) }]
      : [],
  );
}

function competitorsDelta(before: AccountPlan, after: AccountPlan): ItemDelta {
  const p = pairByName(before.competitors ?? [], after.competitors ?? []);
  const updated: UpdatedItem[] = [];
  for (const [b, a] of p.pairs) {
    const label = clean(a.name);
    const t = textChange(label, "Differentiation", b.differentiation ?? "", a.differentiation ?? "");
    if (t) updated.push(t);
    updated.push(...scoreChanges(label, b.scores, a.scores));
  }
  return { added: p.added.map((c) => describe(c.name, c.differentiation)), removed: p.removed.map((c) => describe(c.name, c.differentiation)), updated };
}

function executivesDelta(before: AccountPlan, after: AccountPlan): ItemDelta {
  const p = pairByName(before.key_executives ?? [], after.key_executives ?? []);
  const updated: UpdatedItem[] = [];
  for (const [b, a] of p.pairs) {
    const label = clean(a.name);
    // A new title is a real change even when it is one word ("CFO" to "CEO"), so titles are compared exactly.
    const bt = clean(b.title ?? "");
    const at = clean(a.title ?? "");
    if (bt.toLowerCase() !== at.toLowerCase()) updated.push({ label, before: `Title: ${bt || "(none)"}`, after: `Title: ${at || "(none)"}` });
    const r = textChange(label, "Relevance", b.relevance ?? "", a.relevance ?? "");
    if (r) updated.push(r);
  }
  return { added: p.added.map((e) => describe(e.name, e.title)), removed: p.removed.map((e) => describe(e.name, e.title)), updated };
}

// ── Numbers, scores, sources ────────────────────────────────────────────────

function annualMap(c: ChartBundle | undefined) {
  const out = new Map<string, { revenue?: number; netIncome?: number }>();
  for (const r of c?.annual?.rows ?? []) out.set(r.year, { revenue: r.revenue, netIncome: r.netIncome });
  return out;
}

const differs = (a: number | undefined, b: number | undefined) =>
  a === undefined || b === undefined ? a !== b : Math.abs(a - b) > Math.max(1, Math.abs(a) * 0.001);

function numberChanges(before: AccountPlan, after: AccountPlan, bc?: ChartBundle, ac?: ChartBundle): NumberChange[] {
  const out: NumberChange[] = [];

  const listing = (p: AccountPlan) => (p.isPublic ? `Public${p.ticker ? ` (${p.ticker})` : ""}` : "Private");
  if (listing(before) !== listing(after)) out.push({ label: "Listing", before: listing(before), after: listing(after) });

  const fb = parseVerified(before.financial_snapshot).facts;
  const fa = parseVerified(after.financial_snapshot).facts;
  for (const label of new Set([...fb.keys(), ...fa.keys()])) {
    if (fb.get(label) !== fa.get(label)) out.push({ label, before: fb.get(label), after: fa.get(label) });
  }

  const ab = annualMap(bc);
  const aa = annualMap(ac);
  const years = [...new Set([...ab.keys(), ...aa.keys()])].sort();
  const money = (n: number | undefined, c: ChartBundle | undefined) => (n === undefined ? undefined : formatMoney(n, c?.annual?.currency));
  for (const y of years) {
    for (const [field, label] of [["revenue", "Revenue"], ["netIncome", "Net income"]] as const) {
      const b = ab.get(y)?.[field];
      const a = aa.get(y)?.[field];
      if (b === undefined && a === undefined) continue;
      if (differs(b, a)) out.push({ label: `${label} ${y}`, before: money(b, bc), after: money(a, ac) });
    }
  }
  return out;
}

function scoreDeltas(before: AccountPlan, after: AccountPlan): ScoreChange[] {
  const b = before.company_scores;
  const a = after.company_scores;
  if (!a || !b) return [];
  return SCORE_DIMENSIONS.flatMap((d) => (Math.abs(a[d.key] - b[d.key]) >= SCORE_STEP ? [{ label: d.label, before: b[d.key], after: a[d.key] }] : []));
}

/** Same page, different tracking parameters or trailing slash, is the same source. */
export function urlKey(raw: string): string {
  try {
    const u = new URL(raw);
    const keep = [...u.searchParams.entries()].filter(([k]) => !/^(utm_|fbclid$|gclid$|ref$)/i.test(k)).sort(([x], [y]) => x.localeCompare(y));
    const q = keep.length ? `?${keep.map(([k, v]) => `${k}=${v}`).join("&")}` : "";
    return `${u.hostname.toLowerCase().replace(/^www\./, "")}${u.pathname.replace(/\/+$/, "")}${q}`;
  } catch {
    return raw.trim().toLowerCase();
  }
}

function sourceDelta(before: Source[], after: Source[]) {
  const kb = new Set(before.map((s) => urlKey(s.url)));
  const ka = new Set(after.map((s) => urlKey(s.url)));
  return {
    added: after.filter((s) => !kb.has(urlKey(s.url))),
    removed: before.filter((s) => !ka.has(urlKey(s.url))),
  };
}

// ── Entry point ─────────────────────────────────────────────────────────────

const count = (d: ItemDelta) => d.added.length + d.removed.length + d.updated.length;

export function diffPlans(
  before: { plan: AccountPlan; charts?: ChartBundle },
  after: { plan: AccountPlan; charts?: ChartBundle },
): PlanDiff {
  const b = before.plan;
  const a = after.plan;

  const sections: SectionChange[] = [];
  for (const key of SECTION_KEYS) {
    const delta =
      key === "competitors" ? competitorsDelta(b, a)
      : key === "key_executives" ? executivesDelta(b, a)
      : LIST_KEYS.has(key) ? listDelta(b[key] as string[] | undefined, a[key] as string[] | undefined)
      : textDelta(key, b, a);
    const cb = b.confidence?.[key]?.level;
    const ca = a.confidence?.[key]?.level;
    const confidence = cb && ca && cb !== ca ? { before: cb, after: ca } : undefined;
    if (count(delta) || confidence) sections.push({ key, title: SECTION_TITLES[key], ...delta, ...(confidence ? { confidence } : {}) });
  }

  const numbers = numberChanges(b, a, before.charts, after.charts);
  const scores = scoreDeltas(b, a);
  const sources = sourceDelta(b.sources ?? [], a.sources ?? []);
  const warnings = listDelta(b.warnings, a.warnings);
  const goal = clean(b.goal ?? "") !== clean(a.goal ?? "") && !isSame(b.goal ?? "", a.goal ?? "") ? { before: b.goal, after: a.goal } : undefined;

  const total =
    sections.reduce((n, s) => n + count(s) + (s.confidence ? 1 : 0), 0) +
    numbers.length +
    scores.length +
    sources.added.length +
    sources.removed.length +
    count(warnings) +
    (goal ? 1 : 0);

  const evidence = numbers.length + sources.added.length;

  return { sections, numbers, scores, sources, warnings, ...(goal ? { goal } : {}), total, evidence };
}
