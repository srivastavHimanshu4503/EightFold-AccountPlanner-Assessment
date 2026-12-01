/**
 * CSV and JSON export for CRMs, spreadsheets and BI tools.
 *
 * The CSV is one row per account with one column per plan field, so it imports straight into Google Sheets,
 * Excel, HubSpot or Salesforce (map the columns on import). Every value comes from a model or a scraped web
 * page, so cells are neutralised against spreadsheet formula injection.
 */
import { SECTION_KEYS, type AccountPlan, type ChartBundle } from "@/lib/schemas";

const BOM = "\uFEFF"; // lets Excel read the file as UTF-8 instead of guessing a legacy code page
const SEP = " | "; // separates items inside one cell

/**
 * Cells that start with these characters can be executed as formulas (=cmd|..., @SUM(...), +1+1, -2+3).
 * A leading apostrophe makes every spreadsheet treat the cell as text. Tab and carriage return are included
 * because some programs strip them before deciding whether a cell is a formula.
 */
export function neutralise(value: string): string {
  return /^[=+\-@\t\r]/.test(value) ? `'${value}` : value;
}

/** Quotes a field per RFC 4180 and neutralises formulas. */
export function csvCell(value: unknown): string {
  const text = neutralise(value == null ? "" : String(value).replace(/\u0000/g, ""));
  return /[",\r\n]/.test(text) || text !== text.trim() ? `"${text.replace(/"/g, '""')}"` : text;
}

const list = (items: (string | undefined | null)[] | undefined) => (items ?? []).map((s) => (s ?? "").replace(/\s+/g, " ").trim()).filter(Boolean).join(SEP);

export const CSV_COLUMNS = [
  "Company",
  "Ticker",
  "Publicly traded",
  "Sales goal",
  "Company overview",
  "Financial snapshot",
  "Market size",
  "Competitors",
  "Key executives",
  "Strategic priorities",
  "Pain points",
  "Value proposition",
  "Action plan",
  "Fit score",
  "Fit",
  "Who to contact",
  "Discovery questions",
  "First email",
  "Call opener",
  "Objections",
  "Data confidence",
  "Warnings",
  "Sources",
  "Plan version",
  "Updated",
] as const;

function row(plan: AccountPlan): string[] {
  const counts = { HIGH: 0, MEDIUM: 0, LOW: 0 };
  for (const k of SECTION_KEYS) {
    const level = plan.confidence?.[k]?.level;
    if (level) counts[level]++;
  }
  return [
    plan.company,
    plan.ticker ?? "",
    plan.isPublic ? "Yes" : "No",
    plan.goal,
    plan.company_overview ?? "",
    (plan.financial_snapshot ?? "").replace(/\s*\n\s*/g, " "),
    plan.market_revenue ?? "",
    list(plan.competitors?.map((c) => (c.differentiation ? `${c.name}: ${c.differentiation}` : c.name))),
    list(plan.key_executives?.map((e) => [e.name, e.title && `(${e.title})`, e.relevance && `- ${e.relevance}`].filter(Boolean).join(" "))),
    list(plan.strategic_priorities),
    list(plan.pain_points),
    plan.value_proposition ?? "",
    list(plan.action_plan),
    plan.fit_score === undefined ? "" : `${plan.fit_score}/10`,
    plan.fit_assessment ?? "",
    list(plan.contacts),
    list(plan.discovery_questions),
    plan.outreach_email ?? "",
    plan.call_opener ?? "",
    list(plan.objections),
    `${counts.HIGH} high, ${counts.MEDIUM} medium, ${counts.LOW} low`,
    list(plan.warnings),
    list(plan.sources.map((s) => `[${s.id}] ${s.title} - ${s.url}`)),
    String(plan.version),
    plan.updatedAt,
  ];
}

export function planToCsv(plan: AccountPlan): string {
  return BOM + [CSV_COLUMNS as readonly string[], row(plan)].map((r) => r.map(csvCell).join(",")).join("\r\n") + "\r\n";
}

export function planToJson(plan: AccountPlan, charts: ChartBundle): string {
  return JSON.stringify({ schemaVersion: 1, exportedAt: new Date().toISOString(), plan, charts }, null, 2);
}
