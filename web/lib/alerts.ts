/**
 * The email sent when a scheduled re-research finds something new.
 *
 * Built only from the diff between the two versions (lib/diff.ts), so it costs no model call and says nothing the plan
 * does not. Everything in it comes from web pages and model output, so the HTML part escapes every value and only
 * links to http(s) addresses.
 */
import type { PlanDiff } from "./diff";
import type { AccountPlan, SectionKey } from "./schemas";
import { oneLine } from "./mail";

/** Sections whose new items are worth naming in the email. Other sections are only counted. */
const NAMED: SectionKey[] = ["contacts", "pain_points", "strategic_priorities", "key_executives", "competitors"];
const MAX_ITEMS = 5;

const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]!);
/** Citation markers point at the plan's numbered sources, which the email does not carry. */
const plain = (s: string) => s.replace(/\s?\[\d{1,3}\]/g, "").replace(/\s+/g, " ").trim();
const httpUrl = (u: string) => (/^https?:\/\//i.test(u) ? u : "");

export interface AlertEmail {
  subject: string;
  text: string;
  html: string;
}

/** The link that opens this plan in the app, or "" when APP_URL is not set. */
export const planLink = (base: string, planId: string) => (base ? `${base}/?plan=${encodeURIComponent(planId)}` : "");

export function alertEmail(plan: AccountPlan, diff: PlanDiff, base: string): AlertEmail {
  const n = diff.evidence;
  const subject = oneLine(`${plan.company}: ${n} new ${n === 1 ? "finding" : "findings"} from your scheduled research`, 150);
  const link = planLink(base, plan.id);

  const figures = diff.numbers.slice(0, MAX_ITEMS).map((c) => `${c.label}: ${c.before ?? "none"} \u2192 ${c.after ?? "none"}`);
  const sources = diff.sources.added.slice(0, MAX_ITEMS);
  const named = diff.sections
    .filter((s) => NAMED.includes(s.key) && s.added.length)
    .map((s) => ({ title: s.title, items: s.added.slice(0, 3).map(plain) }));
  const others = diff.sections.filter((s) => !NAMED.includes(s.key) && s.added.length + s.updated.length > 0).map((s) => s.title);

  // ── Plain text
  const t: string[] = [`The scheduled research on ${plan.company} found ${n} new ${n === 1 ? "finding" : "findings"}. The plan is now version ${plan.version}.`, ""];
  if (figures.length) t.push("Changed figures", ...figures.map((f) => `- ${f}`), "");
  if (sources.length) t.push("New sources", ...sources.map((s) => `- ${plain(s.title)} (${s.domain})${httpUrl(s.url) ? `\n  ${s.url}` : ""}`), "");
  for (const s of named) t.push(s.title, ...s.items.map((i) => `- ${i}`), "");
  if (others.length) t.push(`Also changed: ${others.join(", ")}.`, "");
  t.push(link ? `Open the plan (see the Changes tab): ${link}` : `Open ${plan.company} in Account Planner and see the Changes tab.`, "");
  t.push("---", `You get this because email alerts are on for ${plan.company}. To stop them, open the plan and turn off "Email me" next to Re-research.`);
  const text = t.join("\n");

  // ── HTML (escaped throughout)
  const list = (items: string[]) => `<ul style="margin:4px 0 16px;padding-left:20px">${items.map((i) => `<li style="margin:2px 0">${i}</li>`).join("")}</ul>`;
  const h = (s: string) => `<p style="margin:0;font-weight:600;color:#0f172a">${esc(s)}</p>`;
  const parts: string[] = [
    `<p style="margin:0 0 16px">The scheduled research on <strong>${esc(plan.company)}</strong> found ${n} new ${n === 1 ? "finding" : "findings"}. The plan is now version ${plan.version}.</p>`,
  ];
  if (figures.length) parts.push(h("Changed figures"), list(figures.map(esc)));
  if (sources.length) {
    parts.push(
      h("New sources"),
      list(sources.map((s) => (httpUrl(s.url) ? `<a href="${esc(s.url)}" style="color:#1d4ed8">${esc(plain(s.title))}</a> (${esc(s.domain)})` : `${esc(plain(s.title))} (${esc(s.domain)})`))),
    );
  }
  for (const s of named) parts.push(h(s.title), list(s.items.map(esc)));
  if (others.length) parts.push(`<p style="margin:0 0 16px">Also changed: ${esc(others.join(", "))}.</p>`);
  parts.push(
    link
      ? `<p style="margin:0 0 24px"><a href="${esc(link)}" style="display:inline-block;background:#1d4ed8;color:#ffffff;text-decoration:none;padding:8px 14px;border-radius:6px;font-weight:600">Open the plan</a></p>`
      : `<p style="margin:0 0 24px">Open ${esc(plan.company)} in Account Planner and see the Changes tab.</p>`,
    `<p style="margin:0;color:#64748b;font-size:12px">You get this because email alerts are on for ${esc(plan.company)}. To stop them, open the plan and turn off &ldquo;Email me&rdquo; next to Re-research.</p>`,
  );
  const html = `<!doctype html><html><body style="margin:0;padding:24px;background:#f8fafc"><div style="max-width:560px;margin:0 auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;padding:24px;font:14px/1.55 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;color:#334155">${parts.join("")}</div></body></html>`;

  return { subject, text, html };
}

/** A message for checking the mail settings from the Account page. */
export function testEmail(to: string, base: string): { subject: string; text: string; html: string } {
  const where = base ? ` Links in alerts will open ${base}.` : " APP_URL is not set, so alerts will not contain a link to the plan.";
  const text = `This is a test from Account Planner. Email alerts are working for ${to}.${where}`;
  return { subject: "Account Planner: test email", text, html: `<p>${esc(text)}</p>` };
}
