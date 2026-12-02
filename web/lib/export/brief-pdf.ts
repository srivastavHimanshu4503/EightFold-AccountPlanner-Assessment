/**
 * The meeting brief as a single A4 page (pdfkit, the same bundled fonts as the full report).
 *
 * One page is a promise, not a hope: every block is drawn with a height budget and ends in an ellipsis when it runs
 * out, the footer sits inside the margin, and the tests check the page count.
 */
import PDFDocument from "pdfkit";
import { buildBrief, statsLine, type Brief } from "@/lib/brief";
import type { AccountPlan, Level } from "@/lib/schemas";
import { PDF_FONTS, pdfSafe } from "./pdf";

const INK = "#0f172a";
const BODY = "#334155";
const MUTED = "#64748b";
const COBALT = "#1d4ed8";
const LEVEL_RGB: Record<Level, string> = { HIGH: "#1d4ed8", MEDIUM: "#475569", LOW: "#b91c1c" };

const fitWord = (n: number) => (n >= 7 ? "Strong fit" : n >= 4 ? "Possible fit" : "Weak fit");

export async function planToBriefPdf(plan: AccountPlan): Promise<Buffer> {
  return briefToPdf(buildBrief(plan));
}

export async function briefToPdf(b: Brief): Promise<Buffer> {
  const M = 40;
  const doc = new PDFDocument({ size: "A4", margins: { top: M, left: M, right: M, bottom: 18 }, bufferPages: true, font: PDF_FONTS.REGULAR, info: { Title: `Meeting brief: ${b.company}`, Author: "Account Planner" } });
  doc.registerFont("Body", PDF_FONTS.REGULAR);
  doc.registerFont("Bold", PDF_FONTS.BOLD);
  const chunks: Buffer[] = [];
  doc.on("data", (c: Buffer) => chunks.push(c));
  const done = new Promise<Buffer>((resolve, reject) => {
    doc.on("end", () => resolve(Buffer.concat(chunks)));
    doc.on("error", reject);
  });

  const W = doc.page.width - 2 * M;
  const GAP = 22;
  const COL = (W - GAP) / 2;
  const FOOTER_TOP = doc.page.height - 120;

  // ── Header
  doc.font("Bold").fontSize(17).fillColor(INK).text(pdfSafe(`${b.company}${b.ticker ? `  (${b.ticker})` : ""}`), M, M, { width: W - 150, height: 24, ellipsis: true, lineBreak: false });
  doc.font("Body").fontSize(8.5).fillColor(MUTED).text(pdfSafe(`Meeting brief · v${b.version} · ${b.updatedAt.slice(0, 10)}`), M + W - 150, M + 5, { width: 150, align: "right", lineBreak: false });
  const sub = `Goal: ${b.goal}${b.tailoredTo ? `   ·   For ${b.tailoredTo}` : ""}`;
  doc.font("Body").fontSize(9.5).fillColor(BODY).text(pdfSafe(sub), M, M + 26, { width: W, height: 26, ellipsis: true });
  let top = M + 56;
  doc.moveTo(M, top).lineTo(M + W, top).lineWidth(0.6).strokeColor("#e2e8f0").stroke();
  top += 10;

  if (b.caution) {
    const text = pdfSafe(`${b.caution.text}${b.caution.total > 1 ? ` (and ${b.caution.total - 1} more in the full plan)` : ""}`);
    doc.font("Body").fontSize(8.5);
    const h = Math.min(doc.heightOfString(text, { width: W - 14 }), 34) + 8;
    doc.roundedRect(M, top, W, h, 3).fill("#fffbeb");
    doc.fillColor("#78350f").text(text, M + 7, top + 4, { width: W - 14, height: h - 6, ellipsis: true });
    top += h + 10;
  }

  // ── Two columns, each drawn top to bottom inside its own budget.
  const column = (x: number) => {
    let y = top;
    const room = () => FOOTER_TOP - y - 4;
    const heading = (title: string) => {
      if (room() < 30) return false;
      doc.font("Bold").fontSize(10).fillColor(INK).text(pdfSafe(title), x, y, { width: COL, lineBreak: false });
      y += 15;
      return true;
    };
    const para = (text: string, opts: { size?: number; color?: string; font?: string } = {}) => {
      if (room() < 14) return;
      doc.font(opts.font ?? "Body").fontSize(opts.size ?? 9).fillColor(opts.color ?? BODY);
      const t = pdfSafe(text);
      const h = Math.min(doc.heightOfString(t, { width: COL, lineGap: 1.5 }), room());
      doc.text(t, x, y, { width: COL, height: h, ellipsis: true, lineGap: 1.5 });
      y += h + 4;
    };
    const list = (items: string[], ordered = false) => {
      items.forEach((item, i) => {
        if (room() < 14) return;
        const mark = ordered ? `${i + 1}.` : "\u2022";
        doc.font("Body").fontSize(9).fillColor(MUTED).text(mark, x, y, { width: 12, lineBreak: false });
        doc.fillColor(BODY);
        const t = pdfSafe(item);
        const h = Math.min(doc.heightOfString(t, { width: COL - 14, lineGap: 1.5 }), room());
        doc.text(t, x + 14, y, { width: COL - 14, height: h, ellipsis: true, lineGap: 1.5 });
        y += h + 3;
      });
      y += 4;
    };
    return {
      section(title: string, draw: () => void) {
        if (heading(title)) draw();
        y += 4;
      },
      para,
      list,
      fit(score: number | undefined, level: Level | undefined) {
        if (score === undefined || room() < 20) return;
        doc.font("Bold").fontSize(15).fillColor(score >= 7 ? COBALT : score >= 4 ? INK : "#b91c1c").text(String(score), x, y, { continued: true, lineBreak: false });
        doc.font("Body").fontSize(9).fillColor(MUTED).text("/10  ", { continued: true });
        doc.font("Bold").fillColor(INK).text(fitWord(score), { continued: !!level });
        if (level) doc.font("Body").fillColor(LEVEL_RGB[level]).text(`   ${level} confidence`);
        y += 20;
      },
    };
  };

  const left = column(M);
  left.section("Company", () => {
    left.para(b.overview);
    if (b.numbers) left.para(b.numbers.verified ? `${b.numbers.text} (verified market data)` : b.numbers.text, b.numbers.verified ? { font: "Bold", color: INK, size: 8.5 } : {});
  });
  if (b.fit) {
    left.section("Fit", () => {
      left.fit(b.fit!.score, b.fit!.level);
      left.para(b.fit!.reason);
    });
  }
  if (b.priorities.length) left.section("Their priorities", () => left.list(b.priorities));
  if (b.painPoints.length) left.section("Their pain points", () => left.list(b.painPoints));

  const right = column(M + COL + GAP);
  const hasOutreach = b.contacts.length || b.questions.length || b.opener || b.objections.length;
  if (!hasOutreach) right.section("Outreach", () => right.para("This plan has no outreach yet. Use Write outreach on the Outreach tab.", { color: MUTED }));
  if (b.contacts.length) right.section("Who to contact", () => right.list(b.contacts));
  if (b.questions.length) right.section("Questions to ask", () => right.list(b.questions, true));
  if (b.opener) right.section("Call opener", () => right.para(b.opener!));
  if (b.objections.length) right.section("Likely objections", () => right.list(b.objections));

  // ── Footer: the sources this page cites, and how the plan was made.
  let y = FOOTER_TOP;
  doc.moveTo(M, y).lineTo(M + W, y).lineWidth(0.6).strokeColor("#e2e8f0").stroke();
  y += 6;
  const maxY = doc.page.height - 26;
  doc.font("Body").fontSize(7.5).fillColor(MUTED);
  const half = Math.ceil(b.sources.length / 2);
  b.sources.forEach((s, i) => {
    const col = i < half ? 0 : 1;
    const row = i < half ? i : i - half;
    const sy = y + row * 11;
    if (sy > maxY - 22) return;
    doc.text(pdfSafe(`[${s.id}] ${s.title} (${s.domain})`), M + col * (COL + GAP), sy, { width: COL, lineBreak: false, ellipsis: true, height: 10 });
  });
  const stats = statsLine(b.stats);
  const end = `${stats ? `${stats}. ` : ""}Made with Account Planner. Check facts against the sources.`;
  // Right under the source list, so the footer reads as one block.
  const endY = Math.min(maxY - 8, y + Math.max(1, Math.min(half, Math.floor((maxY - 22 - y) / 11) + 1)) * 11 + 4);
  doc.text(pdfSafe(end), M, endY, { width: W, lineBreak: false, ellipsis: true, height: 10 });

  doc.end();
  return done;
}
