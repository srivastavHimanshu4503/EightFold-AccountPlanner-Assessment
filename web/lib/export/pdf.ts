/**
 * Unicode-safe PDF export (pdfkit + bundled DejaVu fonts).
 * Characters the font cannot draw are replaced instead of crashing the export.
 */
import path from "node:path";
import PDFDocument from "pdfkit";
import * as fontkit from "fontkit";
import { SCORE_DIMENSIONS, SECTION_KEYS, SECTION_TITLES, type AccountPlan, type ChartBundle, type Level } from "@/lib/schemas";

const FONT_DIR = path.join(process.cwd(), "assets", "fonts");
const REGULAR = path.join(FONT_DIR, "DejaVuSans.ttf");
const BOLD = path.join(FONT_DIR, "DejaVuSans-Bold.ttf");
/** The bundled fonts, for other PDF exports (the one-page brief). */
export const PDF_FONTS = { REGULAR, BOLD } as const;

const g = globalThis as unknown as { __pdfFont?: { hasGlyphForCodePoint(cp: number): boolean } };
function font() {
  return (g.__pdfFont ??= fontkit.openSync(REGULAR) as unknown as { hasGlyphForCodePoint(cp: number): boolean });
}

const REPLACE: Record<string, string> = {
  "\u2705": "[ok]", "\u274c": "[x]", "\u26a0": "(!)", "\ufe0f": "", "\u200d": "",
  "\u3010": "[", "\u3011": "]",
};
const LONG_TOKEN = /(\S{40})(?=\S)/g;

export function pdfSafe(value: unknown): string {
  let text = value == null ? "" : typeof value === "object" ? JSON.stringify(value) : String(value);
  for (const [k, v] of Object.entries(REPLACE)) text = text.split(k).join(v);
  const f = font();
  let out = "";
  for (const ch of text) {
    const cp = ch.codePointAt(0)!;
    out += ch === "\n" || ch === "\t" || f.hasGlyphForCodePoint(cp) ? ch : "?";
  }
  return out.replace(LONG_TOKEN, "$1 ");
}

const LEVEL_RGB: Record<Level, string> = { HIGH: "#0a8f4d", MEDIUM: "#b97a00", LOW: "#c0392b" };

export async function planToPdf(plan: AccountPlan, charts: ChartBundle): Promise<Buffer> {
  // `font` avoids pdfkit loading its built-in Helvetica metrics.
  const doc = new PDFDocument({ size: "A4", margin: 48, bufferPages: true, font: REGULAR, info: { Title: `Account plan: ${plan.company}`, Author: "Account Planner" } });
  doc.registerFont("Body", REGULAR);
  doc.registerFont("Bold", BOLD);

  const chunks: Buffer[] = [];
  doc.on("data", (c: Buffer) => chunks.push(c));
  const done = new Promise<Buffer>((resolve, reject) => {
    doc.on("end", () => resolve(Buffer.concat(chunks)));
    doc.on("error", reject);
  });

  const W = doc.page.width - doc.page.margins.left - doc.page.margins.right;
  const X = doc.page.margins.left;
  const ensure = (h: number) => {
    if (doc.y + h > doc.page.height - doc.page.margins.bottom - 10) doc.addPage();
  };

  // Header band
  doc.rect(0, 0, doc.page.width, 92).fill("#14145a");
  doc.fillColor("#ffffff").font("Bold").fontSize(21).text(pdfSafe(`Account plan: ${plan.company}`).slice(0, 70), X, 28, { width: W });
  doc.font("Body").fontSize(10).fillColor("#cfd3ff").text(pdfSafe(`Goal: ${plan.goal}`).slice(0, 160), X, 60, { width: W });
  doc.y = 110;

  const meta = [plan.ticker && `Ticker ${plan.ticker}`, `Updated ${plan.updatedAt.slice(0, 10)}`, `v${plan.version}`].filter(Boolean).join("   ·   ");
  doc.fillColor("#6b7280").fontSize(9).text(pdfSafe(meta), X, doc.y, { width: W });
  doc.moveDown(0.6);

  for (const w of plan.warnings ?? []) {
    ensure(34);
    const y = doc.y;
    doc.font("Body").fontSize(9);
    const h = doc.heightOfString(pdfSafe(w), { width: W - 16 }) + 10;
    doc.roundedRect(X, y, W, h, 4).fill("#fff7e6");
    doc.fillColor("#8a5a00").text(pdfSafe(w), X + 8, y + 5, { width: W - 16 });
    doc.y = y + h + 4;
  }
  doc.moveDown(0.4);

  const heading = (title: string, level?: Level) => {
    ensure(48);
    const y = doc.y;
    doc.rect(X, y, W, 22).fill("#ececfb");
    doc.fillColor("#14145a").font("Bold").fontSize(12).text(pdfSafe(title), X + 8, y + 5, { width: W - 90 });
    if (level) doc.fillColor(LEVEL_RGB[level]).fontSize(9).text(level, X, y + 7, { width: W - 8, align: "right" });
    doc.y = y + 28;
    doc.fillColor("#1f2937").font("Body").fontSize(10);
  };
  const para = (text: string) => doc.fillColor("#1f2937").font("Body").fontSize(10).text(pdfSafe(text), X, doc.y, { width: W, lineGap: 2 });
  const bullet = (text: string, bold?: string) => {
    ensure(24);
    const y = doc.y;
    doc.fillColor("#14145a").text("\u2022", X + 4, y, { width: 10 });
    const body = bold ? `${bold}: ${text}` : text;
    doc.fillColor("#1f2937").font("Body").fontSize(10).text(pdfSafe(body), X + 18, y, { width: W - 18, lineGap: 2 });
    doc.moveDown(0.25);
  };

  for (const key of SECTION_KEYS) {
    const value = plan[key];
    if (!value || (Array.isArray(value) && !value.length)) continue;
    heading(SECTION_TITLES[key], plan.confidence?.[key]?.level);
    if (key === "competitors") {
      for (const c of plan.competitors ?? []) bullet(c.differentiation, c.name);
    } else if (key === "key_executives") {
      for (const e of plan.key_executives ?? []) bullet(`${e.title}${e.relevance ? ` - ${e.relevance}` : ""}`, e.name);
    } else if (Array.isArray(value)) {
      for (const item of value as string[]) bullet(item);
    } else {
      para(String(value));
    }
    if (key === "financial_snapshot" && charts.annual?.rows.length) {
      doc.moveDown(0.5);
      drawAnnualBars(doc, charts, X, W, ensure);
    }
    if (key === "competitors" && charts.radar) {
      doc.moveDown(0.5);
      drawScoreTable(doc, charts, X, W, ensure);
    }
    doc.moveDown(0.8);
  }

  if (plan.sources.length) {
    heading("Sources");
    doc.fontSize(8.5);
    for (const s of plan.sources) {
      ensure(18);
      doc.fillColor("#1d4ed8").font("Body").text(pdfSafe(`[${s.id}] ${s.title} (${s.domain})`), X, doc.y, { width: W, link: s.url, underline: false });
      doc.moveDown(0.15);
    }
  }

  // Footer with page numbers on every page.
  const range = doc.bufferedPageRange();
  for (let i = 0; i < range.count; i++) {
    doc.switchToPage(range.start + i);
    doc.fillColor("#9ca3af").font("Body").fontSize(8);
    doc.text(`Page ${i + 1} of ${range.count}`, X, doc.page.height - 34, { width: W, align: "center", lineBreak: false });
  }
  doc.end();
  return done;
}

function drawAnnualBars(doc: PDFKit.PDFDocument, charts: ChartBundle, X: number, W: number, ensure: (h: number) => void) {
  const rows = charts.annual!.rows.filter((r) => r.revenue !== undefined);
  if (!rows.length) return;
  ensure(130);
  const top = doc.y;
  const max = Math.max(...rows.map((r) => r.revenue ?? 0));
  const barW = Math.min(46, (W - 20) / rows.length - 12);
  doc.font("Bold").fontSize(9).fillColor("#14145a").text(`Annual revenue (${charts.annual!.currency})`, X, top);
  const baseY = top + 108;
  rows.forEach((r, i) => {
    const h = Math.max(2, ((r.revenue ?? 0) / max) * 78);
    const x = X + 10 + i * (barW + 12);
    doc.rect(x, baseY - h, barW, h).fill("#4f46e5");
    doc.fillColor("#374151").font("Body").fontSize(7.5).text(`${((r.revenue ?? 0) / 1e9).toFixed(1)}B`, x - 6, baseY - h - 11, { width: barW + 12, align: "center", lineBreak: false });
    doc.text(r.year, x - 6, baseY + 3, { width: barW + 12, align: "center", lineBreak: false });
  });
  doc.y = baseY + 18;
}

function drawScoreTable(doc: PDFKit.PDFDocument, charts: ChartBundle, X: number, W: number, ensure: (h: number) => void) {
  const radar = charts.radar!;
  ensure(30 + radar.series.length * 16);
  doc.font("Bold").fontSize(9).fillColor("#14145a").text("Relative scores, 0-10 (analyst estimates)", X, doc.y);
  doc.moveDown(0.3);
  const nameW = 130;
  const colW = (W - nameW) / SCORE_DIMENSIONS.length;
  let y = doc.y;
  doc.font("Bold").fontSize(7.5).fillColor("#6b7280");
  SCORE_DIMENSIONS.forEach((d, i) => doc.text(d.label, X + nameW + i * colW, y, { width: colW, align: "center", lineBreak: false }));
  y += 12;
  radar.series.forEach((s) => {
    doc.font(s.isTarget ? "Bold" : "Body").fontSize(8.5).fillColor(s.isTarget ? "#4f46e5" : "#1f2937").text(pdfSafe(s.name).slice(0, 26), X, y, { width: nameW, lineBreak: false });
    s.values.forEach((v, i) => doc.font("Body").text(v.toFixed(1), X + nameW + i * colW, y, { width: colW, align: "center", lineBreak: false }));
    y += 14;
  });
  doc.y = y + 4;
}
