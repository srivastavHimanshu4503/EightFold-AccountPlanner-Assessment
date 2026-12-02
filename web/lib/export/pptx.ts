/** PowerPoint export with native (editable) charts. */
import PptxGenJS from "pptxgenjs";
import { SECTION_TITLES, type AccountPlan, type ChartBundle } from "@/lib/schemas";

const INK = "14145A";
const ACCENT = "4F46E5";
const MUTED = "6B7280";
const SERIES = ["4F46E5", "0EA5E9", "F59E0B", "10B981"];

const clip = (s: string | undefined, n: number) => {
  const t = (s ?? "").replace(/\s+/g, " ").trim();
  return t.length > n ? `${t.slice(0, n - 1)}…` : t;
};

export async function planToPptx(plan: AccountPlan, charts: ChartBundle): Promise<Buffer> {
  const pptx = new PptxGenJS();
  pptx.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
  pptx.title = `Account plan: ${plan.company}`;
  pptx.author = "Account Planner";

  const header = (slide: PptxGenJS.Slide, title: string) => {
    slide.addShape("rect", { x: 0, y: 0, w: 13.33, h: 0.9, fill: { color: INK } });
    slide.addText(title, { x: 0.5, y: 0.12, w: 12.3, h: 0.66, fontSize: 24, bold: true, color: "FFFFFF", fontFace: "Calibri" });
    slide.addText(`${plan.company}  ·  ${plan.goal}`.slice(0, 120), { x: 0.5, y: 7.05, w: 11, h: 0.3, fontSize: 9, color: MUTED });
  };
  const bullets = (items: string[], opts: { x: number; y: number; w: number; h: number; size?: number }) =>
    ({ text: items.map((t) => ({ text: clip(t, 230), options: { bullet: true, breakLine: true } })), opts: { ...opts, fontSize: opts.size ?? 15, color: "1F2937", valign: "top" as const, paraSpaceAfter: 6 } });
  const addBullets = (slide: PptxGenJS.Slide, items: string[], opts: { x: number; y: number; w: number; h: number; size?: number }) => {
    const b = bullets(items, opts);
    slide.addText(b.text, b.opts);
  };

  // 1. Title
  const s1 = pptx.addSlide();
  s1.background = { color: INK };
  s1.addText("STRATEGIC ACCOUNT PLAN", { x: 0.8, y: 1.6, w: 11.5, h: 0.5, fontSize: 16, color: "A5B4FC", bold: true, charSpacing: 4 });
  s1.addText(plan.company, { x: 0.8, y: 2.2, w: 11.5, h: 1.3, fontSize: 54, bold: true, color: "FFFFFF" });
  s1.addText(`Goal: ${clip(plan.goal, 140)}`, { x: 0.8, y: 3.7, w: 11.5, h: 0.8, fontSize: 20, color: "E0E7FF" });
  s1.addText(`${plan.updatedAt.slice(0, 10)}${plan.ticker ? `  ·  ${plan.ticker}` : ""}`, { x: 0.8, y: 6.4, w: 8, h: 0.4, fontSize: 12, color: "A5B4FC" });

  // 2. Overview + verified metrics
  const s2 = pptx.addSlide();
  header(s2, "Company overview");
  s2.addText(clip(plan.company_overview, 700), { x: 0.5, y: 1.2, w: 7.6, h: 3.2, fontSize: 16, color: "1F2937", valign: "top" });
  s2.addText("Financial snapshot", { x: 8.5, y: 1.2, w: 4.3, h: 0.4, fontSize: 14, bold: true, color: ACCENT });
  s2.addText(clip((plan.financial_snapshot ?? "").split("\n")[0], 260), { x: 8.5, y: 1.65, w: 4.3, h: 2.8, fontSize: 13, color: "1F2937", valign: "top" });
  if (plan.market_revenue) {
    s2.addText("Market size", { x: 0.5, y: 4.7, w: 12, h: 0.4, fontSize: 14, bold: true, color: ACCENT });
    s2.addText(clip(plan.market_revenue, 360), { x: 0.5, y: 5.15, w: 12.3, h: 1.6, fontSize: 14, color: "1F2937", valign: "top" });
  }

  // 3. Financial charts (public companies only)
  if (charts.priceHistory || charts.annual) {
    const s3 = pptx.addSlide();
    header(s3, "Financial performance");
    if (charts.priceHistory) {
      const pts = charts.priceHistory.points;
      s3.addChart("line", [{ name: `${charts.priceHistory.ticker} close`, labels: pts.map((p) => p.date), values: pts.map((p) => p.close) }], {
        x: 0.5, y: 1.2, w: charts.annual ? 6.4 : 12.3, h: 5.5, chartColors: [ACCENT], lineSize: 2, lineDataSymbol: "none",
        showTitle: true, title: `Share price (${charts.priceHistory.currency}), 5 years`, titleFontSize: 13, catAxisLabelFontSize: 9, valAxisLabelFontSize: 9, showLegend: false,
        catAxisLabelFrequency: "6",
      } as PptxGenJS.IChartOpts);
    }
    if (charts.annual) {
      const rows = charts.annual.rows;
      const data = [{ name: "Revenue", labels: rows.map((r) => r.year), values: rows.map((r) => Math.round(((r.revenue ?? 0) / 1e9) * 10) / 10) }];
      if (rows.some((r) => r.netIncome !== undefined)) {
        data.push({ name: "Net income", labels: rows.map((r) => r.year), values: rows.map((r) => Math.round(((r.netIncome ?? 0) / 1e9) * 10) / 10) });
      }
      s3.addChart("bar", data, {
        x: charts.priceHistory ? 7.1 : 0.5, y: 1.2, w: charts.priceHistory ? 5.7 : 12.3, h: 5.5, chartColors: [ACCENT, "10B981"], barGrouping: "clustered",
        showTitle: true, title: `Annual revenue and net income (${charts.annual.currency} B)`, titleFontSize: 13, showLegend: true, legendPos: "b",
        showValue: true, dataLabelFontSize: 9, catAxisLabelFontSize: 10, valAxisLabelFontSize: 9,
      } as PptxGenJS.IChartOpts);
    }
  }

  // 4. Competitive landscape
  const s4 = pptx.addSlide();
  header(s4, "Competitive landscape");
  const comps = plan.competitors ?? [];
  s4.addTable(
    [
      [
        { text: "Competitor", options: { bold: true, color: "FFFFFF", fill: { color: INK } } },
        { text: "How they differ", options: { bold: true, color: "FFFFFF", fill: { color: INK } } },
      ],
      ...comps.slice(0, 6).map((c) => [{ text: clip(c.name, 40), options: { bold: true } }, { text: clip(c.differentiation, 200) }]),
    ],
    { x: 0.5, y: 1.2, w: charts.radar ? 6.6 : 12.3, colW: charts.radar ? [1.9, 4.7] : [3, 9.3], fontSize: 11, border: { type: "solid", color: "E5E7EB", pt: 0.5 }, valign: "top" },
  );
  if (charts.radar) {
    s4.addChart("radar", charts.radar.series.map((s) => ({ name: s.name, labels: charts.radar!.dimensions, values: s.values })), {
      x: 7.3, y: 1.1, w: 5.6, h: 5.7, chartColors: SERIES, radarStyle: "marker", showLegend: true, legendPos: "b", legendFontSize: 10,
      showTitle: true, title: "Relative strength, 0-10 (analyst estimates)", titleFontSize: 12,
    } as PptxGenJS.IChartOpts);
  }

  // 5. People and priorities
  const s5 = pptx.addSlide();
  header(s5, "Key executives and strategic priorities");
  s5.addText("Key executives", { x: 0.5, y: 1.1, w: 6, h: 0.4, fontSize: 15, bold: true, color: ACCENT });
  addBullets(s5, (plan.key_executives ?? []).slice(0, 6).map((e) => `${e.name}, ${e.title}${e.relevance ? `: ${e.relevance}` : ""}`), { x: 0.5, y: 1.55, w: 6, h: 5.2, size: 13 });
  s5.addText("Strategic priorities", { x: 6.9, y: 1.1, w: 6, h: 0.4, fontSize: 15, bold: true, color: ACCENT });
  addBullets(s5, plan.strategic_priorities ?? [], { x: 6.9, y: 1.55, w: 5.9, h: 5.2, size: 13 });

  // 6. Pain points + value proposition
  const s6 = pptx.addSlide();
  header(s6, "Pain points and value proposition");
  s6.addText("Pain points", { x: 0.5, y: 1.1, w: 6, h: 0.4, fontSize: 15, bold: true, color: ACCENT });
  addBullets(s6, plan.pain_points ?? [], { x: 0.5, y: 1.55, w: 6.1, h: 5.2, size: 13 });
  s6.addShape("roundRect", { x: 6.9, y: 1.1, w: 5.9, h: 5.6, fill: { color: "EEF2FF" }, rectRadius: 0.1 });
  s6.addText("Value proposition", { x: 7.1, y: 1.25, w: 5.5, h: 0.4, fontSize: 15, bold: true, color: ACCENT });
  s6.addText(clip(plan.value_proposition, 600), { x: 7.1, y: 1.75, w: 5.5, h: 4.8, fontSize: 15, color: "1F2937", valign: "top" });

  // 7. Action plan
  const s7 = pptx.addSlide();
  header(s7, "Recommended action plan");
  (plan.action_plan ?? []).slice(0, 6).forEach((a, i) => {
    const y = 1.2 + i * 0.9;
    s7.addShape("ellipse", { x: 0.5, y, w: 0.6, h: 0.6, fill: { color: ACCENT } });
    s7.addText(String(i + 1), { x: 0.5, y, w: 0.6, h: 0.6, align: "center", valign: "middle", fontSize: 16, bold: true, color: "FFFFFF" });
    s7.addText(clip(a, 200), { x: 1.3, y: y - 0.05, w: 11.4, h: 0.75, fontSize: 15, color: "1F2937", valign: "middle" });
  });

  // 7b. Outreach: only when the plan has it (plans made before it existed do not).
  if (plan.contacts?.length || plan.discovery_questions?.length) {
    const so = pptx.addSlide();
    header(so, plan.fit_score === undefined ? "Outreach" : `Outreach (fit ${plan.fit_score}/10)`);
    so.addText("Who to contact", { x: 0.5, y: 1.1, w: 6, h: 0.4, fontSize: 15, bold: true, color: ACCENT });
    addBullets(so, (plan.contacts ?? []).slice(0, 5), { x: 0.5, y: 1.55, w: 6, h: 5.2, size: 12 });
    so.addText("Discovery questions", { x: 6.9, y: 1.1, w: 6, h: 0.4, fontSize: 15, bold: true, color: ACCENT });
    addBullets(so, (plan.discovery_questions ?? []).slice(0, 6), { x: 6.9, y: 1.55, w: 5.9, h: 5.2, size: 12 });
  }

  // 8. Confidence + sources
  const s8 = pptx.addSlide();
  header(s8, "Data confidence and sources");
  const keys = charts.confidence.sections;
  s8.addTable(
    [
      [{ text: "Section", options: { bold: true, color: "FFFFFF", fill: { color: INK } } }, { text: "Confidence", options: { bold: true, color: "FFFFFF", fill: { color: INK } } }],
      ...keys.map((k) => [{ text: SECTION_TITLES[k.key as keyof typeof SECTION_TITLES] ?? k.title }, { text: k.level, options: { bold: true, color: k.level === "HIGH" ? "0A8F4D" : k.level === "MEDIUM" ? "B97A00" : "C0392B" } }]),
    ],
    { x: 0.5, y: 1.2, w: 5, colW: [3.3, 1.7], fontSize: 11, border: { type: "solid", color: "E5E7EB", pt: 0.5 } },
  );
  // Slides cite [n] in their text, so list sources by the same ids, cited ones first, and never drop one that is cited.
  const cited = new Set(Object.values(plan.citations ?? {}).flat());
  const ordered = [...plan.sources].sort((a, b) => Number(cited.has(b.id)) - Number(cited.has(a.id)) || a.id - b.id);
  const shown = ordered.filter((s) => cited.has(s.id)).concat(ordered.filter((s) => !cited.has(s.id))).slice(0, Math.max(10, [...cited].length));
  addBullets(s8, shown.map((s) => `[${s.id}] ${s.title} (${s.domain})`), { x: 6, y: 1.2, w: 6.9, h: 5.5, size: 10 });

  return (await pptx.write({ outputType: "nodebuffer" })) as Buffer;
}
