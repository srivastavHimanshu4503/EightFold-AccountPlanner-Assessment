import { guard } from "@/lib/auth/guard";
import { withOwnerCookie } from "@/lib/auth/principal";
import { getPlan } from "@/lib/db";
import { UUID, json } from "@/lib/http";
import { planToCsv, planToJson } from "@/lib/export/csv";
import { planToMarkdown } from "@/lib/export/markdown";
import { planToBriefPdf } from "@/lib/export/brief-pdf";
import { planToPdf } from "@/lib/export/pdf";
import { planToPptx } from "@/lib/export/pptx";
import type { AccountPlan, ChartBundle } from "@/lib/schemas";

export const runtime = "nodejs";

type Build = (plan: AccountPlan, charts: ChartBundle) => Promise<Uint8Array> | Uint8Array;
const text = (s: string) => new TextEncoder().encode(s);

/** One entry per supported format: file extension, MIME type, and how to build the bytes. */
const FORMATS: Record<string, { mime: string; build: Build; fallback?: boolean; file?: string }> = {
  pdf: { mime: "application/pdf", build: planToPdf, fallback: true },
  // The one-page meeting brief. Still a .pdf file, named so it does not overwrite the full report.
  brief: { mime: "application/pdf", build: (p) => planToBriefPdf(p), fallback: true, file: "Meeting_Brief.pdf" },
  pptx: { mime: "application/vnd.openxmlformats-officedocument.presentationml.presentation", build: planToPptx, fallback: true },
  md: { mime: "text/markdown; charset=utf-8", build: (p) => text(planToMarkdown(p)) },
  csv: { mime: "text/csv; charset=utf-8", build: (p) => text(planToCsv(p)) },
  json: { mime: "application/json; charset=utf-8", build: (p, c) => text(planToJson(p, c)) },
};

export async function GET(req: Request, ctx: RouteContext<"/api/export/[id]">) {
  const g = await guard(req, "plan:export");
  if (!g.ok) return g.res;
  const owner = g.owner;
  const { id } = await ctx.params;
  const format = new URL(req.url).searchParams.get("format") ?? "pdf";
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);
  const spec = Object.hasOwn(FORMATS, format) ? FORMATS[format] : undefined; // own keys only: "constructor" is not a format
  if (!spec) return json({ error: `format must be one of: ${Object.keys(FORMATS).join(", ")}.` }, 400);

  const found = await getPlan(id, owner.id);
  if (!found) return withOwnerCookie(json({ error: "Plan not found." }, 404), owner);
  const { plan, charts } = found;

  try {
    const body = await spec.build(plan, charts);
    const safe = plan.company.replace(/[^A-Za-z0-9._-]+/g, "_").slice(0, 60) || "account";
    return withOwnerCookie(
      new Response(body as BodyInit, {
        headers: {
          "Content-Type": spec.mime,
          "Content-Disposition": `attachment; filename="${safe}_${spec.file ?? `Account_Plan.${format}`}"`,
          "Cache-Control": "no-store",
          "X-Content-Type-Options": "nosniff",
          "Content-Length": String(body.byteLength),
        },
      }),
      owner,
    );
  } catch (err) {
    console.error(`[export:${format}]`, err);
    return withOwnerCookie(
      json({ error: `Could not generate the ${format.toUpperCase()}. ${spec.fallback ? "The Markdown, CSV and JSON exports are still available." : ""}`.trim() }, 500),
      owner,
    );
  }
}
