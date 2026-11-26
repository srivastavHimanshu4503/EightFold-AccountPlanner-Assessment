import { requireAccess } from "@/lib/access";
import { getPlan } from "@/lib/db";
import { UUID, json } from "@/lib/http";
import { resolveOwner, withOwnerCookie } from "@/lib/identity";
import { planToMarkdown } from "@/lib/export/markdown";
import { planToPdf } from "@/lib/export/pdf";
import { planToPptx } from "@/lib/export/pptx";

export const runtime = "nodejs";

const MIME = {
  pdf: "application/pdf",
  pptx: "application/vnd.openxmlformats-officedocument.presentationml.presentation",
  md: "text/markdown; charset=utf-8",
} as const;

export async function GET(req: Request, ctx: RouteContext<"/api/export/[id]">) {
  const denied = requireAccess(req);
  if (denied) return denied;
  const { id } = await ctx.params;
  const format = new URL(req.url).searchParams.get("format") ?? "pdf";
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);
  if (format !== "pdf" && format !== "pptx" && format !== "md") return json({ error: "format must be pdf, pptx or md." }, 400);

  const owner = resolveOwner(req);
  const found = getPlan(id, owner.id);
  if (!found) return withOwnerCookie(json({ error: "Plan not found." }, 404), owner);
  const { plan, charts } = found;

  try {
    const body: Uint8Array =
      format === "pdf"
        ? await planToPdf(plan, charts)
        : format === "pptx"
          ? await planToPptx(plan, charts)
          : new TextEncoder().encode(planToMarkdown(plan));
    const safe = plan.company.replace(/[^A-Za-z0-9._-]+/g, "_").slice(0, 60) || "account";
    return new Response(body as BodyInit, {
      headers: {
        "Content-Type": MIME[format],
        "Content-Disposition": `attachment; filename="${safe}_Account_Plan.${format}"`,
        "Cache-Control": "no-store",
        "Content-Length": String(body.byteLength),
      },
    });
  } catch (err) {
    console.error(`[export:${format}]`, err);
    return json({ error: `Could not generate the ${format.toUpperCase()}. ${format !== "md" ? "The Markdown export is still available." : ""}` }, 500);
  }
}
