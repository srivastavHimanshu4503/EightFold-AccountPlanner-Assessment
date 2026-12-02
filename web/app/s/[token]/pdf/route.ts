import { planToBriefPdf } from "@/lib/export/brief-pdf";
import { planStore } from "@/lib/db";
import { env } from "@/lib/env";
import { json } from "@/lib/http";
import { isShareToken } from "@/lib/share";

export const runtime = "nodejs";

/** GET /s/:token/pdf. The shared plan's one-page brief as a PDF. Same rules as the page: no account, 404 for any bad link. */
export async function GET(_req: Request, ctx: RouteContext<"/s/[token]/pdf">) {
  const { token } = await ctx.params;
  const found = env.allowSharing && isShareToken(token) ? await (await planStore()).openShare(token) : null;
  if (!found) return json({ error: "This link is not available." }, 404, { "X-Robots-Tag": "noindex" });
  const body = await planToBriefPdf(found.plan);
  const safe = found.plan.company.replace(/[^A-Za-z0-9._-]+/g, "_").slice(0, 60) || "account";
  return new Response(body as BodyInit, {
    headers: {
      "Content-Type": "application/pdf",
      "Content-Disposition": `attachment; filename="${safe}_Meeting_Brief.pdf"`,
      "Content-Length": String(body.byteLength),
      "Cache-Control": "private, no-store",
      "X-Content-Type-Options": "nosniff",
      "X-Robots-Tag": "noindex",
      "Referrer-Policy": "no-referrer",
    },
  });
}
