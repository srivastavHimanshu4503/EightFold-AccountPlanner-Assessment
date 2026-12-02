import crypto from "node:crypto";
import { guard } from "@/lib/auth/guard";
import { withOwnerCookie } from "@/lib/auth/principal";
import { planStore } from "@/lib/db";
import { env } from "@/lib/env";
import { UUID, json } from "@/lib/http";
import type { Share } from "@/lib/store/types";

export const runtime = "nodejs";

// A share link is a capability: whoever has the URL can read the plan, with no account. So the token is 256 random
// bits, only the plan's owner can make or end one, and a plan that is not yours answers 404 like everywhere else.

/** The link as the owner sees it. The path is relative: the browser knows which host it is on. */
const view = (s: Share) => ({ path: `/s/${s.token}`, createdAt: s.createdAt, expiresAt: s.expiresAt });
const disabled = () => json({ error: "Sharing is turned off on this server (ALLOW_SHARING=false)." }, 403);

/** GET /api/plans/:id/share. The plan's current link, or null. */
export async function GET(req: Request, ctx: RouteContext<"/api/plans/[id]/share">) {
  const g = await guard(req, "plan:share");
  if (!g.ok) return g.res;
  const { id } = await ctx.params;
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);
  const store = await planStore();
  if (!(await store.getPlan(id, g.owner.id))) return withOwnerCookie(json({ error: "Plan not found." }, 404), g.owner);
  const share = env.allowSharing ? await store.getShare(id, g.owner.id) : null;
  return withOwnerCookie(json({ share: share ? view(share) : null, enabled: env.allowSharing }), g.owner);
}

/** POST /api/plans/:id/share. Makes a new link. Any earlier link for this plan stops working. */
export async function POST(req: Request, ctx: RouteContext<"/api/plans/[id]/share">) {
  const g = await guard(req, "plan:share", { mutating: true });
  if (!g.ok) return g.res;
  const { id } = await ctx.params;
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);
  if (!env.allowSharing) return disabled();
  const share = await (await planStore()).createShare(id, g.owner.id, crypto.randomBytes(32).toString("base64url"));
  if (!share) return withOwnerCookie(json({ error: "Plan not found." }, 404), g.owner);
  return withOwnerCookie(json({ share: view(share) }, 201), g.owner);
}

/** DELETE /api/plans/:id/share. Ends the link at once. */
export async function DELETE(req: Request, ctx: RouteContext<"/api/plans/[id]/share">) {
  const g = await guard(req, "plan:share", { mutating: true });
  if (!g.ok) return g.res;
  const { id } = await ctx.params;
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);
  await (await planStore()).deleteShare(id, g.owner.id);
  return withOwnerCookie(json({ ok: true }), g.owner);
}
