import { requireAccess } from "@/lib/access";
import { deletePlan, getPlan } from "@/lib/db";
import { UUID, json, sameOrigin } from "@/lib/http";
import { resolveOwner, withOwnerCookie } from "@/lib/identity";

export const runtime = "nodejs";

// A plan that belongs to someone else answers exactly like one that does not exist (404),
// so ids cannot be probed to discover what other visitors have saved.

export async function GET(req: Request, ctx: RouteContext<"/api/plans/[id]">) {
  const denied = requireAccess(req);
  if (denied) return denied;
  const { id } = await ctx.params;
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);
  const owner = resolveOwner(req);
  const found = await getPlan(id, owner.id);
  return withOwnerCookie(found ? json(found) : json({ error: "Plan not found." }, 404), owner);
}

export async function DELETE(req: Request, ctx: RouteContext<"/api/plans/[id]">) {
  const denied = requireAccess(req);
  if (denied) return denied;
  if (!sameOrigin(req)) return json({ error: "Cross-site request blocked." }, 403);
  const { id } = await ctx.params;
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);
  const owner = resolveOwner(req);
  return withOwnerCookie((await deletePlan(id, owner.id)) ? json({ ok: true }) : json({ error: "Plan not found." }, 404), owner);
}
