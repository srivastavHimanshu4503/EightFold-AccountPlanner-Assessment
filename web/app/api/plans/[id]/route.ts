import { guard } from "@/lib/auth/guard";
import { withOwnerCookie } from "@/lib/auth/principal";
import { deletePlan, getPlan } from "@/lib/db";
import { UUID, json } from "@/lib/http";

export const runtime = "nodejs";

// A plan that belongs to someone else answers exactly like one that does not exist (404),
// so ids cannot be probed to discover what other visitors have saved.

export async function GET(req: Request, ctx: RouteContext<"/api/plans/[id]">) {
  const g = await guard(req, "plan:read");
  if (!g.ok) return g.res;
  const owner = g.owner;
  const { id } = await ctx.params;
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);
  const found = await getPlan(id, owner.id);
  return withOwnerCookie(found ? json(found) : json({ error: "Plan not found." }, 404), owner);
}

export async function DELETE(req: Request, ctx: RouteContext<"/api/plans/[id]">) {
  const g = await guard(req, "plan:delete", { mutating: true });
  if (!g.ok) return g.res;
  const owner = g.owner;
  const { id } = await ctx.params;
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);
  return withOwnerCookie((await deletePlan(id, owner.id)) ? json({ ok: true }) : json({ error: "Plan not found." }, 404), owner);
}
