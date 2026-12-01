import { guard } from "@/lib/auth/guard";
import { withOwnerCookie } from "@/lib/auth/principal";
import { getPlan, getPreviousPlan } from "@/lib/db";
import { diffPlans } from "@/lib/diff";
import { UUID, json } from "@/lib/http";

export const runtime = "nodejs";

/**
 * GET /api/plans/:id/changes
 * What changed since the previous version of this plan, or since the owner's earlier plan for the same company.
 * `previous` is null when there is nothing to compare against. Like every plan route, a plan that belongs to
 * someone else answers 404.
 */
export async function GET(req: Request, ctx: RouteContext<"/api/plans/[id]/changes">) {
  const g = await guard(req, "plan:read");
  if (!g.ok) return g.res;
  const owner = g.owner;
  const { id } = await ctx.params;
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);
  const current = await getPlan(id, owner.id);
  if (!current) return withOwnerCookie(json({ error: "Plan not found." }, 404), owner);

  const prev = await getPreviousPlan(id, owner.id);
  if (!prev) return withOwnerCookie(json({ previous: null }), owner);

  return withOwnerCookie(
    json({
      previous: { kind: prev.kind, version: prev.plan.version, savedAt: prev.savedAt, company: prev.plan.company },
      diff: diffPlans({ plan: prev.plan, charts: prev.charts }, { plan: current.plan, charts: current.charts }),
    }),
    owner,
  );
}
