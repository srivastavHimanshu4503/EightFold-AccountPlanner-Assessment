import { guard } from "@/lib/auth/guard";
import { withOwnerCookie } from "@/lib/auth/principal";
import { listPlans } from "@/lib/db";
import { json } from "@/lib/http";

export const runtime = "nodejs";

export async function GET(req: Request) {
  const g = await guard(req, "plan:list");
  if (!g.ok) return g.res;
  const owner = g.owner;
  return withOwnerCookie(json({ plans: await listPlans(owner.id) }), owner);
}
