import { requireAccess } from "@/lib/access";
import { listPlans } from "@/lib/db";
import { json } from "@/lib/http";
import { resolveOwner, withOwnerCookie } from "@/lib/identity";

export const runtime = "nodejs";

export async function GET(req: Request) {
  const denied = requireAccess(req);
  if (denied) return denied;
  const owner = resolveOwner(req);
  return withOwnerCookie(json({ plans: await listPlans(owner.id) }), owner);
}
