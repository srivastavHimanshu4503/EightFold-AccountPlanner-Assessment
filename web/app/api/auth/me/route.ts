import { requireAccess } from "@/lib/access";
import { resolveOwner, withOwnerCookie } from "@/lib/auth/principal";
import { publicUser } from "@/lib/auth/responses";
import { env } from "@/lib/env";
import { json } from "@/lib/http";

export const runtime = "nodejs";

/**
 * GET /api/auth/me. Who the browser is, and how this server is set up, so the page knows what to show.
 * Open to guests even when accounts are required: it is how the sign-in page finds out.
 */
export async function GET(req: Request) {
  const denied = requireAccess(req);
  if (denied) return denied;
  const owner = await resolveOwner(req);
  return withOwnerCookie(
    json({
      user: owner.user ? publicUser(owner.user) : null,
      requireAccount: env.requireAccount,
      registrationOpen: env.allowRegistration,
    }),
    owner,
  );
}
