import { requireAccess, isSecure } from "@/lib/access";
import { clearSessionCookie, endSession } from "@/lib/auth/session";
import { planStore } from "@/lib/db";
import { json, sameOrigin } from "@/lib/http";

export const runtime = "nodejs";

/** POST /api/auth/logout. Ends the session on the server (not just in the browser) and always answers 200. */
export async function POST(req: Request) {
  const denied = requireAccess(req);
  if (denied) return denied;
  if (!sameOrigin(req)) return json({ error: "Cross-site request blocked." }, 403);
  await endSession(await planStore(), req);
  return json({ ok: true }, 200, { "Set-Cookie": clearSessionCookie(isSecure(req)) });
}
