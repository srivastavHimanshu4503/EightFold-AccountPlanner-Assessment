import { clearAccessCookie, isSecure } from "@/lib/access";
import { json, sameOrigin } from "@/lib/http";

export const runtime = "nodejs";

export async function POST(req: Request) {
  if (!sameOrigin(req)) return json({ error: "Cross-site request blocked." }, 403);
  return json({ ok: true }, 200, { "Set-Cookie": clearAccessCookie(isSecure(req)) });
}
