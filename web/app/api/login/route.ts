import { z } from "zod";
import { accessRequired, checkPassword, hasAccess, isSecure, issueAccessCookie } from "@/lib/access";
import { clientIp, json, rateLimit, sameOrigin } from "@/lib/http";

export const runtime = "nodejs";

/** Lets the login page decide what to show without exposing anything sensitive. */
export async function GET(req: Request) {
  return json({ required: accessRequired(), authenticated: hasAccess(req) });
}

const Body = z.object({ password: z.string().min(1).max(200) });
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
let warned = false;

export async function POST(req: Request) {
  if (!accessRequired()) return json({ ok: true });
  if (!sameOrigin(req)) return json({ error: "Cross-site request blocked." }, 403);
  if (!warned && (process.env.ACCESS_PASSWORD?.trim().length ?? 0) < 10) {
    warned = true;
    console.warn("[access] ACCESS_PASSWORD is shorter than 10 characters. Use a long random value.");
  }

  // Throttle guessing. The per-IP limit uses a client-supplied header when behind a proxy, which a
  // direct caller could vary, so a global limit caps total attempts regardless of source.
  const perIp = rateLimit(`login:${clientIp(req)}`, 8);
  const global = rateLimit("login:all", 60, 15 * 60_000);
  if (!perIp.ok || !global.ok) {
    const retry = Math.max(perIp.retryAfter, global.retryAfter);
    return json({ error: `Too many attempts. Try again in ${retry}s.` }, 429, { "Retry-After": String(retry) });
  }

  const parsed = Body.safeParse(await req.json().catch(() => null));
  if (!parsed.success) return json({ error: "Enter the password." }, 400);

  if (!checkPassword(parsed.data.password)) {
    await sleep(500); // slows scripted guessing without hurting a person who mistyped
    return json({ error: "Incorrect password." }, 401);
  }
  return json({ ok: true }, 200, { "Set-Cookie": issueAccessCookie(isSecure(req)) });
}
