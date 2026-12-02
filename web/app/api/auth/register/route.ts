import crypto from "node:crypto";
import { z } from "zod";
import { hashPassword } from "@/lib/auth/password";
import { AUTH_LIMITS, signedIn } from "@/lib/auth/responses";
import { startSession } from "@/lib/auth/session";
import { normalizeEmail, passwordProblem } from "@/lib/auth/validate";
import { requireAccess } from "@/lib/access";
import { planStore } from "@/lib/db";
import { env } from "@/lib/env";
import { clientIp, json, rateLimit, sameOrigin } from "@/lib/http";
import { readGuestId } from "@/lib/identity";

export const runtime = "nodejs";

const Body = z.object({ email: z.string().max(320), password: z.string().max(1024) });

/**
 * POST /api/auth/register  { email, password }
 *
 * Creates an account and signs it in. If this browser already has a guest identity, the new account takes over
 * that id, so everything the visitor made as a guest (saved plans, conversation memory) is theirs from the start.
 */
export async function POST(req: Request) {
  const denied = requireAccess(req);
  if (denied) return denied;
  if (!sameOrigin(req)) return json({ error: "Cross-site request blocked." }, 403);

  const perIp = rateLimit(`register:${clientIp(req)}`, AUTH_LIMITS.registerPerIp.limit, AUTH_LIMITS.registerPerIp.windowMs);
  const all = rateLimit("register:all", AUTH_LIMITS.registerGlobal.limit, AUTH_LIMITS.registerGlobal.windowMs);
  if (!perIp.ok || !all.ok) {
    const retry = Math.max(perIp.retryAfter, all.retryAfter);
    return json({ error: `Too many sign-ups. Try again in ${Math.ceil(retry / 60)} min.` }, 429, { "Retry-After": String(retry) });
  }

  const parsed = Body.safeParse(await req.json().catch(() => null));
  if (!parsed.success) return json({ error: "Enter an email address and a password." }, 400);
  const email = normalizeEmail(parsed.data.email);
  if (!email) return json({ error: "Enter a valid email address." }, 400);
  const problem = passwordProblem(parsed.data.password, email);
  if (problem) return json({ error: problem }, 400);

  const isAdmin = env.adminEmails.includes(email);
  if (!env.allowRegistration && !isAdmin) return json({ error: "Sign-up is closed. Ask an administrator to create your account." }, 403);

  const store = await planStore();
  const passwordHash = await hashPassword(parsed.data.password);

  // Keep the guest id unless it already belongs to an account (someone who signed out and is registering a second one).
  const guest = readGuestId(req);
  let id = guest && !(await store.getUser(guest)) ? guest : crypto.randomUUID();
  let created = await store.createUser({ id, email, passwordHash, role: isAdmin ? "admin" : "member" });
  if (!created.ok && created.reason === "id_taken") {
    id = crypto.randomUUID();
    created = await store.createUser({ id, email, passwordHash, role: isAdmin ? "admin" : "member" });
  }
  if (!created.ok) return json({ error: "An account with this email already exists. Sign in instead." }, 409);

  const now = new Date();
  await store.recordLoginSuccess(created.user.id, now); // signing up is a sign-in: the admin list should not say "never"
  const token = await startSession(store, created.user.id, req, now);
  return signedIn(req, { ...created.user, lastLoginAt: now.toISOString() }, token, 201);
}
