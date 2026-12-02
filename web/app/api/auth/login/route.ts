import { z } from "zod";
import { burnPasswordCheck, verifyPassword } from "@/lib/auth/password";
import { AUTH_LIMITS, LOCKOUT, signedIn } from "@/lib/auth/responses";
import { startSession } from "@/lib/auth/session";
import { normalizeEmail } from "@/lib/auth/validate";
import { requireAccess } from "@/lib/access";
import { planStore } from "@/lib/db";
import { clientIp, json, rateLimit, sameOrigin } from "@/lib/http";

export const runtime = "nodejs";

const Body = z.object({ email: z.string().max(320), password: z.string().min(1).max(1024) });

/** The same answer whether the email is unknown or the password is wrong, so the response does not reveal which accounts exist. */
const BAD_CREDENTIALS = () => json({ error: "Incorrect email or password." }, 401);

/**
 * POST /api/auth/login  { email, password }
 *
 * Wrong passwords are counted per account. After 5 in a row the account is locked for 15 minutes, and while it is
 * locked the password is not even checked, so guessing cannot continue. The count is stored in the database, so it
 * holds across server instances.
 */
export async function POST(req: Request) {
  const denied = requireAccess(req);
  if (denied) return denied;
  if (!sameOrigin(req)) return json({ error: "Cross-site request blocked." }, 403);

  const perIp = rateLimit(`signin:${clientIp(req)}`, AUTH_LIMITS.loginPerIp.limit, AUTH_LIMITS.loginPerIp.windowMs);
  const all = rateLimit("signin:all", AUTH_LIMITS.loginGlobal.limit, AUTH_LIMITS.loginGlobal.windowMs);
  if (!perIp.ok || !all.ok) {
    const retry = Math.max(perIp.retryAfter, all.retryAfter);
    return json({ error: `Too many attempts. Try again in ${retry}s.` }, 429, { "Retry-After": String(retry) });
  }

  const parsed = Body.safeParse(await req.json().catch(() => null));
  if (!parsed.success) return json({ error: "Enter your email and password." }, 400);
  const email = normalizeEmail(parsed.data.email);

  const store = await planStore();
  const record = email ? await store.findUserByEmail(email) : null;
  if (!record) {
    await burnPasswordCheck(parsed.data.password); // same time as a real check
    return BAD_CREDENTIALS();
  }

  const now = new Date();
  if (record.lockedUntil && Date.parse(record.lockedUntil) > now.getTime()) {
    const retry = Math.ceil((Date.parse(record.lockedUntil) - now.getTime()) / 1000);
    return json({ error: "Too many failed attempts on this account. Try again later." }, 429, { "Retry-After": String(retry) });
  }

  if (!(await verifyPassword(parsed.data.password, record.passwordHash))) {
    const res = await store.recordLoginFailure(record.id, now, LOCKOUT);
    if (res.locked) {
      return json({ error: "Too many failed attempts. This account is locked for 15 minutes." }, 429, { "Retry-After": String(LOCKOUT.lockMs / 1000) });
    }
    return BAD_CREDENTIALS();
  }

  // Said only after the password is right, so it reveals nothing to someone who does not have it.
  if (record.disabled) return json({ error: "This account is disabled. Contact an administrator." }, 403);

  await store.recordLoginSuccess(record.id, now);
  await store.purgeExpiredSessions(now); // housekeeping; cheap and keeps the table small
  const token = await startSession(store, record.id, req, now); // a new token every time: no session fixation
  return signedIn(req, { ...record, lastLoginAt: now.toISOString() }, token);
}
