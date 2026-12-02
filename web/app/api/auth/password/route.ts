import { z } from "zod";
import { guard } from "@/lib/auth/guard";
import { hashPassword, verifyPassword } from "@/lib/auth/password";
import { LOCKOUT } from "@/lib/auth/responses";
import { passwordProblem } from "@/lib/auth/validate";
import { planStore } from "@/lib/db";
import { json } from "@/lib/http";

export const runtime = "nodejs";

const Body = z.object({ currentPassword: z.string().min(1).max(1024), newPassword: z.string().max(1024) });

/**
 * POST /api/auth/password  { currentPassword, newPassword }
 *
 * Needs the current password even though the caller is signed in, so a stolen session cannot take over the account.
 * Wrong guesses count toward the same lockout as sign-in. Every other session of this account is ended; this one stays.
 */
export async function POST(req: Request) {
  const g = await guard(req, "account:update", { mutating: true });
  if (!g.ok) return g.res;
  const user = g.owner.user!; // "account:update" is only allowed for signed-in users

  const parsed = Body.safeParse(await req.json().catch(() => null));
  if (!parsed.success) return json({ error: "Enter your current password and a new one." }, 400);

  const store = await planStore();
  const record = await store.findUserByEmail(user.email);
  if (!record) return json({ error: "Account not found." }, 404);

  const now = new Date();
  if (record.lockedUntil && Date.parse(record.lockedUntil) > now.getTime()) {
    return json({ error: "Too many failed attempts. Try again later." }, 429, { "Retry-After": String(Math.ceil((Date.parse(record.lockedUntil) - now.getTime()) / 1000)) });
  }
  if (!(await verifyPassword(parsed.data.currentPassword, record.passwordHash))) {
    const res = await store.recordLoginFailure(record.id, now, LOCKOUT);
    return res.locked
      ? json({ error: "Too many failed attempts. This account is locked for 15 minutes." }, 429, { "Retry-After": String(LOCKOUT.lockMs / 1000) })
      : json({ error: "Your current password is incorrect." }, 400);
  }

  const problem = passwordProblem(parsed.data.newPassword, record.email);
  if (problem) return json({ error: problem }, 400);
  if (parsed.data.newPassword === parsed.data.currentPassword) return json({ error: "Choose a password different from the current one." }, 400);

  await store.setPassword(record.id, await hashPassword(parsed.data.newPassword), g.owner.sessionHash);
  return json({ ok: true });
}
