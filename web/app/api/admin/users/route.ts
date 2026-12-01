import crypto from "node:crypto";
import { z } from "zod";
import { guard } from "@/lib/auth/guard";
import { hashPassword } from "@/lib/auth/password";
import { publicUser } from "@/lib/auth/responses";
import { normalizeEmail, passwordProblem } from "@/lib/auth/validate";
import { planStore } from "@/lib/db";
import { json } from "@/lib/http";

export const runtime = "nodejs";

/** GET /api/admin/users: every account, newest last. Administrators only. */
export async function GET(req: Request) {
  const g = await guard(req, "admin:users:read");
  if (!g.ok) return g.res;
  const users = await (await planStore()).listUsers();
  return json({ users: users.map((u) => ({ ...publicUser(u), disabled: u.disabled })) });
}

const Body = z.object({ email: z.string().max(320), password: z.string().max(1024), role: z.enum(["admin", "member"]).default("member") });

/**
 * POST /api/admin/users  { email, password, role? }
 * Creates an account on someone's behalf. This is how people join a server with sign-up closed. The administrator
 * chooses the first password and passes it on; there is no email service to send an invitation.
 */
export async function POST(req: Request) {
  const g = await guard(req, "admin:users:write", { mutating: true });
  if (!g.ok) return g.res;

  const parsed = Body.safeParse(await req.json().catch(() => null));
  if (!parsed.success) return json({ error: "Enter an email address, a password, and optionally a role." }, 400);
  const email = normalizeEmail(parsed.data.email);
  if (!email) return json({ error: "Enter a valid email address." }, 400);
  const problem = passwordProblem(parsed.data.password, email);
  if (problem) return json({ error: problem }, 400);

  const created = await (await planStore()).createUser({
    id: crypto.randomUUID(),
    email,
    passwordHash: await hashPassword(parsed.data.password),
    role: parsed.data.role,
  });
  if (!created.ok) return json({ error: "An account with this email already exists." }, 409);
  return json({ user: { ...publicUser(created.user), disabled: created.user.disabled } }, 201);
}
