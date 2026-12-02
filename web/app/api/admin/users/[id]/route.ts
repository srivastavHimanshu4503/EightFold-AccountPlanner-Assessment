import { z } from "zod";
import { guard } from "@/lib/auth/guard";
import { hashPassword } from "@/lib/auth/password";
import { passwordProblem } from "@/lib/auth/validate";
import { planStore } from "@/lib/db";
import { UUID, json } from "@/lib/http";

export const runtime = "nodejs";

const Body = z
  .object({ role: z.enum(["admin", "member"]).optional(), disabled: z.boolean().optional(), newPassword: z.string().max(1024).optional() })
  .refine((b) => b.role !== undefined || b.disabled !== undefined || b.newPassword !== undefined, { message: "Nothing to change." });

const LAST_ADMIN = "At least one enabled administrator must remain.";

/**
 * PATCH /api/admin/users/:id  { role?, disabled?, newPassword? }
 * Administrators only. Disabling ends the account's sessions at once. `newPassword` is how a forgotten password is
 * recovered without an email service: it replaces the password, clears any lockout and signs the account out everywhere,
 * so the administrator then passes the new password on. An administrator cannot use it on their own account (that would
 * let a stolen session take the account over without knowing the current password; use /api/auth/password). The last enabled administrator cannot be
 * demoted or disabled (checked atomically in the database, so two administrators cannot undo each other at once).
 */
export async function PATCH(req: Request, ctx: RouteContext<"/api/admin/users/[id]">) {
  const g = await guard(req, "admin:users:write", { mutating: true });
  if (!g.ok) return g.res;
  const { id } = await ctx.params;
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);

  const parsed = Body.safeParse(await req.json().catch(() => null));
  if (!parsed.success) return json({ error: "Send { role: \"admin\" | \"member\" }, { disabled: true | false } and/or { newPassword: \"...\" }." }, 400);

  const store = await planStore();

  // Check the password before changing anything, so a rejected request leaves the account exactly as it was.
  let passwordHash: string | undefined;
  if (parsed.data.newPassword !== undefined) {
    if (g.owner.id === id) return json({ error: "Change your own password from the Account page, which asks for the current one." }, 400);
    const target = await store.getUser(id);
    if (!target) return json({ error: "User not found." }, 404);
    const problem = passwordProblem(parsed.data.newPassword, target.email);
    if (problem) return json({ error: problem }, 400);
    passwordHash = await hashPassword(parsed.data.newPassword);
  }

  if (parsed.data.role !== undefined) {
    const r = await store.setRole(id, parsed.data.role);
    if (r === "not_found") return json({ error: "User not found." }, 404);
    if (r === "last_admin") return json({ error: LAST_ADMIN }, 409);
  }
  if (parsed.data.disabled !== undefined) {
    const r = await store.setDisabled(id, parsed.data.disabled);
    if (r === "not_found") return json({ error: "User not found." }, 404);
    if (r === "last_admin") return json({ error: LAST_ADMIN }, 409);
  }

  if (passwordHash && !(await store.setPassword(id, passwordHash))) return json({ error: "User not found." }, 404);

  const user = await store.getUser(id);
  return json({ user: user && { id: user.id, email: user.email, role: user.role, disabled: user.disabled, createdAt: user.createdAt } });
}
