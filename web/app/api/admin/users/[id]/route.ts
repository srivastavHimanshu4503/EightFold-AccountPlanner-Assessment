import { z } from "zod";
import { guard } from "@/lib/auth/guard";
import { planStore } from "@/lib/db";
import { UUID, json } from "@/lib/http";

export const runtime = "nodejs";

const Body = z
  .object({ role: z.enum(["admin", "member"]).optional(), disabled: z.boolean().optional() })
  .refine((b) => b.role !== undefined || b.disabled !== undefined, { message: "Nothing to change." });

const LAST_ADMIN = "At least one enabled administrator must remain.";

/**
 * PATCH /api/admin/users/:id  { role?, disabled? }
 * Administrators only. Disabling ends the account's sessions at once. The last enabled administrator cannot be
 * demoted or disabled (checked atomically in the database, so two administrators cannot undo each other at once).
 */
export async function PATCH(req: Request, ctx: RouteContext<"/api/admin/users/[id]">) {
  const g = await guard(req, "admin:users:write", { mutating: true });
  if (!g.ok) return g.res;
  const { id } = await ctx.params;
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);

  const parsed = Body.safeParse(await req.json().catch(() => null));
  if (!parsed.success) return json({ error: "Send { role: \"admin\" | \"member\" } and/or { disabled: true | false }." }, 400);

  const store = await planStore();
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

  const user = await store.getUser(id);
  return json({ user: user && { id: user.id, email: user.email, role: user.role, disabled: user.disabled, createdAt: user.createdAt } });
}
