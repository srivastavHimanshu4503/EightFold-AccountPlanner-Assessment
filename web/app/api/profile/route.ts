import { guard } from "@/lib/auth/guard";
import { withOwnerCookie } from "@/lib/auth/principal";
import { planStore } from "@/lib/db";
import { json } from "@/lib/http";
import { SellerProfileSchema } from "@/lib/profile";

export const runtime = "nodejs";

/** GET /api/profile. What this visitor sells: the profile every new plan is written against, or null. */
export async function GET(req: Request) {
  const g = await guard(req, "profile:read");
  if (!g.ok) return g.res;
  const found = await (await planStore()).getProfile(g.owner.id);
  return withOwnerCookie(json({ profile: found?.profile ?? null, updatedAt: found?.updatedAt ?? null }), g.owner);
}

/** PUT /api/profile  { company?, product, idealCustomer?, problems?, differentiators?, competitors?, proof? } */
export async function PUT(req: Request) {
  const g = await guard(req, "profile:write", { mutating: true });
  if (!g.ok) return g.res;
  const body = await req.json().catch(() => null);
  const parsed = SellerProfileSchema.safeParse(body);
  if (!parsed.success) {
    const first = parsed.error.issues[0];
    const field = first?.path.join(".") || "profile";
    const message = first?.code === "too_big" ? `${field} is too long.` : (first?.message ?? "Invalid profile.");
    return withOwnerCookie(json({ error: message, field }, 400), g.owner);
  }
  await (await planStore()).saveProfile(g.owner.id, parsed.data);
  return withOwnerCookie(json({ profile: parsed.data }), g.owner);
}

/** DELETE /api/profile. Plans written from now on are general again. */
export async function DELETE(req: Request) {
  const g = await guard(req, "profile:write", { mutating: true });
  if (!g.ok) return g.res;
  await (await planStore()).deleteProfile(g.owner.id);
  return withOwnerCookie(json({ ok: true }), g.owner);
}
