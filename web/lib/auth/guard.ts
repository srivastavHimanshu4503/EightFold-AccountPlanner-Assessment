/**
 * The one entry point every API route uses to decide whether a request may proceed.
 *
 * Order matters and is the same everywhere:
 *   1. the optional shared password (ACCESS_PASSWORD)            -> 401
 *   2. cross-site check, for requests that change something     -> 403
 *   3. who is this (account, or guest)                           -> never fails
 *   4. is that principal allowed this action (lib/auth/policy)   -> 401 sign in / 403 not permitted
 */
import { requireAccess } from "@/lib/access";
import { env } from "@/lib/env";
import { json, sameOrigin } from "@/lib/http";
import { authorize, type Action } from "./policy";
import { principalOf, resolveOwner, type Owner } from "./principal";

export type Guarded = { ok: true; owner: Owner } | { ok: false; res: Response };

export async function guard(req: Request, action: Action, opts: { mutating?: boolean } = {}): Promise<Guarded> {
  const denied = requireAccess(req);
  if (denied) return { ok: false, res: denied };
  if (opts.mutating && !sameOrigin(req)) return { ok: false, res: json({ error: "Cross-site request blocked." }, 403) };

  const owner = await resolveOwner(req);
  const decision = authorize(principalOf(owner), action, { requireAccount: env.requireAccount });
  if (!decision.allow) {
    return { ok: false, res: json({ error: decision.error, ...(decision.signIn ? { signIn: true, accountRequired: true } : {}) }, decision.status) };
  }
  return { ok: true, owner };
}
