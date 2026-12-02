/**
 * Who is making this request: a signed-in user, or a guest. Everything that reads the database lives here, apart from
 * lib/identity.ts, because proxy.ts imports that file and must not pull in a database driver.
 */
import { planStore } from "@/lib/db";
import { issueGuest, readGuestId } from "@/lib/identity";
import type { User } from "@/lib/store/types";
import { loadSession } from "./session";
import type { Principal } from "./policy";

export interface Owner {
  /** The id plans and conversations are filed under: the account id for a signed-in user, the guest id otherwise. */
  id: string;
  /** A Set-Cookie value to attach to the response when a new guest identity was issued. */
  setCookie?: string;
  /** Set when a valid session identifies an account. */
  user?: User;
  /** Hash of the session token in use (to end or keep it). */
  sessionHash?: string;
}

export const principalOf = (o: Owner): Principal => (o.user ? { kind: "user", id: o.user.id, role: o.user.role } : { kind: "guest", id: o.id });

/**
 * A signed-in account wins. Otherwise the request is a guest, identified by its signed cookie. A guest cookie whose id
 * now belongs to an account is not honoured, even though its signature is valid: otherwise signing out (or an expired
 * session, or an administrator disabling the account) would leave that browser able to open the account's plans.
 */
export async function resolveOwner(req: Request): Promise<Owner> {
  const store = await planStore();
  const session = await loadSession(store, req);
  if (session) return { id: session.user.id, user: session.user, sessionHash: session.tokenHash };

  const guestId = readGuestId(req);
  if (guestId && !(await store.getUser(guestId))) return { id: guestId };

  const fresh = issueGuest(req);
  return { id: fresh.id, setCookie: fresh.setCookie };
}

/** Adds the cookie for a newly issued guest identity to a response. */
export function withOwnerCookie(res: Response, owner: Owner): Response {
  if (owner.setCookie) res.headers.append("Set-Cookie", owner.setCookie);
  return res;
}
