import { isSecure } from "@/lib/access";
import { json } from "@/lib/http";
import type { User } from "@/lib/store/types";
import { sessionCookie } from "./session";

/** What the browser may know about an account. Never the hash, the lockout state or the session. */
export const publicUser = (u: User) => ({ id: u.id, email: u.email, role: u.role, createdAt: u.createdAt, ...(u.lastLoginAt ? { lastLoginAt: u.lastLoginAt } : {}) });

/** A successful sign-in or sign-up: the user, and the session cookie. */
export const signedIn = (req: Request, user: User, token: string, status = 200) =>
  json({ user: publicUser(user) }, status, { "Set-Cookie": sessionCookie(token, isSecure(req)) });

/** Sign-in and sign-up limits. The per-address limit reads a header a direct caller can vary, so a global cap backs it up. */
export const AUTH_LIMITS = {
  loginPerIp: { limit: 10, windowMs: 5 * 60_000 },
  loginGlobal: { limit: 100, windowMs: 15 * 60_000 },
  registerPerIp: { limit: 5, windowMs: 60 * 60_000 },
  registerGlobal: { limit: 100, windowMs: 60 * 60_000 },
} as const;

/** After this many wrong passwords in a row the account is locked for LOCK_MS. */
export const LOCKOUT = { maxFailures: 5, lockMs: 15 * 60_000 } as const;
