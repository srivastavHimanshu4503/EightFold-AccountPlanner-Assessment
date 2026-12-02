/** Row mapping shared by the SQLite and Postgres account stores. */
import type { Share, Role, User, UserRecord } from "./types";

export interface UserRow {
  id: string;
  email: string;
  password_hash: string;
  role: string;
  disabled: number;
  failed_logins: number;
  locked_until: string | null;
  created_at: string;
  last_login_at: string | null;
}

export const toUser = (r: UserRow): User => ({
  id: r.id,
  email: r.email,
  role: r.role === "admin" ? "admin" : ("member" as Role),
  disabled: r.disabled === 1,
  createdAt: r.created_at,
  ...(r.last_login_at ? { lastLoginAt: r.last_login_at } : {}),
});

export const toRecord = (r: UserRow): UserRecord => ({
  ...toUser(r),
  passwordHash: r.password_hash,
  failedLogins: r.failed_logins,
  ...(r.locked_until ? { lockedUntil: r.locked_until } : {}),
});

/**
 * The lockout rule, as a pure function of the stored state so both databases apply the same one.
 * A failure after the lock has expired starts counting again from one.
 */
export function nextFailureState(
  current: { failedLogins: number; lockedUntil: string | null },
  now: Date,
  policy: { maxFailures: number; lockMs: number },
): { failedLogins: number; lockedUntil: string | null; locked: boolean } {
  const expired = current.lockedUntil !== null && Date.parse(current.lockedUntil) <= now.getTime();
  const failedLogins = (expired ? 0 : current.failedLogins) + 1;
  if (failedLogins >= policy.maxFailures) {
    return { failedLogins, lockedUntil: new Date(now.getTime() + policy.lockMs).toISOString(), locked: true };
  }
  return { failedLogins, lockedUntil: expired ? null : current.lockedUntil, locked: false };
}

export const addMs = (from: Date, ms: number) => new Date(from.getTime() + ms).toISOString();

/** A plan_shares row, as both databases return it. */
export interface ShareRow {
  token: string;
  plan_id: string;
  created_at: string;
  expires_at: string;
}

export const toShare = (r: ShareRow): Share => ({ token: r.token, planId: r.plan_id, createdAt: r.created_at, expiresAt: r.expires_at });