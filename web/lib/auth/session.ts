/**
 * Sessions are opaque. The browser holds a random 256-bit token; the database holds only its SHA-256 hash, so a leaked
 * database cannot be replayed as cookies. Every request is checked against the database, which is what lets an
 * administrator end a session, disable an account, or change a role and have it take effect at once.
 */
import crypto from "node:crypto";
import { parseCookie } from "@/lib/cookies";
import type { AccountStore, User } from "@/lib/store/types";

export const SESSION_COOKIE = "ap_session";
const DAY = 24 * 60 * 60 * 1000;
/** A session lasts this long after its last renewal. */
export const SESSION_TTL_MS = 30 * DAY;
/** It is renewed (slid forward) at most once a day. */
export const RENEW_AFTER_MS = DAY;
/** However often it is renewed, it ends this long after sign-in. */
export const ABSOLUTE_MAX_MS = 180 * DAY;

const TOKEN_FORMAT = /^[A-Za-z0-9_-]{43}$/;

export const hashToken = (token: string) => crypto.createHash("sha256").update(token).digest("hex");

export function newSessionToken(): { token: string; hash: string } {
  const token = crypto.randomBytes(32).toString("base64url");
  return { token, hash: hashToken(token) };
}

export function sessionCookie(token: string, secure: boolean): string {
  return `${SESSION_COOKIE}=${token}; Path=/; Max-Age=${Math.floor(SESSION_TTL_MS / 1000)}; HttpOnly; SameSite=Lax${secure ? "; Secure" : ""}`;
}

export const clearSessionCookie = (secure: boolean) => `${SESSION_COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax${secure ? "; Secure" : ""}`;

/** The token from the request, or undefined when absent or not shaped like one (so garbage never reaches the database). */
export function readSessionToken(req: Request): string | undefined {
  const v = parseCookie(req.headers.get("cookie"), SESSION_COOKIE);
  return v && TOKEN_FORMAT.test(v) ? v : undefined;
}

export async function startSession(store: AccountStore, userId: string, req: Request, now = new Date()): Promise<string> {
  const { token, hash } = newSessionToken();
  await store.createSession({ tokenHash: hash, userId, now, ttlMs: SESSION_TTL_MS, userAgent: req.headers.get("user-agent") ?? undefined });
  return token;
}

export interface LoadedSession {
  user: User;
  tokenHash: string;
}

/** The signed-in user for this request, or null. Slides the expiry forward, within the absolute limit. */
export async function loadSession(store: AccountStore, req: Request, now = new Date()): Promise<LoadedSession | null> {
  const token = readSessionToken(req);
  if (!token) return null;
  const tokenHash = hashToken(token);
  const found = await store.getSession(tokenHash, now);
  if (!found) return null;

  const hardStop = Date.parse(found.createdAt) + ABSOLUTE_MAX_MS;
  if (now.getTime() >= hardStop) {
    await store.deleteSession(tokenHash);
    return null;
  }
  if (now.getTime() - Date.parse(found.lastSeenAt) >= RENEW_AFTER_MS) {
    await store.touchSession(tokenHash, now, new Date(Math.min(now.getTime() + SESSION_TTL_MS, hardStop)));
  }
  return { user: found.user, tokenHash };
}

export async function endSession(store: AccountStore, req: Request): Promise<void> {
  const token = readSessionToken(req);
  if (token) await store.deleteSession(hashToken(token));
}
