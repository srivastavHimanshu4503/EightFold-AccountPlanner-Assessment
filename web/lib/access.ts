/**
 * Optional shared-password gate.
 *
 * Set ACCESS_PASSWORD to require sign-in for the whole app (pages and API). Unset, there is no gate,
 * which is the right default for local development.
 *
 * Signing in sets a signed, httpOnly cookie holding an expiry time. The signature covers a label
 * (so an owner cookie can never be replayed as an access cookie) and a fingerprint of the current
 * password (so changing the password signs everyone out).
 */
import crypto from "node:crypto";
import { hmac, parseCookie } from "@/lib/identity";

export const ACCESS_COOKIE = "ap_access";
const TTL_MS = 7 * 24 * 60 * 60 * 1000;

const password = () => process.env.ACCESS_PASSWORD?.trim() ?? "";
export const accessRequired = () => password().length > 0;

const sha256 = (s: string) => crypto.createHash("sha256").update(s).digest();
const mac = (exp: number) => hmac(`access:${exp}:${sha256(password()).toString("hex").slice(0, 16)}`);

/** Constant-time comparison (hashes first so length differences leak nothing). */
export function checkPassword(input: string): boolean {
  if (!accessRequired()) return true;
  return crypto.timingSafeEqual(sha256(input), sha256(password()));
}

export function issueAccessCookie(secure: boolean): string {
  const exp = Date.now() + TTL_MS;
  return `${ACCESS_COOKIE}=${exp}.${mac(exp)}; Path=/; Max-Age=${Math.floor(TTL_MS / 1000)}; HttpOnly; SameSite=Lax${secure ? "; Secure" : ""}`;
}

export const clearAccessCookie = (secure: boolean) =>
  `${ACCESS_COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Lax${secure ? "; Secure" : ""}`;

export function hasAccess(req: Request): boolean {
  if (!accessRequired()) return true;
  const value = parseCookie(req.headers.get("cookie"), ACCESS_COOKIE);
  if (!value) return false;
  const dot = value.indexOf(".");
  if (dot < 1) return false;
  const exp = Number(value.slice(0, dot));
  if (!Number.isFinite(exp) || exp < Date.now() || exp > Date.now() + TTL_MS + 60_000) return false;
  const given = Buffer.from(value.slice(dot + 1));
  const expected = Buffer.from(mac(exp));
  return given.length === expected.length && crypto.timingSafeEqual(given, expected);
}

/** For route handlers: returns a 401 response when the gate is on and the caller is not signed in. */
export function requireAccess(req: Request): Response | null {
  if (hasAccess(req)) return null;
  return new Response(JSON.stringify({ error: "Sign in required.", signIn: true }), {
    status: 401,
    headers: { "Content-Type": "application/json", "Cache-Control": "no-store" },
  });
}

export const isSecure = (req: Request) =>
  new URL(req.url).protocol === "https:" || req.headers.get("x-forwarded-proto") === "https";
