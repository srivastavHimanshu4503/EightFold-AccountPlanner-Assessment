/**
 * Anonymous per-browser identity.
 *
 * Each browser gets a random owner id stored in a signed, httpOnly cookie. Saved plans and
 * agent memory are scoped to that id, so one visitor cannot list, open, export, delete or
 * continue another visitor's work, even by guessing ids.
 *
 * This is NOT login: it does not stop strangers from using the app (and your API keys), and
 * clearing cookies orphans a browser's saved plans. Put real authentication in front of the app
 * before exposing it publicly.
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { DATA_DIR } from "@/lib/paths";

export const COOKIE = "ap_uid";
const MAX_AGE = 60 * 60 * 24 * 365; // one year
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

const g = globalThis as unknown as { __authSecret?: Buffer };

/** AUTH_SECRET if set (16+ chars), otherwise a random key persisted to data/secret.key on first use. */
function secret(): Buffer {
  if (g.__authSecret) return g.__authSecret;
  const fromEnv = process.env.AUTH_SECRET?.trim();
  if (fromEnv && fromEnv.length >= 16) return (g.__authSecret = Buffer.from(fromEnv));

  // Each instance would otherwise invent its own key file, and a cookie signed by one would be rejected by the others.
  if (process.env.DATABASE_URL?.trim()) {
    throw new Error("AUTH_SECRET (16+ random characters) is required when DATABASE_URL is set, so every instance signs cookies with the same key.");
  }

  const file = path.join(DATA_DIR, "secret.key");
  fs.mkdirSync(DATA_DIR, { recursive: true });
  try {
    return (g.__authSecret = Buffer.from(fs.readFileSync(file, "utf8").trim(), "hex"));
  } catch {
    /* first run: create it below */
  }
  const fresh = crypto.randomBytes(32);
  try {
    fs.writeFileSync(file, fresh.toString("hex"), { flag: "wx", mode: 0o600 });
    return (g.__authSecret = fresh);
  } catch {
    // Another request created it first; use that one so every process agrees.
    return (g.__authSecret = Buffer.from(fs.readFileSync(file, "utf8").trim(), "hex"));
  }
}

/** HMAC-SHA256 of `data` with the server secret, base64url. Callers add a label prefix for domain separation. */
export const hmac = (data: string) => crypto.createHmac("sha256", secret()).update(data).digest("base64url");
const sign = hmac;

export function parseCookie(header: string | null, name: string): string | undefined {
  for (const part of (header ?? "").split(";")) {
    const i = part.indexOf("=");
    if (i > 0 && part.slice(0, i).trim() === name) return part.slice(i + 1).trim();
  }
  return undefined;
}

/** Returns the uid if the cookie value is well-formed and its signature is valid. */
function verify(value: string | undefined): string | null {
  if (!value) return null;
  const dot = value.lastIndexOf(".");
  if (dot < 1) return null;
  const uid = value.slice(0, dot);
  const sig = value.slice(dot + 1);
  if (!UUID.test(uid)) return null;
  const expected = sign(uid);
  const a = Buffer.from(sig);
  const b = Buffer.from(expected);
  return a.length === b.length && crypto.timingSafeEqual(a, b) ? uid : null;
}

export interface Owner {
  id: string;
  /** Set-Cookie header value to attach to the response when a new identity was issued. */
  setCookie?: string;
}

export function resolveOwner(req: Request): Owner {
  const existing = verify(parseCookie(req.headers.get("cookie"), COOKIE));
  if (existing) return { id: existing };

  const id = crypto.randomUUID();
  const secure = new URL(req.url).protocol === "https:" || req.headers.get("x-forwarded-proto") === "https";
  const setCookie = `${COOKIE}=${id}.${sign(id)}; Path=/; Max-Age=${MAX_AGE}; HttpOnly; SameSite=Lax${secure ? "; Secure" : ""}`;
  return { id, setCookie };
}

/** Adds the identity cookie to a response when one was just issued. */
export function withOwnerCookie(res: Response, owner: Owner): Response {
  if (owner.setCookie) res.headers.append("Set-Cookie", owner.setCookie);
  return res;
}
