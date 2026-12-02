import { describe, expect, it } from "vitest";
import { burnPasswordCheck, hashPassword, verifyPassword } from "@/lib/auth/password";
import { ACTIONS, authorize, type Action, type Principal } from "@/lib/auth/policy";
import {
  ABSOLUTE_MAX_MS,
  RENEW_AFTER_MS,
  SESSION_COOKIE,
  SESSION_TTL_MS,
  clearSessionCookie,
  hashToken,
  loadSession,
  newSessionToken,
  readSessionToken,
  sessionCookie,
  startSession,
} from "@/lib/auth/session";
import { PASSWORD_MAX, PASSWORD_MIN, normalizeEmail, passwordProblem } from "@/lib/auth/validate";
import { createSqliteStore, openSqlite } from "@/lib/store/sqlite";

describe("password hashing", () => {
  it("verifies the right password and rejects any other", async () => {
    const h = await hashPassword("correct horse battery staple");
    expect(await verifyPassword("correct horse battery staple", h)).toBe(true);
    expect(await verifyPassword("correct horse battery stapl", h)).toBe(false);
    expect(await verifyPassword("", h)).toBe(false);
    expect(await verifyPassword("Correct horse battery staple", h)).toBe(false);
  });

  it("salts every hash, so the same password never produces the same string", async () => {
    const [a, b] = await Promise.all([hashPassword("same password here"), hashPassword("same password here")]);
    expect(a).not.toBe(b);
    expect(await verifyPassword("same password here", a)).toBe(true);
    expect(await verifyPassword("same password here", b)).toBe(true);
  });

  it("never stores the password, and records its own parameters", async () => {
    const h = await hashPassword("a password nobody sees");
    expect(h).not.toContain("a password nobody sees");
    expect(h).toMatch(/^scrypt\$\d+\$8\$1\$[A-Za-z0-9+/=]+\$[A-Za-z0-9+/=]+$/);
  });

  it("treats visually identical Unicode spellings as the same password", async () => {
    const h = await hashPassword("caf\u00e9-au-lait-2026"); // precomposed e-acute
    expect(await verifyPassword("cafe\u0301-au-lait-2026", h)).toBe(true); // e + combining accent
  });

  it("handles long, unicode and symbol-heavy passwords", async () => {
    const pw = "p\u00e4ss w\u00f6rd \u2603 \u{1F680} " + "x".repeat(100);
    expect(await verifyPassword(pw, await hashPassword(pw))).toBe(true);
  });

  it.each([
    ["empty", ""],
    ["not scrypt", "bcrypt$10$abc"],
    ["too few parts", "scrypt$1024$8$1$c2FsdA=="],
    ["cost not a power of two", "scrypt$1000$8$1$c2FsdHNhbHRzYWx0$" + Buffer.alloc(64).toString("base64")],
    ["cost far too high", `scrypt$${2 ** 30}$8$1$c2FsdHNhbHRzYWx0$` + Buffer.alloc(64).toString("base64")],
    ["wrong key length", "scrypt$1024$8$1$c2FsdHNhbHRzYWx0$" + Buffer.alloc(10).toString("base64")],
    ["salt too short", "scrypt$1024$8$1$YQ==$" + Buffer.alloc(64).toString("base64")],
    ["extra fields", "scrypt$1024$8$1$c2FsdHNhbHRzYWx0$" + Buffer.alloc(64).toString("base64") + "$more"],
  ])("a malformed stored value (%s) is a mismatch, not an error", async (_n, stored) => {
    await expect(verifyPassword("whatever", stored)).resolves.toBe(false);
  });

  it("a tampered hash does not verify", async () => {
    const h = await hashPassword("tamper with me please");
    const parts = h.split("$");
    const key = Buffer.from(parts[5], "base64");
    key[0] ^= 1;
    parts[5] = key.toString("base64");
    expect(await verifyPassword("tamper with me please", parts.join("$"))).toBe(false);
  });

  it("burns the same kind of work for an unknown account without throwing", async () => {
    await expect(burnPasswordCheck("anything at all")).resolves.toBeUndefined();
  });
});

describe("email normalisation", () => {
  it.each([
    ["Ana@Example.COM", "ana@example.com"],
    ["  ana@example.com  ", "ana@example.com"],
    ["ana+sales@sub.example.co.uk", "ana+sales@sub.example.co.uk"],
    ["a.b_c-d@example.org", "a.b_c-d@example.org"],
  ])("accepts %s", (raw, want) => {
    expect(normalizeEmail(raw)).toBe(want);
  });

  it.each([
    "",
    "no-at-sign.example.com",
    "two@@example.com",
    "a@b@example.com",
    "@example.com",
    "ana@",
    "ana@nodot",
    "ana@example..com",
    "ana@.example.com",
    "ana@example.com.",
    "ana @example.com",
    "ana@exa mple.com",
    "ana@example.com\nBcc: victim@example.com",
    "<script>@example.com",
    'ana"@example.com',
    "ana,bob@example.com",
    "a@b.c",
    `${"a".repeat(65)}@example.com`,
    `ana@${"a".repeat(64)}.com`,
    `${"a".repeat(250)}@example.com`,
  ])("rejects %j", (raw) => {
    expect(normalizeEmail(raw)).toBeNull();
  });

  it("rejects things that are not strings", () => {
    for (const v of [null, undefined, 42, {}, [], ["a@example.com"]]) expect(normalizeEmail(v)).toBeNull();
  });
});

describe("password rules", () => {
  it("needs the minimum length and no more than the maximum", () => {
    expect(passwordProblem("x".repeat(PASSWORD_MIN - 1) + "!")).toBeNull();
    expect(passwordProblem("short")).toMatch(/at least 10/);
    expect(passwordProblem("a1B2c3D4e5".slice(0, 9))).toMatch(/at least 10/);
    expect(passwordProblem("ab".repeat(PASSWORD_MAX / 2 + 1))).toMatch(/at most 128/);
    expect(passwordProblem("xy".repeat(PASSWORD_MAX / 2))).toBeNull();
  });

  it("refuses common and repetitive passwords", () => {
    expect(passwordProblem("password123")).toMatch(/too common/);
    expect(passwordProblem("PASSWORD123")).toMatch(/too common/);
    expect(passwordProblem("1234567890")).toMatch(/too common/);
    expect(passwordProblem("aaaaaaaaaaaa")).toMatch(/repetitive/);
  });

  it("refuses the email address or its name part", () => {
    expect(passwordProblem("ana.example@example.com", "ana.example@example.com")).toMatch(/email/);
    expect(passwordProblem("anakowalski", "anakowalski@example.com")).toMatch(/email/);
    expect(passwordProblem("a-different-long-phrase", "anakowalski@example.com")).toBeNull();
  });

  it("accepts passphrases and spaces, with no composition rules", () => {
    expect(passwordProblem("all lowercase words together")).toBeNull();
    expect(passwordProblem("correct horse battery staple")).toBeNull();
  });

  it("rejects non-strings", () => {
    for (const v of [undefined, null, 123456789012, {}]) expect(passwordProblem(v)).toBe("Enter a password.");
  });
});

describe("session tokens and cookies", () => {
  const req = (cookie?: string) => new Request("http://localhost/api/x", { headers: cookie ? { cookie } : {} });

  it("makes long random tokens, stores only their hash, and never repeats", () => {
    const seen = new Set<string>();
    for (let i = 0; i < 200; i++) {
      const { token, hash } = newSessionToken();
      expect(token).toMatch(/^[A-Za-z0-9_-]{43}$/); // 256 bits
      expect(hash).toMatch(/^[0-9a-f]{64}$/);
      expect(hash).toBe(hashToken(token));
      expect(hash).not.toContain(token);
      seen.add(token);
    }
    expect(seen.size).toBe(200);
  });

  it("sets an httpOnly, SameSite=Lax cookie that lasts as long as the session, and Secure only over https", () => {
    const c = sessionCookie("t".repeat(43), false);
    expect(c).toMatch(new RegExp(`^${SESSION_COOKIE}=`));
    expect(c).toMatch(/; HttpOnly/);
    expect(c).toMatch(/; SameSite=Lax/);
    expect(c).toMatch(/; Path=\//);
    expect(c).toContain(`Max-Age=${SESSION_TTL_MS / 1000}`);
    expect(c).not.toMatch(/Secure/);
    expect(sessionCookie("t".repeat(43), true)).toMatch(/; Secure/);
    expect(clearSessionCookie(true)).toMatch(/Max-Age=0.*Secure|Secure.*Max-Age=0/);
  });

  it("reads a well-formed token and ignores anything else, so junk never reaches the database", () => {
    const { token } = newSessionToken();
    expect(readSessionToken(req(`${SESSION_COOKIE}=${token}`))).toBe(token);
    expect(readSessionToken(req(`other=1; ${SESSION_COOKIE}=${token}; more=2`))).toBe(token);
    for (const bad of ["", "short", "x".repeat(42), "x".repeat(44), `${"x".repeat(42)}!`, "'; DROP TABLE sessions;--", `${"x".repeat(43)}=`, `${"x".repeat(21)}.${"x".repeat(21)}`]) {
      expect(readSessionToken(req(`${SESSION_COOKIE}=${bad}`)), bad).toBeUndefined();
    }
    expect(readSessionToken(req())).toBeUndefined();
  });
});

describe("loading and renewing a session", () => {
  const U = "20000000-0000-4000-8000-000000000001";
  const DAY = 24 * 60 * 60 * 1000;
  const T0 = new Date("2027-01-01T00:00:00.000Z");
  const at = (ms: number) => new Date(T0.getTime() + ms);

  async function setup() {
    const store = createSqliteStore(openSqlite(":memory:"));
    await store.createUser({ id: U, email: "ana@example.com", passwordHash: "h", role: "member" });
    const token = await startSession(store, U, new Request("http://localhost/", { headers: { "user-agent": "tests" } }), T0);
    const req = new Request("http://localhost/api/x", { headers: { cookie: `${SESSION_COOKIE}=${token}` } });
    return { store, token, req };
  }

  it("returns the user for a live session and nothing for an unknown or missing token", async () => {
    const { store, req } = await setup();
    expect((await loadSession(store, req, at(DAY / 2)))?.user.email).toBe("ana@example.com");
    expect(await loadSession(store, new Request("http://localhost/"), at(0))).toBeNull();
    expect(await loadSession(store, new Request("http://localhost/", { headers: { cookie: `${SESSION_COOKIE}=${"z".repeat(43)}` } }), at(0))).toBeNull();
  });

  it("slides the expiry forward once a day while the person keeps using it", async () => {
    const { store, token, req } = await setup();
    await loadSession(store, req, at(RENEW_AFTER_MS / 2)); // too soon to renew
    expect((await store.getSession(hashToken(token), at(RENEW_AFTER_MS / 2)))!.expiresAt).toBe(at(SESSION_TTL_MS).toISOString());
    await loadSession(store, req, at(RENEW_AFTER_MS + 1000));
    expect((await store.getSession(hashToken(token), at(RENEW_AFTER_MS + 1000)))!.expiresAt).toBe(at(RENEW_AFTER_MS + 1000 + SESSION_TTL_MS).toISOString());
  });

  it("lapses after the idle limit when it is not used", async () => {
    const { store, req } = await setup();
    expect(await loadSession(store, req, at(SESSION_TTL_MS + 1))).toBeNull();
  });

  it("ends at the absolute limit however often it is renewed", async () => {
    const { store, token, req } = await setup();
    for (let day = 1; day * DAY < ABSOLUTE_MAX_MS; day += 20) expect(await loadSession(store, req, at(day * DAY)), `day ${day}`).not.toBeNull();
    expect(await loadSession(store, req, at(ABSOLUTE_MAX_MS))).toBeNull();
    // Renewal never pushes the expiry past the limit.
    expect((await store.getSession(hashToken(token), at(ABSOLUTE_MAX_MS - 1)))!.expiresAt).toBe(at(ABSOLUTE_MAX_MS).toISOString());
  });

  it("refuses, and deletes, a session whose expiry was pushed past the absolute limit by some other means", async () => {
    const { store, token, req } = await setup();
    await store.touchSession(hashToken(token), at(1000), at(ABSOLUTE_MAX_MS + 30 * DAY)); // e.g. a bug, or a manual edit
    expect(await loadSession(store, req, at(ABSOLUTE_MAX_MS + DAY))).toBeNull();
    expect(await store.getSession(hashToken(token), at(1000))).toBeNull(); // removed, not just ignored
  });

  it("stops working the moment the account is disabled", async () => {
    const { store, req } = await setup();
    await store.createUser({ id: "20000000-0000-4000-8000-000000000002", email: "boss@example.com", passwordHash: "h", role: "admin" });
    expect(await loadSession(store, req, at(1000))).not.toBeNull();
    await store.setDisabled(U, true);
    expect(await loadSession(store, req, at(2000))).toBeNull();
  });
});

describe("authorization policy", () => {
  const guest: Principal = { kind: "guest", id: "g" };
  const member: Principal = { kind: "user", id: "u", role: "member" };
  const admin: Principal = { kind: "user", id: "a", role: "admin" };
  const open = { requireAccount: false };
  const closed = { requireAccount: true };
  const allowed = (p: Principal, a: Action, cfg = open) => authorize(p, a, cfg).allow;

  const ADMIN_ACTIONS: Action[] = ["admin:users:read", "admin:users:write"];
  const ACCOUNT_ACTIONS: Action[] = ["account:update", "account:email", ...ADMIN_ACTIONS];

  it("covers every action, so a new one cannot be added without a decision", () => {
    expect(new Set(ACTIONS).size).toBe(ACTIONS.length);
    for (const a of ACTIONS) for (const p of [guest, member, admin]) expect(typeof authorize(p, a, open).allow).toBe("boolean");
  });

  it("lets guests use the app but not accounts or administration, while guest mode is on", () => {
    for (const a of ACTIONS) expect(allowed(guest, a), a).toBe(!ACCOUNT_ACTIONS.includes(a));
  });

  it("lets a member do everything except administer", () => {
    for (const a of ACTIONS) expect(allowed(member, a), a).toBe(!ADMIN_ACTIONS.includes(a));
  });

  it("lets an administrator do everything", () => {
    for (const a of ACTIONS) expect(allowed(admin, a), a).toBe(true);
  });

  it("with accounts required, a guest can do nothing", () => {
    for (const a of ACTIONS) expect(allowed(guest, a, closed), a).toBe(false);
    for (const a of ACTIONS) expect(allowed(member, a, closed), a).toBe(!ADMIN_ACTIONS.includes(a));
  });

  it("answers a guest with 401 and a signed-in member with 403, so the page knows whether to ask for sign-in", () => {
    expect(authorize(guest, "admin:users:read", open)).toMatchObject({ allow: false, status: 401, signIn: true });
    expect(authorize(member, "admin:users:read", open)).toMatchObject({ allow: false, status: 403, signIn: false });
    expect(authorize(guest, "agent:run", closed)).toMatchObject({ allow: false, status: 401, signIn: true });
  });

  it("does not let a role claimed by a guest count for anything", () => {
    expect(allowed({ kind: "guest", id: "g", role: "admin" }, "admin:users:read", open)).toBe(false);
  });

  it("does not treat a user with no role as an administrator", () => {
    expect(allowed({ kind: "user", id: "u" }, "admin:users:write", open)).toBe(false);
  });
});
