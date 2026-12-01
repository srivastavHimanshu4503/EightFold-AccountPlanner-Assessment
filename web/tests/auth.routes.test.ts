/** Sign-up, sign-in, sign-out, password change and session behaviour, through the real route handlers and a real database. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { POST as login } from "@/app/api/auth/login/route";
import { POST as logout } from "@/app/api/auth/logout/route";
import { GET as me } from "@/app/api/auth/me/route";
import { POST as changePassword } from "@/app/api/auth/password/route";
import { POST as register } from "@/app/api/auth/register/route";
import { GET as listPlans } from "@/app/api/plans/route";
import { GET as getPlan } from "@/app/api/plans/[id]/route";
import { planStore, savePlan } from "@/lib/db";
import { EMPTY_CHARTS, makePlan } from "./fixtures";
import { STRONG, browser, freshEmail, type Browser } from "./browser";

const SESSION = "ap_session";
const PLAN_A = "30000000-0000-4000-8000-00000000000a";
const PLAN_B = "30000000-0000-4000-8000-00000000000b";

beforeEach(() => {
  (globalThis as unknown as { __rate?: Map<string, number[]> }).__rate?.clear();
});
afterEach(() => {
  vi.unstubAllEnvs();
  vi.useRealTimers();
});

async function signUp(b: Browser = browser(), email = freshEmail(), password = STRONG) {
  const r = await b.call(register, "/api/auth/register", { body: { email, password } });
  expect(r.status, JSON.stringify(r.body)).toBe(201);
  return { b, email, password, user: r.body!.user as { id: string; email: string; role: string } };
}

describe("creating an account", () => {
  it("creates the account, signs it in, and returns only what the browser may know", async () => {
    const b = browser();
    const email = freshEmail("ana");
    const r = await b.call(register, "/api/auth/register", { body: { email, password: STRONG } });
    expect(r.status).toBe(201);
    expect(r.body!.user).toMatchObject({ email, role: "member" });
    expect(Object.keys(r.body!.user).sort()).toEqual(["createdAt", "email", "id", "lastLoginAt", "role"]);
    expect((await (await planStore()).findUserByEmail(email))!.lastLoginAt).toBeTruthy(); // signing up counts as a sign-in
    expect(JSON.stringify(r.body)).not.toMatch(/hash|scrypt|password/i);

    const cookie = r.setCookies.find((c) => c.startsWith(`${SESSION}=`))!;
    expect(cookie).toMatch(/HttpOnly/);
    expect(cookie).toMatch(/SameSite=Lax/);
    expect((await b.call(me, "/api/auth/me")).body!.user).toMatchObject({ email });
  });

  it("stores no plain password anywhere", async () => {
    const { email } = await signUp();
    const rec = await (await planStore()).findUserByEmail(email);
    expect(rec!.passwordHash).toMatch(/^scrypt\$/);
    expect(rec!.passwordHash).not.toContain(STRONG);
  });

  it("treats the address case-insensitively and keeps one account per address", async () => {
    const email = freshEmail("Mixed");
    const first = await signUp(browser(), email.toUpperCase());
    expect(first.user.email).toBe(email.toLowerCase());
    const again = await browser().call(register, "/api/auth/register", { body: { email: email.toLowerCase(), password: "another long passphrase!" } });
    expect(again.status).toBe(409);
    // The original account was not touched: its password still works, the second attempt''s does not.
    expect((await browser().call(login, "/api/auth/login", { body: { email, password: STRONG } })).status).toBe(200);
    expect((await browser().call(login, "/api/auth/login", { body: { email, password: "another long passphrase!" } })).status).toBe(401);
  });

  it.each([
    [{ email: "not-an-email", password: STRONG }, 400, /valid email/i],
    [{ email: "", password: STRONG }, 400, /valid email/i],
    [{ email: freshEmail(), password: "short" }, 400, /at least 10/],
    [{ email: freshEmail(), password: "password123" }, 400, /too common/],
    [{ email: freshEmail(), password: "x".repeat(200) }, 400, /at most 128/],
    [{ email: freshEmail() }, 400, /email address and a password/i],
    [{ password: STRONG }, 400, /email address and a password/i],
    [{ email: 12345, password: STRONG }, 400, /email address and a password/i],
    [{ email: "a".repeat(400) + "@example.com", password: STRONG }, 400, /email address and a password/i],
  ])("rejects bad input %#", async (body, status, message) => {
    const r = await browser().call(register, "/api/auth/register", { body });
    expect(r.status).toBe(status);
    expect(r.body!.error).toMatch(message);
    expect(r.setCookies.some((c) => c.startsWith(`${SESSION}=`))).toBe(false);
  });

  it("rejects a body that is not JSON, and an empty one", async () => {
    expect((await browser().call(register, "/api/auth/register", { raw: "{not json" })).status).toBe(400);
    expect((await browser().call(register, "/api/auth/register", { raw: "" })).status).toBe(400);
  });

  it("ignores a role sent by the client: nobody can make themselves an administrator", async () => {
    const r = await browser().call(register, "/api/auth/register", { body: { email: freshEmail(), password: STRONG, role: "admin", disabled: false, id: "x" } });
    expect(r.body!.user.role).toBe("member");
  });

  it("makes addresses listed in ADMIN_EMAILS administrators, whatever the case, and nobody else", async () => {
    const boss = freshEmail("boss");
    vi.stubEnv("ADMIN_EMAILS", ` ${boss.toUpperCase()} , someone-else@example.com `);
    expect((await signUp(browser(), boss)).user.role).toBe("admin");
    expect((await signUp(browser(), freshEmail("plain"))).user.role).toBe("member");
  });

  it("with sign-up closed, refuses everyone except listed administrators", async () => {
    vi.stubEnv("ALLOW_REGISTRATION", "false");
    const closed = await browser().call(register, "/api/auth/register", { body: { email: freshEmail(), password: STRONG } });
    expect(closed.status).toBe(403);
    expect(closed.body!.error).toMatch(/closed/i);
    const boss = freshEmail("boss");
    vi.stubEnv("ADMIN_EMAILS", boss);
    expect((await signUp(browser(), boss)).user.role).toBe("admin");
  });

  it("blocks a cross-site request and sets no cookie", async () => {
    const r = await browser().call(register, "/api/auth/register", { body: { email: freshEmail(), password: STRONG }, origin: "https://evil.example" });
    expect(r.status).toBe(403);
    expect(r.setCookies).toEqual([]);
  });

  it("limits sign-ups per address", async () => {
    const b = browser();
    const statuses: number[] = [];
    for (let i = 0; i < 7; i++) statuses.push((await b.call(register, "/api/auth/register", { body: { email: freshEmail(), password: STRONG } })).status);
    expect(statuses.slice(0, 5)).toEqual([201, 201, 201, 201, 201]);
    expect(statuses.slice(5)).toEqual([429, 429]);
  });

  it("keeps a guest's plans: the account takes over the guest id", async () => {
    const b = browser();
    const guestPlans = await b.call(listPlans, "/api/plans"); // issues the guest cookie
    expect(guestPlans.setCookies.some((c) => c.startsWith("ap_uid="))).toBe(true);
    const guestId = b.cookie("ap_uid")!.split(".")[0];
    await savePlan(makePlan({ id: PLAN_A, company: "MadeAsGuest" }), EMPTY_CHARTS, guestId, "s");

    const { user } = await signUp(b);
    expect(user.id).toBe(guestId);

    // From a different browser that only has the session (no guest cookie), the plan is there.
    const other = browser();
    other.setCookie(SESSION, b.cookie(SESSION)!);
    const plans = await other.call(listPlans, "/api/plans");
    expect(plans.body!.plans.map((p: { company: string }) => p.company)).toContain("MadeAsGuest");
    await (await planStore()).deletePlan(PLAN_A, guestId);
  });

  it("does not hand a second account the first account's plans when both sign up from one browser", async () => {
    const b = browser();
    await b.call(listPlans, "/api/plans");
    const guestId = b.cookie("ap_uid")!.split(".")[0];
    const first = await signUp(b);
    expect(first.user.id).toBe(guestId);
    await savePlan(makePlan({ id: PLAN_B, company: "FirstAccountsPlan" }), EMPTY_CHARTS, first.user.id, "s");

    await b.call(logout, "/api/auth/logout", { body: {} });
    // After sign-out the old guest cookie names an account, so it must not be honoured as a guest.
    const asGuest = await b.call(listPlans, "/api/plans");
    expect(asGuest.body!.plans).toEqual([]);
    expect(b.cookie("ap_uid")!.split(".")[0]).not.toBe(guestId); // a fresh guest identity was issued

    const second = await signUp(b);
    expect(second.user.id).not.toBe(first.user.id);
    const plans = await b.call(listPlans, "/api/plans");
    expect(plans.body!.plans).toEqual([]);
    await (await planStore()).deletePlan(PLAN_B, first.user.id);
  });
});

describe("signing in", () => {
  it("signs in with the right password, on any spelling of the address", async () => {
    const { email } = await signUp(browser(), freshEmail("Ana"));
    const b = browser();
    const r = await b.call(login, "/api/auth/login", { body: { email: ` ${email.toUpperCase()} `, password: STRONG } });
    expect(r.status).toBe(200);
    expect(r.body!.user.email).toBe(email.toLowerCase());
    expect(r.setCookies.find((c) => c.startsWith(`${SESSION}=`))).toMatch(/HttpOnly/);
    expect((await b.call(me, "/api/auth/me")).body!.user.email).toBe(email.toLowerCase());
  });

  it("gives every sign-in a new session token, and keeps the others working", async () => {
    const { email } = await signUp();
    const [a, b] = [browser(), browser()];
    await a.call(login, "/api/auth/login", { body: { email, password: STRONG } });
    await b.call(login, "/api/auth/login", { body: { email, password: STRONG } });
    expect(a.cookie(SESSION)).not.toBe(b.cookie(SESSION));
    expect((await a.call(me, "/api/auth/me")).body!.user).not.toBeNull();
    expect((await b.call(me, "/api/auth/me")).body!.user).not.toBeNull();
  });

  it("does not let an attacker choose the session: a cookie sent with the sign-in is replaced", async () => {
    const { email } = await signUp();
    const b = browser();
    const planted = "p".repeat(43);
    b.setCookie(SESSION, planted);
    await b.call(login, "/api/auth/login", { body: { email, password: STRONG } });
    expect(b.cookie(SESSION)).not.toBe(planted);
    const attacker = browser();
    attacker.setCookie(SESSION, planted);
    expect((await attacker.call(me, "/api/auth/me")).body!.user).toBeNull();
  });

  it("answers a wrong password and an unknown address identically, so it does not reveal who has an account", async () => {
    const { email } = await signUp();
    const wrong = await browser().call(login, "/api/auth/login", { body: { email, password: "definitely not it" } });
    const unknown = await browser().call(login, "/api/auth/login", { body: { email: freshEmail("ghost"), password: "definitely not it" } });
    const malformed = await browser().call(login, "/api/auth/login", { body: { email: "not an email", password: "definitely not it" } });
    for (const r of [wrong, unknown, malformed]) {
      expect(r.status).toBe(401);
      expect(r.body).toEqual({ error: "Incorrect email or password." });
      expect(r.setCookies).toEqual([]);
    }
  });

  it.each([
    [{}, 400],
    [{ email: "a@example.com" }, 400],
    [{ password: "x" }, 400],
    [{ email: "a@example.com", password: "" }, 400],
    [{ email: 5, password: "x" }, 400],
    [{ email: "a@example.com", password: "x".repeat(2000) }, 400],
  ])("rejects malformed input %#", async (body, status) => {
    expect((await browser().call(login, "/api/auth/login", { body })).status).toBe(status);
  });

  it("is not fooled by SQL or script in the fields", async () => {
    const r = await browser().call(login, "/api/auth/login", { body: { email: "' OR '1'='1'--@example.com", password: "' OR '1'='1" } });
    expect(r.status).toBe(401);
    const r2 = await browser().call(login, "/api/auth/login", { body: { email: "x@example.com", password: "'; DROP TABLE users;--" } });
    expect(r2.status).toBe(401);
    expect((await (await planStore()).listUsers()).length).toBeGreaterThan(0); // the table is still there
  });

  it("blocks a cross-site request", async () => {
    const { email } = await signUp();
    const r = await browser().call(login, "/api/auth/login", { body: { email, password: STRONG }, origin: "https://evil.example" });
    expect(r.status).toBe(403);
  });

  it("slows down a flood from one address", async () => {
    const b = browser();
    const statuses: number[] = [];
    for (let i = 0; i < 12; i++) statuses.push((await b.call(login, "/api/auth/login", { body: { email: freshEmail("x"), password: "wrong password!" } })).status);
    expect(statuses.slice(0, 10).every((s) => s === 401)).toBe(true);
    expect(statuses.slice(10)).toEqual([429, 429]);
  });

  it("refuses a disabled account only to someone who has its password", async () => {
    const { email, user } = await signUp();
    await (await planStore()).setDisabled(user.id, true);
    const right = await browser().call(login, "/api/auth/login", { body: { email, password: STRONG } });
    expect(right.status).toBe(403);
    expect(right.body!.error).toMatch(/disabled/i);
    expect(right.setCookies).toEqual([]);
    const wrong = await browser().call(login, "/api/auth/login", { body: { email, password: "not the password" } });
    expect(wrong.status).toBe(401);
    expect(wrong.body!.error).toBe("Incorrect email or password.");
  });
});

describe("locking an account after repeated wrong passwords", () => {
  it("locks on the fifth failure, refuses even the right password while locked, and says when to retry", async () => {
    const { email } = await signUp();
    const statuses: number[] = [];
    for (let i = 0; i < 5; i++) statuses.push((await browser().call(login, "/api/auth/login", { body: { email, password: `wrong guess number ${i}` } })).status);
    expect(statuses).toEqual([401, 401, 401, 401, 429]);

    const locked = await browser().call(login, "/api/auth/login", { body: { email, password: STRONG } });
    expect(locked.status).toBe(429);
    expect(Number(locked.headers.get("retry-after"))).toBeGreaterThan(0);
    expect(locked.setCookies).toEqual([]);
  });

  it("opens again after the lock runs out", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    const { email } = await signUp();
    for (let i = 0; i < 5; i++) await browser().call(login, "/api/auth/login", { body: { email, password: `wrong guess number ${i}` } });
    expect((await browser().call(login, "/api/auth/login", { body: { email, password: STRONG } })).status).toBe(429);

    vi.setSystemTime(Date.now() + 16 * 60_000);
    expect((await browser().call(login, "/api/auth/login", { body: { email, password: STRONG } })).status).toBe(200);
  });

  it("counts failures in a row only: a correct sign-in in between starts over", async () => {
    const { email } = await signUp();
    for (let i = 0; i < 4; i++) await browser().call(login, "/api/auth/login", { body: { email, password: `wrong guess number ${i}` } });
    expect((await browser().call(login, "/api/auth/login", { body: { email, password: STRONG } })).status).toBe(200);
    for (let i = 0; i < 4; i++) expect((await browser().call(login, "/api/auth/login", { body: { email, password: `wrong again ${i}` } })).status).toBe(401);
    expect((await browser().call(login, "/api/auth/login", { body: { email, password: STRONG } })).status).toBe(200);
  });

  it("holds across different addresses, since it is stored with the account", async () => {
    const { email } = await signUp();
    for (let i = 0; i < 5; i++) await browser().call(login, "/api/auth/login", { body: { email, password: `wrong guess number ${i}` } }); // five different IPs
    expect((await browser().call(login, "/api/auth/login", { body: { email, password: STRONG } })).status).toBe(429);
  });

  it("does not lock an account that does not exist, or affect other accounts", async () => {
    const [a, other] = [await signUp(), await signUp()];
    for (let i = 0; i < 6; i++) await browser().call(login, "/api/auth/login", { body: { email: a.email, password: `nope nope ${i}` } });
    expect((await browser().call(login, "/api/auth/login", { body: { email: other.email, password: STRONG } })).status).toBe(200);
  });
});

describe("signing out", () => {
  it("ends the session on the server, so a copied cookie stops working too", async () => {
    const { b } = await signUp();
    const stolen = browser();
    stolen.setCookie(SESSION, b.cookie(SESSION)!);
    expect((await stolen.call(me, "/api/auth/me")).body!.user).not.toBeNull();

    const r = await b.call(logout, "/api/auth/logout", { body: {} });
    expect(r.status).toBe(200);
    expect(r.setCookies.find((c) => c.startsWith(`${SESSION}=`))).toMatch(/Max-Age=0/);
    expect((await stolen.call(me, "/api/auth/me")).body!.user).toBeNull();
    expect((await b.call(me, "/api/auth/me")).body!.user).toBeNull();
  });

  it("leaves the account's other sessions alone", async () => {
    const { email } = await signUp();
    const [a, b] = [browser(), browser()];
    await a.call(login, "/api/auth/login", { body: { email, password: STRONG } });
    await b.call(login, "/api/auth/login", { body: { email, password: STRONG } });
    await a.call(logout, "/api/auth/logout", { body: {} });
    expect((await b.call(me, "/api/auth/me")).body!.user).not.toBeNull();
  });

  it("is harmless when nobody is signed in, and refuses a cross-site request", async () => {
    expect((await browser().call(logout, "/api/auth/logout", { body: {} })).status).toBe(200);
    const { b } = await signUp();
    expect((await b.call(logout, "/api/auth/logout", { body: {}, origin: "https://evil.example" })).status).toBe(403);
    expect((await b.call(me, "/api/auth/me")).body!.user).not.toBeNull(); // still signed in
  });
});

describe("who am I", () => {
  it("describes the server for a guest and ignores a garbage cookie", async () => {
    const b = browser();
    b.setCookie(SESSION, "garbage");
    const r = await b.call(me, "/api/auth/me");
    expect(r.status).toBe(200);
    expect(r.body).toEqual({ user: null, requireAccount: false, registrationOpen: true });
  });

  it("reports the settings that change what the page shows", async () => {
    vi.stubEnv("REQUIRE_ACCOUNT", "true");
    vi.stubEnv("ALLOW_REGISTRATION", "false");
    expect((await browser().call(me, "/api/auth/me")).body).toMatchObject({ requireAccount: true, registrationOpen: false });
  });
});

describe("changing the password", () => {
  const NEW = "a brand new long passphrase";

  it("changes it, ends every other session, keeps this one, and retires the old password", async () => {
    const { b, email } = await signUp();
    const other = browser();
    await other.call(login, "/api/auth/login", { body: { email, password: STRONG } });

    const r = await b.call(changePassword, "/api/auth/password", { body: { currentPassword: STRONG, newPassword: NEW } });
    expect(r.status).toBe(200);
    expect((await b.call(me, "/api/auth/me")).body!.user).not.toBeNull(); // this device stays signed in
    expect((await other.call(me, "/api/auth/me")).body!.user).toBeNull(); // the other one is signed out

    expect((await browser().call(login, "/api/auth/login", { body: { email, password: STRONG } })).status).toBe(401);
    expect((await browser().call(login, "/api/auth/login", { body: { email, password: NEW } })).status).toBe(200);
  });

  it("needs the current password, and counts wrong guesses toward the lockout", async () => {
    const { b, email } = await signUp();
    const codes: number[] = [];
    for (let i = 0; i < 5; i++) codes.push((await b.call(changePassword, "/api/auth/password", { body: { currentPassword: `wrong ${i} wrong`, newPassword: NEW } })).status);
    expect(codes).toEqual([400, 400, 400, 400, 429]);
    expect((await browser().call(login, "/api/auth/login", { body: { email, password: STRONG } })).status).toBe(429); // locked out of sign-in too
  });

  it.each([
    ["short", /at least 10/],
    ["password123", /too common/],
    [STRONG, /different/],
  ])("refuses the new password %j", async (newPassword, message) => {
    const { b } = await signUp();
    const r = await b.call(changePassword, "/api/auth/password", { body: { currentPassword: STRONG, newPassword } });
    expect(r.status).toBe(400);
    expect(r.body!.error).toMatch(message);
  });

  it("is for signed-in users only, and refuses a cross-site request", async () => {
    expect((await browser().call(changePassword, "/api/auth/password", { body: { currentPassword: STRONG, newPassword: NEW } })).status).toBe(401);
    const { b } = await signUp();
    expect((await b.call(changePassword, "/api/auth/password", { body: { currentPassword: STRONG, newPassword: NEW }, origin: "https://evil.example" })).status).toBe(403);
  });
});

describe("what an account can reach", () => {
  it("only its own plans, with the session alone", async () => {
    const [a, b] = [await signUp(), await signUp()];
    await savePlan(makePlan({ id: PLAN_A, company: "AnaPlan" }), EMPTY_CHARTS, a.user.id, "s");
    expect((await a.b.call(getPlan, `/api/plans/${PLAN_A}`, { id: PLAN_A })).status).toBe(200);
    const theirs = await b.b.call(getPlan, `/api/plans/${PLAN_A}`, { id: PLAN_A });
    expect(theirs.status).toBe(404);
    expect(JSON.stringify(theirs.body)).not.toContain("AnaPlan");
    await (await planStore()).deletePlan(PLAN_A, a.user.id);
  });

  it("nothing once the account is disabled, even with a valid cookie", async () => {
    const a = await signUp();
    await savePlan(makePlan({ id: PLAN_B, company: "AnaPlan" }), EMPTY_CHARTS, a.user.id, "s");
    expect((await a.b.call(listPlans, "/api/plans")).body!.plans).toHaveLength(1);
    await (await planStore()).setDisabled(a.user.id, true);
    const after = await a.b.call(listPlans, "/api/plans");
    expect(after.status).toBe(200);
    expect(after.body!.plans).toEqual([]); // treated as a guest, and a guest is not this owner
    expect((await a.b.call(me, "/api/auth/me")).body!.user).toBeNull();
    await (await planStore()).deletePlan(PLAN_B, a.user.id);
  });
});
