/** What the administrator endpoints do once the caller is allowed in. Who may call them is covered in authorization.test.ts. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { GET as listUsers, POST as createUser } from "@/app/api/admin/users/route";
import { PATCH as patchUser } from "@/app/api/admin/users/[id]/route";
import { POST as login } from "@/app/api/auth/login/route";
import { GET as me } from "@/app/api/auth/me/route";
import { POST as register } from "@/app/api/auth/register/route";
import { GET as listPlans } from "@/app/api/plans/route";
import { planStore, savePlan } from "@/lib/db";
import { EMPTY_CHARTS, makePlan } from "./fixtures";
import { STRONG, browser, freshEmail, type Browser } from "./browser";

beforeEach(() => {
  (globalThis as unknown as { __rate?: Map<string, number[]> }).__rate?.clear();
});
afterEach(() => vi.unstubAllEnvs());

async function account(email = freshEmail(), asAdmin = false) {
  const b = browser();
  if (asAdmin) vi.stubEnv("ADMIN_EMAILS", email);
  const r = await b.call(register, "/api/auth/register", { body: { email, password: STRONG } });
  expect(r.status, JSON.stringify(r.body)).toBe(201);
  vi.unstubAllEnvs();
  return { b, email, id: r.body!.user.id as string };
}
const patch = (b: Browser, id: string, body: unknown) => b.call(patchUser, `/api/admin/users/${id}`, { method: "PATCH", id, body });

describe("listing accounts", () => {
  it("lists every account with its role and status, and never a hash or a session", async () => {
    const admin = await account(freshEmail("boss"), true);
    const member = await account(freshEmail("member"));
    const r = await admin.b.call(listUsers, "/api/admin/users");
    expect(r.status).toBe(200);
    const rows = r.body!.users as { id: string; email: string; role: string; disabled: boolean }[];
    expect(rows.find((u) => u.id === member.id)).toMatchObject({ email: member.email, role: "member", disabled: false });
    expect(rows.find((u) => u.id === admin.id)).toMatchObject({ role: "admin" });
    expect(JSON.stringify(r.body)).not.toMatch(/hash|scrypt|token|session|failed|locked/i);
  });
});

describe("creating an account for someone", () => {
  it("creates a working account that can sign in, with the role asked for", async () => {
    const admin = await account(freshEmail("boss"), true);
    const email = freshEmail("newhire");
    const r = await admin.b.call(createUser, "/api/admin/users", { body: { email, password: "first password for them", role: "member" } });
    expect(r.status).toBe(201);
    expect(r.body!.user).toMatchObject({ email, role: "member", disabled: false });
    expect(JSON.stringify(r.body)).not.toMatch(/hash|scrypt/i);

    const theirs = browser();
    expect((await theirs.call(login, "/api/auth/login", { body: { email, password: "first password for them" } })).status).toBe(200);
    expect((await theirs.call(me, "/api/auth/me")).body!.user).toMatchObject({ email, role: "member" });
  });

  it("works while public sign-up is closed, which is what it is for", async () => {
    const admin = await account(freshEmail("boss"), true);
    vi.stubEnv("ALLOW_REGISTRATION", "false");
    const email = freshEmail("invited");
    expect((await browser().call(register, "/api/auth/register", { body: { email, password: STRONG } })).status).toBe(403);
    expect((await admin.b.call(createUser, "/api/admin/users", { body: { email, password: STRONG } })).status).toBe(201);
  });

  it("can create another administrator, and defaults to member", async () => {
    const admin = await account(freshEmail("boss"), true);
    const a = await admin.b.call(createUser, "/api/admin/users", { body: { email: freshEmail("co"), password: STRONG, role: "admin" } });
    const m = await admin.b.call(createUser, "/api/admin/users", { body: { email: freshEmail("plain"), password: STRONG } });
    expect(a.body!.user.role).toBe("admin");
    expect(m.body!.user.role).toBe("member");
  });

  it.each([
    [{ email: "bad", password: STRONG }, 400, /valid email/i],
    [{ email: freshEmail(), password: "short" }, 400, /at least 10/],
    [{ email: freshEmail(), password: STRONG, role: "root" }, 400, /email address, a password/i],
    [{}, 400, /email address, a password/i],
  ])("rejects bad input %#", async (body, status, message) => {
    const admin = await account(freshEmail("boss"), true);
    const r = await admin.b.call(createUser, "/api/admin/users", { body });
    expect(r.status).toBe(status);
    expect(r.body!.error).toMatch(message);
  });

  it("refuses an address that already has an account", async () => {
    const admin = await account(freshEmail("boss"), true);
    const existing = await account();
    const r = await admin.b.call(createUser, "/api/admin/users", { body: { email: existing.email.toUpperCase(), password: STRONG } });
    expect(r.status).toBe(409);
  });
});

describe("changing an account", () => {
  it("promotes and demotes, and the change applies to the very next request", async () => {
    const admin = await account(freshEmail("boss"), true);
    const member = await account();
    expect((await member.b.call(listUsers, "/api/admin/users")).status).toBe(403);

    const up = await patch(admin.b, member.id, { role: "admin" });
    expect(up.status).toBe(200);
    expect(up.body!.user).toMatchObject({ id: member.id, role: "admin" });
    expect((await member.b.call(listUsers, "/api/admin/users")).status).toBe(200); // no new sign-in needed

    expect((await patch(admin.b, member.id, { role: "member" })).status).toBe(200);
    expect((await member.b.call(listUsers, "/api/admin/users")).status).toBe(403);
  });

  it("disabling signs the person out everywhere at once, and enabling lets them sign in again", async () => {
    const admin = await account(freshEmail("boss"), true);
    const member = await account();
    const second = browser();
    await second.call(login, "/api/auth/login", { body: { email: member.email, password: STRONG } });
    await savePlan(makePlan({ id: "50000000-0000-4000-8000-0000000000c1", company: "Theirs" }), EMPTY_CHARTS, member.id, "s");

    const off = await patch(admin.b, member.id, { disabled: true });
    expect(off.status).toBe(200);
    expect(off.body!.user.disabled).toBe(true);
    for (const b of [member.b, second]) {
      expect((await b.call(me, "/api/auth/me")).body!.user).toBeNull();
      expect(JSON.stringify((await b.call(listPlans, "/api/plans")).body)).not.toContain("Theirs");
    }
    expect((await browser().call(login, "/api/auth/login", { body: { email: member.email, password: STRONG } })).status).toBe(403);

    expect((await patch(admin.b, member.id, { disabled: false })).status).toBe(200);
    const back = browser();
    expect((await back.call(login, "/api/auth/login", { body: { email: member.email, password: STRONG } })).status).toBe(200);
    expect(JSON.stringify((await back.call(listPlans, "/api/plans")).body)).toContain("Theirs"); // their plans were kept
    await (await planStore()).deletePlan("50000000-0000-4000-8000-0000000000c1", member.id);
  });

  it("can change role and status in one request", async () => {
    const admin = await account(freshEmail("boss"), true);
    const member = await account();
    const r = await patch(admin.b, member.id, { role: "admin", disabled: true });
    expect(r.body!.user).toMatchObject({ role: "admin", disabled: true });
  });

  it("never removes the last enabled administrator: not by demoting them, not by disabling them", async () => {
    const store = await planStore();
    // Make this administrator the only enabled one, whatever earlier tests left behind.
    const admin = await account(freshEmail("only-boss"), true);
    for (const u of await store.listUsers()) if (u.role === "admin" && u.id !== admin.id) await store.setDisabled(u.id, true);
    expect(await store.countActiveAdmins()).toBe(1);

    const demote = await patch(admin.b, admin.id, { role: "member" });
    expect(demote.status).toBe(409);
    expect(demote.body!.error).toMatch(/at least one/i);
    expect((await patch(admin.b, admin.id, { disabled: true })).status).toBe(409);
    expect((await admin.b.call(me, "/api/auth/me")).body!.user).toMatchObject({ role: "admin" }); // still signed in, still admin
    expect(await store.countActiveAdmins()).toBe(1);
  });

  it("lets an administrator step down once someone else can take over", async () => {
    const store = await planStore();
    const admin = await account(freshEmail("leaving-boss"), true);
    const successor = await account();
    expect((await patch(admin.b, successor.id, { role: "admin" })).status).toBe(200);
    expect((await patch(successor.b, admin.id, { role: "member" })).status).toBe(200);
    expect((await store.getUser(admin.id))?.role).toBe("member");
  });

  it.each([
    ["not an id", "nope", { role: "admin" }, 400],
    ["an unknown account", "60000000-0000-4000-8000-000000000999", { role: "admin" }, 404],
  ])("answers %s clearly", async (_n, id, body, status) => {
    const admin = await account(freshEmail("boss"), true);
    expect((await patch(admin.b, id, body)).status).toBe(status);
  });

  it.each([
    [{}],
    [{ role: "root" }],
    [{ disabled: "yes" }],
    [{ role: 1 }],
    [{ password: "x" }],
    [{ email: "other@example.com" }],
  ])("refuses a body that changes nothing allowed: %j", async (body) => {
    const admin = await account(freshEmail("boss"), true);
    const member = await account();
    const r = await patch(admin.b, member.id, body);
    expect(r.status).toBe(400);
    expect((await (await planStore()).getUser(member.id))?.email).toBe(member.email); // unchanged
  });

  it("ignores extra fields instead of applying them (no mass assignment)", async () => {
    const admin = await account(freshEmail("boss"), true);
    const member = await account();
    const r = await patch(admin.b, member.id, { disabled: false, email: "hijack@example.com", passwordHash: "x", id: "y" });
    expect(r.status).toBe(200);
    const after = await (await planStore()).findUserByEmail(member.email);
    expect(after).not.toBeNull();
    expect(after!.passwordHash).toMatch(/^scrypt\$/);
  });
});

describe("resetting someone's password (how a forgotten one is recovered)", () => {
  const NEW = "a brand new passphrase 2026";

  it("sets the new password, ends every session of that person, and the old password stops working", async () => {
    const admin = await account(freshEmail("boss"), true);
    const member = await account();
    const second = browser();
    await second.call(login, "/api/auth/login", { body: { email: member.email, password: STRONG } });

    const r = await patch(admin.b, member.id, { newPassword: NEW });
    expect(r.status, JSON.stringify(r.body)).toBe(200);
    expect(JSON.stringify(r.body)).not.toMatch(/hash|scrypt|passphrase/i); // never echoes the password back

    expect((await member.b.call(me, "/api/auth/me")).body!.user).toBeNull();
    expect((await second.call(me, "/api/auth/me")).body!.user).toBeNull();
    expect((await browser().call(login, "/api/auth/login", { body: { email: member.email, password: STRONG } })).status).toBe(401);
    expect((await browser().call(login, "/api/auth/login", { body: { email: member.email, password: NEW } })).status).toBe(200);
  });

  it("also unlocks a locked account, so it can be used to help someone who was locked out", async () => {
    const admin = await account(freshEmail("boss"), true);
    const member = await account();
    for (let i = 0; i < 5; i++) await browser().call(login, "/api/auth/login", { body: { email: member.email, password: `wrong guess number ${i}` } });
    expect((await browser().call(login, "/api/auth/login", { body: { email: member.email, password: STRONG } })).status).toBe(429);

    expect((await patch(admin.b, member.id, { newPassword: NEW })).status).toBe(200);
    expect((await browser().call(login, "/api/auth/login", { body: { email: member.email, password: NEW } })).status).toBe(200);
  });

  it("applies the same password rules as sign-up, and a rejected request changes nothing else", async () => {
    const admin = await account(freshEmail("boss"), true);
    const member = await account();
    for (const bad of ["short", "x".repeat(129), "password123", member.email]) {
      const r = await patch(admin.b, member.id, { newPassword: bad, role: "admin", disabled: true });
      expect(r.status, bad).toBe(400);
    }
    const after = await (await planStore()).getUser(member.id);
    expect(after).toMatchObject({ role: "member", disabled: false });
    expect((await member.b.call(me, "/api/auth/me")).body!.user).not.toBeNull(); // still signed in
    expect((await browser().call(login, "/api/auth/login", { body: { email: member.email, password: STRONG } })).status).toBe(200);
  });

  it("refuses to reset the administrator's own password: that needs the current one", async () => {
    const admin = await account(freshEmail("boss"), true);
    const r = await patch(admin.b, admin.id, { newPassword: NEW });
    expect(r.status).toBe(400);
    expect(r.body!.error).toMatch(/Account page/i);
    expect((await browser().call(login, "/api/auth/login", { body: { email: admin.email, password: STRONG } })).status).toBe(200);
  });

  it("answers 404 for an account that does not exist", async () => {
    const admin = await account(freshEmail("boss"), true);
    expect((await patch(admin.b, "60000000-0000-4000-8000-000000000998", { newPassword: NEW })).status).toBe(404);
  });

  it("is not available to members", async () => {
    const victim = await account();
    const member = await account();
    expect((await patch(member.b, victim.id, { newPassword: NEW })).status).toBe(403);
    expect((await browser().call(login, "/api/auth/login", { body: { email: victim.email, password: STRONG } })).status).toBe(200);
  });

  it("can be combined with other changes in one request", async () => {
    const admin = await account(freshEmail("boss"), true);
    const member = await account();
    const r = await patch(admin.b, member.id, { newPassword: NEW, role: "admin" });
    expect(r.status).toBe(200);
    expect(r.body!.user).toMatchObject({ role: "admin" });
    expect((await browser().call(login, "/api/auth/login", { body: { email: member.email, password: NEW } })).status).toBe(200);
  });
});