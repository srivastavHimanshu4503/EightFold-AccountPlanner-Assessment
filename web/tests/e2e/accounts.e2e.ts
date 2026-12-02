/**
 * Accounts, sessions and plan isolation against the real built server, over real HTTP with real cookies.
 * Guest mode is on (the default), and one administrator is configured through ADMIN_EMAILS.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { STRONG, clientFor, email, type Client } from "./client";
import { guestIdOf, seedPlan } from "./seed";
import { startServer, type RunningServer } from "./server";

const BOSS = email("boss");
const PLAN_A = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
const PLAN_B = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb";

let server: RunningServer;
const newClient = () => clientFor(server.url);

async function signUp(c: Client, address = email()) {
  const r = await c.post("/api/auth/register", { email: address, password: STRONG });
  expect(r.status, r.text).toBe(201);
  return { address, id: r.json.user.id as string };
}

beforeAll(async () => {
  server = await startServer({ ADMIN_EMAILS: BOSS });
});
afterAll(async () => {
  await server?.cleanup();
});

describe("probes", () => {
  it("answers the liveness probe without any sign-in and reveals nothing else", async () => {
    const r = await newClient().get("/api/healthz");
    expect(r.status).toBe(200);
    expect(r.json).toEqual({ ok: true });
  });

  it("reports that scheduled refresh is not configured instead of running anything", async () => {
    const r = await newClient().post("/api/cron/refresh");
    expect(r.status).toBe(503);
  });

  it("tells a visitor how the server is set up", async () => {
    const r = await newClient().get("/api/auth/me");
    expect(r.status).toBe(200);
    expect(r.json).toMatchObject({ user: null, requireAccount: false, registrationOpen: true });
  });
});

describe("sign-up, session cookie and sign-out", () => {
  it("creates an account and sets a session cookie that JavaScript cannot read", async () => {
    const c = newClient();
    const address = email();
    const r = await c.post("/api/auth/register", { email: address, password: STRONG });
    expect(r.status).toBe(201);
    expect(r.json.user).toMatchObject({ email: address, role: "member" });
    expect(JSON.stringify(r.json)).not.toMatch(/hash|password|scrypt/i);

    const cookie = r.setCookies.find((s) => s.startsWith("ap_session="));
    expect(cookie).toBeTruthy();
    expect(cookie).toMatch(/HttpOnly/i);
    expect(cookie).toMatch(/SameSite=Lax/i);
    expect(cookie).toMatch(/Path=\//);
    expect(cookie).not.toMatch(/Secure/i); // plain http here; Secure is added behind https (unit tested)
    expect(c.cookie("ap_session")).toMatch(/^[A-Za-z0-9_-]{40,}$/);

    const me = await c.get("/api/auth/me");
    expect(me.json.user).toMatchObject({ email: address, role: "member" });
  });

  it("rejects a duplicate email in any letter case, a weak password and a malformed address", async () => {
    const c = newClient();
    const { address } = await signUp(c);
    const again = await newClient().post("/api/auth/register", { email: address.toUpperCase(), password: STRONG });
    expect(again.status).toBe(409);
    expect((await newClient().post("/api/auth/register", { email: email(), password: "short" })).status).toBe(400);
    expect((await newClient().post("/api/auth/register", { email: "not-an-email", password: STRONG })).status).toBe(400);
  });

  it("ends the session on the server at sign-out, so a copied cookie stops working", async () => {
    const c = newClient();
    await signUp(c);
    const stolen = c.cookie("ap_session")!;

    expect((await c.post("/api/auth/logout")).status).toBe(200);
    expect(c.cookie("ap_session")).toBeUndefined();

    const replay = newClient();
    replay.setCookie("ap_session", stolen);
    const me = await replay.get("/api/auth/me");
    expect(me.json.user).toBeNull();
  });

  it("signs in again with the same password and issues a different token each time", async () => {
    const first = newClient();
    const { address } = await signUp(first);
    const second = newClient();
    const r = await second.post("/api/auth/login", { email: address.toUpperCase(), password: STRONG });
    expect(r.status).toBe(200);
    expect(second.cookie("ap_session")).not.toBe(first.cookie("ap_session"));
    // Signing in elsewhere leaves the first session alone.
    expect((await first.get("/api/auth/me")).json.user.email).toBe(address);
  });

  it("answers an unknown email and a wrong password with the same 401 body", async () => {
    const { address } = await signUp(newClient());
    const wrong = await newClient().post("/api/auth/login", { email: address, password: "not the password at all" });
    const unknown = await newClient().post("/api/auth/login", { email: email("nobody"), password: "not the password at all" });
    expect(wrong.status).toBe(401);
    expect(unknown.status).toBe(401);
    expect(wrong.json).toEqual(unknown.json);
  });

  it("locks an account after 5 wrong passwords, refuses even the right one, and leaves other accounts alone", async () => {
    const { address } = await signUp(newClient());
    const bystander = await signUp(newClient());

    let last = await newClient().post("/api/auth/login", { email: address, password: "wrong password one" });
    for (let i = 2; i <= 5; i++) last = await newClient().post("/api/auth/login", { email: address, password: `wrong password ${i}` });
    expect(last.status).toBe(429);
    expect(last.headers.get("retry-after")).toBeTruthy();

    const right = await newClient().post("/api/auth/login", { email: address, password: STRONG });
    expect(right.status).toBe(429);
    expect(right.setCookies.some((s) => s.startsWith("ap_session="))).toBe(false);

    const other = await newClient().post("/api/auth/login", { email: bystander.address, password: STRONG });
    expect(other.status).toBe(200);
  });

  it("changes the password, ends the account's other sessions and keeps the current one", async () => {
    const laptop = newClient();
    const { address } = await signUp(laptop);
    const phone = newClient();
    await phone.post("/api/auth/login", { email: address, password: STRONG });

    const next = "another long passphrase 42";
    const wrong = await laptop.post("/api/auth/password", { currentPassword: "not my password", newPassword: next });
    expect(wrong.status).toBe(400);
    const ok = await laptop.post("/api/auth/password", { currentPassword: STRONG, newPassword: next });
    expect(ok.status, ok.text).toBe(200);

    expect((await laptop.get("/api/auth/me")).json.user).not.toBeNull();
    expect((await phone.get("/api/auth/me")).json.user).toBeNull();
    expect((await newClient().post("/api/auth/login", { email: address, password: STRONG })).status).toBe(401);
    expect((await newClient().post("/api/auth/login", { email: address, password: next })).status).toBe(200);
  });
});

describe("plans belong to their owner", () => {
  it("lets the owner list, open and export a plan in every format", async () => {
    const c = newClient();
    const { id } = await signUp(c);
    await seedPlan(server, id, { id: PLAN_A, company: "Acme" });

    const list = await c.get("/api/plans");
    expect(list.status).toBe(200);
    expect(list.json.plans.map((p: { id: string }) => p.id)).toEqual([PLAN_A]);

    const one = await c.get(`/api/plans/${PLAN_A}`);
    expect(one.status).toBe(200);
    expect(one.json.plan.company).toBe("Acme");

    const pdf = await c.get(`/api/export/${PLAN_A}?format=pdf`);
    expect(pdf.status).toBe(200);
    expect(pdf.headers.get("content-type")).toBe("application/pdf");
    expect(new TextDecoder().decode(pdf.bytes.slice(0, 5))).toBe("%PDF-");
    expect(pdf.headers.get("content-disposition")).toMatch(/attachment; filename="Acme_Account_Plan\.pdf"/);

    const pptx = await c.get(`/api/export/${PLAN_A}?format=pptx`);
    expect(pptx.status).toBe(200);
    expect([...pptx.bytes.slice(0, 2)]).toEqual([0x50, 0x4b]); // "PK": a zip container

    const md = await c.get(`/api/export/${PLAN_A}?format=md`);
    expect(md.text).toContain("Acme");
    const csv = await c.get(`/api/export/${PLAN_A}?format=csv`);
    expect(csv.headers.get("content-type")).toMatch(/text\/csv/);
    const js = await c.get(`/api/export/${PLAN_A}?format=json`);
    expect(js.json.plan.company).toBe("Acme");

    expect((await c.get(`/api/export/${PLAN_A}?format=exe`)).status).toBe(400);
  });

  it("hides one person's plan from another account with a plain 404, for read, export, history and delete", async () => {
    const alice = newClient();
    const bob = newClient();
    const a = await signUp(alice);
    await signUp(bob);
    await seedPlan(server, a.id, { id: PLAN_B, company: "Secret Co" });

    expect((await bob.get("/api/plans")).json.plans).toEqual([]);
    for (const path of [`/api/plans/${PLAN_B}`, `/api/export/${PLAN_B}?format=json`, `/api/plans/${PLAN_B}/changes`]) {
      const r = await bob.get(path);
      expect(r.status, path).toBe(404);
      expect(r.text, path).not.toContain("Secret Co");
    }
    // The schedule answers the same for a plan that is not yours as for one that does not exist: no schedule.\n    const theirs = await bob.get(`/api/plans/${PLAN_B}/watch`);\n    const nothing = await bob.get("/api/plans/00000000-0000-4000-8000-000000000000/watch");\n    expect(theirs.json).toEqual(nothing.json);\n    expect(theirs.json.watch).toBeNull();\n    expect((await bob.del(`/api/plans/${PLAN_B}`)).status).toBe(404);

    // Nothing Bob did touched it.
    expect((await alice.get(`/api/plans/${PLAN_B}`)).status).toBe(200);
  });

  it("does not let a signed-out browser open an account's plans with the guest cookie it still holds", async () => {
    const c = newClient();
    await c.get("/api/plans"); // becomes a guest
    const guestCookie = c.cookie("ap_uid")!;
    expect(guestCookie).toBeTruthy();

    const reg = await c.post("/api/auth/register", { email: email(), password: STRONG });
    expect(reg.json.user.id).toBe(guestIdOf(guestCookie)); // the account adopted the guest id
    const planId = "cccccccc-cccc-4ccc-8ccc-cccccccccccc";
    await seedPlan(server, reg.json.user.id, { id: planId, company: "Adopted Co" });
    expect((await c.get(`/api/plans/${planId}`)).status).toBe(200);

    await c.post("/api/auth/logout");
    c.setCookie("ap_uid", guestCookie); // the browser still has it
    const after = await c.get(`/api/plans/${planId}`);
    expect(after.status).toBe(404);
    expect((await c.get("/api/plans")).json.plans).toEqual([]);
  });

  it("keeps what a guest made when they sign up", async () => {
    const c = newClient();
    await c.get("/api/plans");
    const guestId = guestIdOf(c.cookie("ap_uid")!);
    const planId = "dddddddd-dddd-4ddd-8ddd-dddddddddddd";
    await seedPlan(server, guestId, { id: planId, company: "Made As Guest" });
    expect((await c.get("/api/plans")).json.plans).toHaveLength(1);

    await signUp(c);
    const list = await c.get("/api/plans");
    expect(list.json.plans.map((p: { id: string }) => p.id)).toEqual([planId]);
  });

  it("keeps two guests apart", async () => {
    const one = newClient();
    const two = newClient();
    await one.get("/api/plans");
    await two.get("/api/plans");
    const planId = "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee";
    await seedPlan(server, guestIdOf(one.cookie("ap_uid")!), { id: planId });
    expect((await one.get(`/api/plans/${planId}`)).status).toBe(200);
    expect((await two.get(`/api/plans/${planId}`)).status).toBe(404);
  });

  it("deletes only the owner's plan", async () => {
    const c = newClient();
    const { id } = await signUp(c);
    const planId = "ffffffff-ffff-4fff-8fff-ffffffffffff";
    await seedPlan(server, id, { id: planId });
    expect((await c.del(`/api/plans/${planId}`)).status).toBe(200);
    expect((await c.get(`/api/plans/${planId}`)).status).toBe(404);
  });
});

describe("share links", () => {
  it("opens a read-only page and PDF for anyone with the link, and nothing once it is ended", async () => {
    const owner = newClient();
    const { id } = await signUp(owner);
    const planId = "56565656-5656-4565-8565-565656565656";
    await seedPlan(server, id, { id: planId, company: "Linked Co", contacts: ["VP of Risk - owns losses"], call_opener: "Saw your Series D." });

    const made = await owner.post(`/api/plans/${planId}/share`);
    expect(made.status, made.text).toBe(201);
    const path = made.json.share.path as string;

    const stranger = newClient(); // no account, no cookies
    const page = await stranger.get(path);
    expect(page.status).toBe(200);
    expect(page.text).toContain("Linked Co");
    expect(page.text).toContain("Who to contact");
    expect(page.text).toContain("Saw your Series D.");
    expect(page.text).toMatch(/<meta name="robots" content="noindex, nofollow"/);
    expect(page.headers.get("referrer-policy")).toBe("no-referrer");
    expect(page.headers.get("x-robots-tag")).toBe("noindex, nofollow");
    expect(page.headers.get("cache-control")).toMatch(/no-store/);
    expect(page.setCookies.some((c) => c.startsWith("ap_uid="))).toBe(false); // reading a link makes no guest

    const pdf = await stranger.get(`${path}/pdf`);
    expect(pdf.status).toBe(200);
    expect(new TextDecoder().decode(pdf.bytes.slice(0, 5))).toBe("%PDF-");

    expect((await stranger.get(`/api/plans/${planId}`)).status).toBe(404); // the link opens the page, not the API

    await owner.del(`/api/plans/${planId}/share`);
    expect((await stranger.get(path)).status).toBe(404);
    expect((await stranger.get(`${path}/pdf`)).status).toBe(404);
    expect((await stranger.get(`/s/${"A".repeat(43)}`)).status).toBe(404);
  });

  it("gives the owner the brief as a one-page PDF download", async () => {
    const c = newClient();
    const { id } = await signUp(c);
    const planId = "57575757-5757-4575-8575-575757575757";
    await seedPlan(server, id, { id: planId, company: "Brief Co" });
    const r = await c.get(`/api/export/${planId}?format=brief`);
    expect(r.status).toBe(200);
    expect(r.headers.get("content-disposition")).toBe('attachment; filename="Brief_Co_Meeting_Brief.pdf"');
    expect((new TextDecoder("latin1").decode(r.bytes).match(/\/Type \/Page\b/g) ?? []).length).toBe(1);
  });
});

describe("what you sell", () => {
  it("keeps each account's product profile private, and survives sign-out and sign-in", async () => {
    const alice = newClient();
    const { address } = await signUp(alice);
    const saved = await alice.put("/api/profile", { company: "Sift", product: "A fraud detection API for marketplaces", competitors: ["Riskified"] });
    expect(saved.status, saved.text).toBe(200);

    const bob = newClient();
    await signUp(bob);
    expect((await bob.get("/api/profile")).json.profile).toBeNull();
    expect((await bob.put("/api/profile", { product: "x" })).status).toBe(400);

    await alice.post("/api/auth/logout");
    expect((await alice.get("/api/profile")).json.profile).toBeNull(); // a signed-out browser is a new guest
    await alice.post("/api/auth/login", { email: address, password: STRONG });
    expect((await alice.get("/api/profile")).json.profile).toMatchObject({ company: "Sift", competitors: ["Riskified"] });
    expect((await alice.request("/api/profile", { method: "PUT", body: { product: "Something else entirely" }, origin: "https://evil.example" })).status).toBe(403);
  });
});

describe("cross-site requests", () => {
  it("blocks state-changing calls that carry another site's Origin, and changes nothing", async () => {
    const c = newClient();
    const { address, id } = await signUp(c);
    const planId = "99999999-9999-4999-8999-999999999999";
    await seedPlan(server, id, { id: planId });

    const evil = "https://evil.example";
    expect((await c.del(`/api/plans/${planId}`, { origin: evil })).status).toBe(403);
    expect((await c.post("/api/auth/logout", {}, { origin: evil })).status).toBe(403);
    expect((await c.post("/api/auth/password", { currentPassword: STRONG, newPassword: "a different long one 7" }, { origin: evil })).status).toBe(403);
    expect((await newClient().post("/api/auth/login", { email: address, password: STRONG }, { origin: evil })).status).toBe(403);

    expect((await c.get(`/api/plans/${planId}`)).status).toBe(200);
    expect((await c.get("/api/auth/me")).json.user).not.toBeNull();
  });
});

describe("administration", () => {
  it("makes only the configured email an administrator, and keeps members out of the admin API", async () => {
    const boss = newClient();
    const r = await boss.post("/api/auth/register", { email: BOSS, password: STRONG });
    expect(r.json.user.role).toBe("admin");

    const member = newClient();
    await signUp(member);
    expect((await member.get("/api/admin/users")).status).toBe(403);
    expect((await member.post("/api/admin/users", { email: email(), password: STRONG })).status).toBe(403);
    expect((await newClient().get("/api/admin/users")).status).toBe(401);

    const list = await boss.get("/api/admin/users");
    expect(list.status).toBe(200);
    expect(JSON.stringify(list.json)).not.toMatch(/hash|scrypt/i);
  });

  it("lets an administrator create, demote and disable accounts, and a disabled account loses access at once", async () => {
    const boss = newClient();
    const first = await boss.post("/api/auth/login", { email: BOSS, password: STRONG });
    expect(first.status).toBe(200);

    const address = email("made");
    const made = await boss.post("/api/admin/users", { email: address, password: STRONG });
    expect(made.status).toBe(201);
    const userId = made.json.user.id as string;

    const worker = newClient();
    expect((await worker.post("/api/auth/login", { email: address, password: STRONG })).status).toBe(200);
    expect((await worker.get("/api/plans")).status).toBe(200);

    const off = await boss.patch(`/api/admin/users/${userId}`, { disabled: true });
    expect(off.status).toBe(200);
    expect(off.json.user.disabled).toBe(true);
    expect((await worker.get("/api/auth/me")).json.user).toBeNull();
    const again = await newClient().post("/api/auth/login", { email: address, password: STRONG });
    expect(again.status).toBe(403);

    await boss.patch(`/api/admin/users/${userId}`, { disabled: false });
    expect((await newClient().post("/api/auth/login", { email: address, password: STRONG })).status).toBe(200);
  });

  it("recovers a forgotten, locked-out password: the administrator sets a new one and the old sessions die", async () => {
    const boss = newClient();
    await boss.post("/api/auth/login", { email: BOSS, password: STRONG });
    const victim = newClient();
    const { address, id } = await signUp(victim);
    for (let i = 0; i < 5; i++) await newClient().post("/api/auth/login", { email: address, password: `forgotten attempt ${i}` });
    expect((await newClient().post("/api/auth/login", { email: address, password: STRONG })).status).toBe(429);

    const next = "a replacement passphrase 99";
    expect((await boss.patch(`/api/admin/users/${id}`, { newPassword: "short" })).status).toBe(400);
    const ok = await boss.patch(`/api/admin/users/${id}`, { newPassword: next });
    expect(ok.status, ok.text).toBe(200);
    expect(ok.text).not.toContain(next);

    expect((await victim.get("/api/auth/me")).json.user).toBeNull(); // the old session is gone
    expect((await newClient().post("/api/auth/login", { email: address, password: STRONG })).status).toBe(401);
    expect((await newClient().post("/api/auth/login", { email: address, password: next })).status).toBe(200);

    const meId = (await boss.get("/api/auth/me")).json.user.id as string;
    expect((await boss.patch(`/api/admin/users/${meId}`, { newPassword: next })).status).toBe(400); // not your own
    expect((await newClient().patch(`/api/admin/users/${id}`, { newPassword: next })).status).toBe(401); // not signed in
  });
  it("refuses to demote or disable the last administrator", async () => {
    const boss = newClient();
    await boss.post("/api/auth/login", { email: BOSS, password: STRONG });
    const me = (await boss.get("/api/auth/me")).json.user;
    const users = (await boss.get("/api/admin/users")).json.users as { id: string; role: string; disabled: boolean }[];
    const admins = users.filter((u) => u.role === "admin" && !u.disabled);
    expect(admins.map((u) => u.id)).toEqual([me.id]);

    expect((await boss.patch(`/api/admin/users/${me.id}`, { role: "member" })).status).toBe(409);
    expect((await boss.patch(`/api/admin/users/${me.id}`, { disabled: true })).status).toBe(409);
    expect((await boss.get("/api/admin/users")).status).toBe(200);
  });
});

describe("a restart", () => {
  it("keeps accounts, sessions and plans because they live in the database, not in the process", async () => {
    const c = newClient();
    const { address, id } = await signUp(c);
    const planId = "12121212-1212-4121-8121-121212121212";
    await seedPlan(server, id, { id: planId, company: "Durable Co" });

    await server.restart();

    expect((await c.get("/api/auth/me")).json.user.email).toBe(address);
    expect((await c.get(`/api/plans/${planId}`)).json.plan.company).toBe("Durable Co");
    expect((await newClient().post("/api/auth/login", { email: address, password: STRONG })).status).toBe(200);
  });
});


