/**
 * The access gates in front of the app (proxy.ts), against the real built server:
 * REQUIRE_ACCOUNT (no guest mode), ALLOW_REGISTRATION=false, ACCESS_PASSWORD, and the two stacked.
 */
import { afterAll, describe, expect, it } from "vitest";
import { STRONG, clientFor, email } from "./client";
import { FROM, SMTP_PASS, SMTP_USER, startInbox } from "../smtp";
import { seedPlan } from "./seed";
import { startServer, type RunningServer } from "./server";

const servers: RunningServer[] = [];
/** The server may answer with a relative Location; resolve it so the path and query can be read. */
const where = (location: string | null) => new URL(location ?? "", "http://placeholder.invalid");
async function boot(env: Record<string, string>) {
  const s = await startServer(env);
  servers.push(s);
  return s;
}
afterAll(async () => {
  for (const s of servers) await s.cleanup();
});

describe("REQUIRE_ACCOUNT=true", () => {
  it("sends signed-out pages to /signin, answers APIs with 401, and leaves the sign-in paths open", async () => {
    const s = await boot({ REQUIRE_ACCOUNT: "true" });
    const c = clientFor(s.url);

    const page = await c.get("/");
    expect(page.status).toBe(307);
    expect(where(page.location).pathname).toBe("/signin");
    expect(where(page.location).searchParams.get("next")).toBe("/");
    expect(where((await c.get("/profile")).location).pathname).toBe("/signin");
    const deep = await c.get("/account?x=1");
    expect(where(deep.location).searchParams.get("next")).toBe("/account?x=1");

    for (const path of ["/api/plans", "/api/health", "/api/admin/users", "/api/profile"]) {
      const r = await c.get(path);
      expect(r.status, path).toBe(401);
      expect(r.json, path).toMatchObject({ signIn: true, accountRequired: true });
    }

    expect((await c.get("/signin")).status).toBe(200);
    expect((await c.get("/api/healthz")).status).toBe(200);
    const me = await c.get("/api/auth/me");
    expect(me.json).toMatchObject({ user: null, requireAccount: true });
  });

  it("stops a made-up session cookie at the API even though the proxy only checks its shape", async () => {
    const s = await boot({ REQUIRE_ACCOUNT: "true" });
    const c = clientFor(s.url);
    c.setCookie("ap_session", "A".repeat(43));
    const r = await c.get("/api/plans");
    expect(r.status).toBe(401);
    expect(r.json.accountRequired).toBe(true);
  });

  it("gives a signed-in account normal access, and a guest cookie none", async () => {
    const s = await boot({ REQUIRE_ACCOUNT: "true" });
    const c = clientFor(s.url);
    expect((await c.post("/api/auth/register", { email: email(), password: STRONG })).status).toBe(201);
    expect((await c.get("/api/plans")).status).toBe(200);
    expect((await c.get("/")).status).toBe(200);

    await c.post("/api/auth/logout");
    expect((await c.get("/api/plans")).status).toBe(401);
    expect((await c.get("/")).status).toBe(307);
  });

  it("gives a guest identity no access, even with its cookie in hand", async () => {
    const s = await boot({ REQUIRE_ACCOUNT: "true" });
    const c = clientFor(s.url);
    await c.get("/api/auth/me"); // the open endpoint may hand out a guest cookie; it must not be worth anything
    c.setCookie("ap_session", "A".repeat(43)); // get past the proxy's shape check
    for (const path of ["/api/plans", "/api/health"]) expect((await c.get(path)).status, path).toBe(401);
  });
});

describe("ALLOW_REGISTRATION=false", () => {
  it("closes sign-up, still lets a configured administrator in, and lets that administrator add people", async () => {
    const boss = email("boss");
    const s = await boot({ ALLOW_REGISTRATION: "false", ADMIN_EMAILS: boss });

    const closed = await clientFor(s.url).post("/api/auth/register", { email: email(), password: STRONG });
    expect(closed.status).toBe(403);
    expect((await clientFor(s.url).get("/api/auth/me")).json.registrationOpen).toBe(false);

    const admin = clientFor(s.url);
    const reg = await admin.post("/api/auth/register", { email: boss, password: STRONG });
    expect(reg.status).toBe(201);
    expect(reg.json.user.role).toBe("admin");

    const address = email("invited");
    expect((await admin.post("/api/admin/users", { email: address, password: STRONG })).status).toBe(201);
    expect((await clientFor(s.url).post("/api/auth/login", { email: address, password: STRONG })).status).toBe(200);
  });
});

describe("ACCESS_PASSWORD (shared password in front of everything)", () => {
  const SHARED = "the-shared-password-1234";

  it("blocks pages and APIs until the password is given, including account sign-in", async () => {
    const s = await boot({ ACCESS_PASSWORD: SHARED });
    const c = clientFor(s.url);

    const page = await c.get("/");
    expect(page.status).toBe(307);
    expect(where(page.location).pathname).toBe("/login");
    expect((await c.get("/api/plans")).status).toBe(401);
    expect((await c.post("/api/auth/register", { email: email(), password: STRONG })).status).toBe(401);
    expect((await c.get("/api/healthz")).status).toBe(200);
    expect((await c.get("/login")).status).toBe(200);

    expect((await c.post("/api/login", { password: "not the password" })).status).toBe(401);
    const ok = await c.post("/api/login", { password: SHARED });
    expect(ok.status).toBe(200);
    expect(ok.setCookies.some((x) => /HttpOnly/i.test(x))).toBe(true);

    expect((await c.get("/api/plans")).status).toBe(200);
    expect((await c.post("/api/auth/register", { email: email(), password: STRONG })).status).toBe(201);
  });

  it("lets a share link through, because the link is its own credential", async () => {
    const s = await boot({ ACCESS_PASSWORD: SHARED, REQUIRE_ACCOUNT: "true" });
    const owner = clientFor(s.url);
    await owner.post("/api/login", { password: SHARED });
    const { id } = (await owner.post("/api/auth/register", { email: email(), password: STRONG })).json.user;
    const planId = "58585858-5858-4585-8585-585858585858";
    await seedPlan(s, id, { id: planId, company: "Gated Co" });
    const path = (await owner.post(`/api/plans/${planId}/share`)).json.share.path as string;

    const stranger = clientFor(s.url);
    const page = await stranger.get(path);
    expect(page.status).toBe(200);
    expect(page.text).toContain("Gated Co");
    expect((await stranger.get("/")).status).toBe(307); // the rest of the app is still behind the password
  });

  it("is not bypassed by an account session alone, when both gates are on", async () => {
    const s = await boot({ ACCESS_PASSWORD: SHARED, REQUIRE_ACCOUNT: "true" });
    const c = clientFor(s.url);
    c.setCookie("ap_session", "A".repeat(43));
    const r = await c.get("/api/plans");
    expect(r.status).toBe(401);
    expect(r.json.accountRequired).toBeUndefined(); // stopped at the first gate: password, not account

    await c.post("/api/login", { password: SHARED });
    c.clear();
    c.setCookie("ap_session", "A".repeat(43));
    const second = await c.get("/api/plans");
    expect(second.status).toBe(401); // no password cookie now (cleared)
  });

  it("asks for the password first, then for an account", async () => {
    const s = await boot({ ACCESS_PASSWORD: SHARED, REQUIRE_ACCOUNT: "true" });
    const c = clientFor(s.url);
    expect(where((await c.get("/")).location).pathname).toBe("/login");
    await c.post("/api/login", { password: SHARED });
    expect(where((await c.get("/")).location).pathname).toBe("/signin");
    await c.post("/api/auth/register", { email: email(), password: STRONG });
    expect((await c.get("/")).status).toBe(200);
  });
});

describe("email", () => {
  it("sends a real test email from the built server through SMTP, to the signed-in account only", async () => {
    const inbox = await startInbox();
    try {
      const s = await boot({ SMTP_HOST: "127.0.0.1", SMTP_PORT: String(inbox.port), SMTP_USER, SMTP_PASS, MAIL_FROM: FROM, APP_URL: "https://planner.example.com" });
      const c = clientFor(s.url);
      const address = email("mail");
      await c.post("/api/auth/register", { email: address, password: STRONG });
      expect((await c.get("/api/account/email")).json).toEqual({ configured: true, to: address, linksTo: "https://planner.example.com" });
      const r = await c.post("/api/account/email", { to: "someone-else@example.com" });
      expect(r.status, r.text).toBe(200);
      expect(inbox.messages).toHaveLength(1);
      expect(inbox.messages[0].to && !Array.isArray(inbox.messages[0].to) ? inbox.messages[0].to.text : "").toBe(address);
      expect((await clientFor(s.url).post("/api/account/email")).status).toBe(401); // a guest cannot send
    } finally {
      await inbox.close();
    }
  });
});

describe("scheduled refresh endpoint", () => {
  const CRON = "cron-secret-0123456789abcdef";

  it("is open to the scheduler's secret only, and not behind the shared password", async () => {
    const s = await boot({ CRON_SECRET: CRON, ACCESS_PASSWORD: "the-shared-password-1234", REQUIRE_ACCOUNT: "true" });
    const c = clientFor(s.url);

    const none = await c.post("/api/cron/refresh");
    expect(none.status).toBe(401);
    expect(none.headers.get("www-authenticate")).toBe("Bearer");
    const wrong = await c.post("/api/cron/refresh", {}, { headers: { authorization: "Bearer nope" } });
    expect(wrong.status).toBe(401);

    // With nothing due it claims nothing and calls no model.
    const ok = await c.post("/api/cron/refresh", {}, { headers: { authorization: `Bearer ${CRON}` } });
    expect(ok.status, ok.text).toBe(200);
    expect(ok.json).toMatchObject({ claimed: 0, refreshed: 0, failed: 0 });
  });
});


