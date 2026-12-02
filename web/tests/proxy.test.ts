/** The proxy: two optional, optimistic gates in front of every page and API route. Neither touches the database. */
import { NextRequest } from "next/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { issueAccessCookie } from "@/lib/access";
import { newSessionToken } from "@/lib/auth/session";
import { proxy } from "@/proxy";

afterEach(() => vi.unstubAllEnvs());

const req = (path: string, headers: Record<string, string> = {}) => new NextRequest(`http://localhost${path}`, { headers });
const withSession = (path: string, token = newSessionToken().token) => req(path, { cookie: `ap_session=${token}` });
const passes = (res: Response) => res.status === 200 && !res.headers.get("location");
const redirectsTo = (res: Response) => (res.status === 307 ? new URL(res.headers.get("location")!) : null);

describe("with neither gate switched on", () => {
  it("lets everything through", () => {
    for (const p of ["/", "/signin", "/api/plans", "/api/admin/users", "/api/chat"]) expect(passes(proxy(req(p))), p).toBe(true);
  });
});

describe("REQUIRE_ACCOUNT", () => {
  const on = () => vi.stubEnv("REQUIRE_ACCOUNT", "true");

  it("sends a visitor with no session to /signin and remembers where they were going", () => {
    on();
    const to = redirectsTo(proxy(req("/?company=Acme")))!;
    expect(to.pathname).toBe("/signin");
    expect(to.searchParams.get("next")).toBe("/?company=Acme");
  });

  it("answers API calls without a session with 401 JSON instead of a redirect", async () => {
    on();
    for (const p of ["/api/plans", "/api/chat", "/api/export/abc", "/api/admin/users", "/api/auth/password", "/api/health"]) {
      const res = proxy(req(p));
      expect(res.status, p).toBe(401);
      expect(await res.json()).toMatchObject({ signIn: true, accountRequired: true });
      expect(res.headers.get("cache-control")).toBe("no-store");
    }
  });

  it("lets a request with a session-shaped cookie through (the route verifies it against the database)", () => {
    on();
    for (const p of ["/", "/api/plans", "/admin/users", "/account"]) expect(passes(proxy(withSession(p))), p).toBe(true);
  });

  it.each(["", "short", "x".repeat(42), "x".repeat(44), "has space in it xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx", "'; DROP TABLE sessions;--"])(
    "does not count a cookie that cannot be a session token (%j)",
    (junk) => {
      on();
      expect(proxy(req("/api/plans", { cookie: `ap_session=${junk}` })).status).toBe(401);
      expect(redirectsTo(proxy(req("/", { cookie: `ap_session=${junk}` })))?.pathname).toBe("/signin");
    },
  );

  it("leaves open exactly what is needed to sign in, and the probes", () => {
    on();
    for (const p of ["/signin", "/api/auth/login", "/api/auth/register", "/api/auth/me", "/api/auth/logout", "/api/healthz", "/api/cron/refresh", "/login", "/api/login", "/api/logout"]) {
      expect(passes(proxy(req(p))), p).toBe(true);
    }
  });

  it("does not leave open anything that merely starts the same way", () => {
    on();
    for (const p of ["/signin/extra", "/signinx", "/api/auth/password", "/api/auth/login/extra", "/api/auth", "/api/healthzz", "/api/cronjob", "/api/cron", "/api/admin/users"]) {
      expect(proxy(req(p)).status, p).not.toBe(200);
    }
  });

  it("builds the redirect from the host and protocol the visitor used, as seen through a reverse proxy", () => {
    on();
    const to = redirectsTo(proxy(req("/", { host: "internal:3000", "x-forwarded-host": "planner.example.com", "x-forwarded-proto": "https" })))!;
    expect(`${to.protocol}//${to.host}${to.pathname}`).toBe("https://planner.example.com/signin");
  });

  it("is off for any value that is not an explicit yes", () => {
    for (const v of ["", "false", "0", "no", "off", "maybe"]) {
      vi.stubEnv("REQUIRE_ACCOUNT", v);
      expect(passes(proxy(req("/api/plans"))), v).toBe(true);
    }
    for (const v of ["true", "TRUE", "1", "yes", "on"]) {
      vi.stubEnv("REQUIRE_ACCOUNT", v);
      expect(proxy(req("/api/plans")).status, v).toBe(401);
    }
  });
});

describe("administration pages and routes without REQUIRE_ACCOUNT", () => {
  it("are not blocked here: the route's own check answers 401 or 403, which is what the page needs to show the right message", () => {
    expect(passes(proxy(req("/api/admin/users")))).toBe(true);
    expect(passes(proxy(req("/admin/users")))).toBe(true);
  });
});

describe("both gates together", () => {
  const both = () => {
    vi.stubEnv("ACCESS_PASSWORD", "a-long-shared-password-123");
    vi.stubEnv("REQUIRE_ACCOUNT", "true");
  };

  it("asks for the shared password first", () => {
    both();
    expect(redirectsTo(proxy(req("/")))?.pathname).toBe("/login");
    expect(redirectsTo(proxy(withSession("/")))?.pathname).toBe("/login"); // an account session does not replace it
  });

  it("then asks for an account", () => {
    both();
    const cookie = `${issueAccessCookie(false).split(";")[0]}`;
    expect(redirectsTo(proxy(req("/", { cookie })))?.pathname).toBe("/signin");
    expect(passes(proxy(req("/", { cookie: `${cookie}; ap_session=${newSessionToken().token}` })))).toBe(true);
  });

  it("and the account sign-in page sits behind the shared password", () => {
    both();
    expect(redirectsTo(proxy(req("/signin")))?.pathname).toBe("/login");
    expect(proxy(req("/api/auth/login")).status).toBe(401);
  });

  it("while the scheduler and the liveness probe are reachable with neither", () => {
    both();
    expect(passes(proxy(req("/api/cron/refresh")))).toBe(true);
    expect(passes(proxy(req("/api/healthz")))).toBe(true);
  });
});

describe("share links", () => {
  const token = "A".repeat(43);

  it("open without the shared password or an account: the token is the credential", () => {
    vi.stubEnv("ACCESS_PASSWORD", "the-shared-password-1234");
    vi.stubEnv("REQUIRE_ACCOUNT", "true");
    for (const p of [`/s/${token}`, `/s/${token}/pdf`]) expect(passes(proxy(req(p))), p).toBe(true);
  });

  it.each(["/s/short", `/s/${token}x`, `/s/${token}/other`, `/s/${token}/../../api/plans`, "/s/", `/sx/${token}`])("keeps %s behind the gates", (p) => {
    vi.stubEnv("ACCESS_PASSWORD", "the-shared-password-1234");
    expect(passes(proxy(req(p))), p).toBe(false);
  });
});