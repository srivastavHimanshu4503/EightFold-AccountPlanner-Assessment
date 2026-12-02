/**
 * The authorization matrix: every API route, called as every kind of visitor.
 *
 * The expectations are written out by hand below, not computed from the policy module, so a mistake in the policy
 * cannot make the test agree with it. A route that exists but is not listed here fails the inventory test, which is
 * what stops a new endpoint shipping without an authorization decision.
 */
import fs from "node:fs";
import path from "node:path";
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { planStore, savePlan } from "@/lib/db";
import { EMPTY_CHARTS, makePlan } from "./fixtures";
import { STRONG, browser, freshEmail, type Browser, type CallOptions } from "./browser";

// ── The routes ──────────────────────────────────────────────────────────────

const PLAN = "40000000-0000-4000-8000-0000000000a1";

type Who = "guest" | "member" | "admin";
/** "pass": the guard let the request through (what happens next is the route's business). */
type Outcome = "pass" | 401 | 403;

interface Route {
  key: string;
  load: () => Promise<Record<string, unknown>>;
  method: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  path: string;
  id?: string;
  /** An invalid body, so a request that gets past the guard stops at validation instead of doing real work. */
  body?: unknown;
  mutating: boolean;
  /** The decision for each kind of caller while guest mode is on. */
  guestMode: Record<Who, Outcome>;
}

const ALL_PASS: Record<Who, Outcome> = { guest: "pass", member: "pass", admin: "pass" };
const USERS_ONLY: Record<Who, Outcome> = { guest: 401, member: "pass", admin: "pass" };
const ADMIN_ONLY: Record<Who, Outcome> = { guest: 401, member: 403, admin: "pass" };

const GUARDED: Route[] = [
  { key: "GET /api/health", load: () => import("@/app/api/health/route"), method: "GET", path: "/api/health", mutating: false, guestMode: ALL_PASS },
  { key: "POST /api/chat", load: () => import("@/app/api/chat/route"), method: "POST", path: "/api/chat", body: { nope: true }, mutating: true, guestMode: ALL_PASS },
  { key: "POST /api/transcribe", load: () => import("@/app/api/transcribe/route"), method: "POST", path: "/api/transcribe", mutating: true, guestMode: ALL_PASS },
  { key: "GET /api/plans", load: () => import("@/app/api/plans/route"), method: "GET", path: "/api/plans", mutating: false, guestMode: ALL_PASS },
  { key: "GET /api/plans/[id]", load: () => import("@/app/api/plans/[id]/route"), method: "GET", path: `/api/plans/${PLAN}`, id: PLAN, mutating: false, guestMode: ALL_PASS },
  { key: "DELETE /api/plans/[id]", load: () => import("@/app/api/plans/[id]/route"), method: "DELETE", path: `/api/plans/${PLAN}`, id: "not-a-uuid", mutating: true, guestMode: ALL_PASS },
  { key: "GET /api/plans/[id]/changes", load: () => import("@/app/api/plans/[id]/changes/route"), method: "GET", path: `/api/plans/${PLAN}/changes`, id: PLAN, mutating: false, guestMode: ALL_PASS },
  { key: "GET /api/plans/[id]/watch", load: () => import("@/app/api/plans/[id]/watch/route"), method: "GET", path: `/api/plans/${PLAN}/watch`, id: PLAN, mutating: false, guestMode: ALL_PASS },
  { key: "PUT /api/plans/[id]/watch", load: () => import("@/app/api/plans/[id]/watch/route"), method: "PUT", path: `/api/plans/${PLAN}/watch`, id: PLAN, body: { everyHours: 5 }, mutating: true, guestMode: ALL_PASS },
  { key: "GET /api/plans/[id]/share", load: () => import("@/app/api/plans/[id]/share/route"), method: "GET", path: `/api/plans/${PLAN}/share`, id: PLAN, mutating: false, guestMode: ALL_PASS },
  { key: "POST /api/plans/[id]/share", load: () => import("@/app/api/plans/[id]/share/route"), method: "POST", path: `/api/plans/${PLAN}/share`, id: "not-a-uuid", mutating: true, guestMode: ALL_PASS },
  { key: "DELETE /api/plans/[id]/share", load: () => import("@/app/api/plans/[id]/share/route"), method: "DELETE", path: `/api/plans/${PLAN}/share`, id: "not-a-uuid", mutating: true, guestMode: ALL_PASS },
  { key: "GET /api/export/[id]", load: () => import("@/app/api/export/[id]/route"), method: "GET", path: `/api/export/${PLAN}?format=nope`, id: PLAN, mutating: false, guestMode: ALL_PASS },
  { key: "GET /api/profile", load: () => import("@/app/api/profile/route"), method: "GET", path: "/api/profile", mutating: false, guestMode: ALL_PASS },
  { key: "PUT /api/profile", load: () => import("@/app/api/profile/route"), method: "PUT", path: "/api/profile", body: { nope: true }, mutating: true, guestMode: ALL_PASS },
  { key: "DELETE /api/profile", load: () => import("@/app/api/profile/route"), method: "DELETE", path: "/api/profile", mutating: true, guestMode: ALL_PASS },
  { key: "GET /api/account/email", load: () => import("@/app/api/account/email/route"), method: "GET", path: "/api/account/email", mutating: false, guestMode: USERS_ONLY },
  { key: "POST /api/account/email", load: () => import("@/app/api/account/email/route"), method: "POST", path: "/api/account/email", mutating: true, guestMode: USERS_ONLY },
  { key: "POST /api/auth/password", load: () => import("@/app/api/auth/password/route"), method: "POST", path: "/api/auth/password", body: { nope: 1 }, mutating: true, guestMode: USERS_ONLY },
  { key: "GET /api/admin/users", load: () => import("@/app/api/admin/users/route"), method: "GET", path: "/api/admin/users", mutating: false, guestMode: ADMIN_ONLY },
  { key: "POST /api/admin/users", load: () => import("@/app/api/admin/users/route"), method: "POST", path: "/api/admin/users", body: { nope: 1 }, mutating: true, guestMode: ADMIN_ONLY },
  { key: "PATCH /api/admin/users/[id]", load: () => import("@/app/api/admin/users/[id]/route"), method: "PATCH", path: "/api/admin/users/x", id: "not-a-uuid", body: { nope: 1 }, mutating: true, guestMode: ADMIN_ONLY },
];

/** Routes that do not use the guard on purpose, and why. */
const UNGUARDED: Record<string, string> = {
  "GET /api/healthz": "liveness probe for the load balancer; returns {ok:true} only",
  "GET /api/login": "tells the shared-password page whether the password is needed",
  "POST /api/login": "shared password sign-in",
  "POST /api/logout": "shared password sign-out",
  "GET /api/auth/me": "how the sign-in page learns the server's settings; behind the shared password if one is set",
  "POST /api/auth/login": "account sign-in",
  "POST /api/auth/register": "account sign-up (closed by ALLOW_REGISTRATION)",
  "POST /api/auth/logout": "account sign-out",
  "POST /api/cron/refresh": "authenticated by CRON_SECRET, not by a user",
};

// ── Setup: one plan owned by a member, and one browser of each kind ─────────

interface People {
  guest: Browser;
  member: Browser; // owns the plan
  otherMember: Browser;
  admin: Browser;
  memberId: string;
}
let people: People;
const BOSS = freshEmail("boss");

async function signUp(email: string): Promise<{ b: Browser; id: string }> {
  const b = browser();
  const { POST } = await import("@/app/api/auth/register/route");
  const r = await b.call(POST, "/api/auth/register", { body: { email, password: STRONG } });
  expect(r.status, JSON.stringify(r.body)).toBe(201);
  return { b, id: r.body!.user.id };
}

beforeAll(async () => {
  vi.stubEnv("ADMIN_EMAILS", BOSS);
  const [member, other, admin] = [await signUp(freshEmail("owner")), await signUp(freshEmail("other")), await signUp(BOSS)];
  people = { guest: browser(), member: member.b, otherMember: other.b, admin: admin.b, memberId: member.id };
  expect(admin.b).toBeDefined();
  await savePlan(makePlan({ id: PLAN, company: "OwnersSecretCo" }), EMPTY_CHARTS, member.id, "s");
  vi.unstubAllEnvs();
});
afterAll(async () => {
  await (await planStore()).deletePlan(PLAN, people.memberId);
});
beforeEach(() => {
  (globalThis as unknown as { __rate?: Map<string, number[]> }).__rate?.clear();
});
afterEach(() => vi.unstubAllEnvs());

async function callAs(who: Who | "otherMember", r: Route, extra: Partial<CallOptions> = {}) {
  const mod = await r.load();
  const handler = mod[r.method] as (req: Request, ctx?: unknown) => Promise<Response>;
  const b = people[who];
  return b.call(handler, r.path, { method: r.method, body: r.body, id: r.id, ...extra });
}

const outcome = (status: number): Outcome => (status === 401 ? 401 : status === 403 ? 403 : "pass");

// ── Tests ───────────────────────────────────────────────────────────────────

describe("every route is accounted for", () => {
  /** Finds every route.ts under app/api and lists the HTTP methods it exports. */
  function discover(): string[] {
    const root = path.join(process.cwd(), "app", "api");
    const found: string[] = [];
    const walk = (dir: string) => {
      for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
        const full = path.join(dir, e.name);
        if (e.isDirectory()) walk(full);
        else if (e.name === "route.ts") {
          const url = "/api/" + path.relative(root, dir).split(path.sep).filter(Boolean).join("/");
          const src = fs.readFileSync(full, "utf8");
          for (const m of src.matchAll(/export\s+(?:async\s+)?function\s+(GET|POST|PUT|PATCH|DELETE)\b/g)) found.push(`${m[1]} ${url.replace(/\/$/, "")}`);
        }
      }
    };
    walk(root);
    return found.sort();
  }

  it("has a decision for every endpoint: guarded and tested here, or unguarded with a stated reason", () => {
    const known = new Set([...GUARDED.map((r) => r.key), ...Object.keys(UNGUARDED)]);
    const missing = discover().filter((k) => !known.has(k));
    expect(missing, `New endpoint(s) with no authorization decision. Add each to GUARDED (and use lib/auth/guard) or to UNGUARDED with a reason: ${missing.join(", ")}`).toEqual([]);
  });

  it("does not list a route that no longer exists", () => {
    const real = new Set(discover());
    const stale = [...GUARDED.map((r) => r.key), ...Object.keys(UNGUARDED)].filter((k) => !real.has(k));
    expect(stale).toEqual([]);
  });

  it("really does call the guard from every route listed as guarded", () => {
    for (const r of GUARDED) {
      const rel = r.key.split(" ")[1].replace("/api/", "");
      const file = path.join(process.cwd(), "app", "api", rel.replace(/\?.*/, ""), "route.ts");
      const src = fs.readFileSync(file, "utf8");
      expect(src, `${r.key} must call guard()`).toMatch(/\bguard\(/);
    }
  });
});

describe("what each kind of visitor may do (guest mode on)", () => {
  for (const r of GUARDED) {
    for (const who of ["guest", "member", "admin"] as const) {
      it(`${r.key} as ${who}: ${r.guestMode[who] === "pass" ? "allowed" : r.guestMode[who]}`, async () => {
        const res = await callAs(who, r);
        expect(outcome(res.status), `got ${res.status} ${JSON.stringify(res.body)?.slice(0, 120)}`).toBe(r.guestMode[who]);
      });
    }
  }
});

describe("with REQUIRE_ACCOUNT on, a guest can do nothing; accounts keep the same powers", () => {
  beforeEach(() => vi.stubEnv("REQUIRE_ACCOUNT", "true"));

  for (const r of GUARDED) {
    it(`${r.key}: guest is refused with 401 and told to sign in`, async () => {
      const res = await callAs("guest", r);
      expect(res.status).toBe(401);
      expect(res.body).toMatchObject({ signIn: true });
    });
    it(`${r.key}: member and admin are unaffected`, async () => {
      expect(outcome((await callAs("member", r)).status)).toBe(r.guestMode.member);
      expect(outcome((await callAs("admin", r)).status)).toBe(r.guestMode.admin);
    });
  }

  it("the sign-in endpoints stay reachable, or nobody could ever sign in", async () => {
    const me = await import("@/app/api/auth/me/route");
    const reply = await people.guest.call(me.GET, "/api/auth/me");
    expect(reply.status).toBe(200);
    expect(reply.body).toMatchObject({ user: null, requireAccount: true });
    const login = await import("@/app/api/auth/login/route");
    expect((await browser().call(login.POST, "/api/auth/login", { body: { email: "x@example.com", password: "wrong wrong wrong" } })).status).toBe(401);
  });
});

describe("cross-site requests are refused by every route that changes something", () => {
  for (const r of GUARDED.filter((x) => x.mutating)) {
    for (const who of ["guest", "member", "admin"] as const) {
      it(`${r.key} as ${who}`, async () => {
        const res = await callAs(who, r, { origin: "https://evil.example" });
        expect(res.status).toBe(403);
        expect(res.body).toMatchObject({ error: expect.stringMatching(/cross-site/i) });
      });
    }
  }

  it("reading is not blocked by the check (it protects changes only)", async () => {
    const r = GUARDED.find((x) => x.key === "GET /api/plans")!;
    expect((await callAs("member", r, { origin: "https://evil.example" })).status).toBe(200);
  });
});

describe("a plan belongs to its owner and to nobody else, whatever their role", () => {
  const mine = (path: string) => path.replace("{id}", PLAN);
  const readers: (Who | "otherMember")[] = ["guest", "otherMember", "admin"];

  async function asOwner(routeKey: string, extra: Partial<CallOptions> = {}) {
    const r = GUARDED.find((x) => x.key === routeKey)!;
    return callAs("member", { ...r, id: PLAN, path: mine(r.path) }, { body: r.method === "PUT" ? { everyHours: 24 } : undefined, ...extra });
  }
  async function asOther(who: Who | "otherMember", routeKey: string, extra: Partial<CallOptions> = {}) {
    const r = GUARDED.find((x) => x.key === routeKey)!;
    return callAs(who, { ...r, id: PLAN, path: mine(r.path) }, { body: r.method === "PUT" ? { everyHours: 24 } : undefined, ...extra });
  }

  it("the owner can open, export and see the changes of their plan", async () => {
    expect((await asOwner("GET /api/plans/[id]")).status).toBe(200);
    expect((await asOwner("GET /api/plans/[id]/changes")).status).toBe(200);
    expect((await asOwner("GET /api/export/[id]", { headers: {} })).status).toBe(400); // format=nope: valid id, rejected format
  });

  for (const who of readers) {
    it(`${who} cannot open it, and is told only that it does not exist`, async () => {
      const res = await asOther(who, "GET /api/plans/[id]");
      expect(res.status).toBe(404);
      expect(JSON.stringify(res.body)).not.toContain("OwnersSecretCo");
    });

    it(`${who} cannot see its history or export it`, async () => {
      expect((await asOther(who, "GET /api/plans/[id]/changes")).status).toBe(404);
      const route = GUARDED.find((x) => x.key === "GET /api/export/[id]")!;
      for (const format of ["json", "csv", "md", "pdf", "pptx"]) {
        const res = await callAs(who, { ...route, id: PLAN, path: `/api/export/${PLAN}?format=${format}` });
        expect(res.status, format).toBe(404);
      }
    });

    it(`${who} cannot schedule it or delete it, and the plan survives the attempt`, async () => {
      vi.stubEnv("CRON_SECRET", "cron-secret-0123456789abcdef"); // so the request reaches the ownership check
      expect((await asOther(who, "PUT /api/plans/[id]/watch")).status).toBe(404);
      expect((await asOther(who, "DELETE /api/plans/[id]")).status).toBe(404);
      expect(await (await planStore()).getPlan(PLAN, people.memberId)).not.toBeNull();
      expect(await (await planStore()).getWatch(PLAN, people.memberId)).toBeNull();
    });

    it(`${who} does not see it in their own list`, async () => {
      const r = GUARDED.find((x) => x.key === "GET /api/plans")!;
      const res = await callAs(who, r);
      expect(JSON.stringify(res.body)).not.toContain("OwnersSecretCo");
    });
  }

  it("the owner's list has it, and deleting is the owner's alone", async () => {
    const listRoute = GUARDED.find((x) => x.key === "GET /api/plans")!;
    expect(JSON.stringify((await callAs("member", listRoute)).body)).toContain("OwnersSecretCo");
    await savePlan(makePlan({ id: "40000000-0000-4000-8000-0000000000b2", company: "Disposable" }), EMPTY_CHARTS, people.memberId, "s");
    const del = GUARDED.find((x) => x.key === "DELETE /api/plans/[id]")!;
    const gone = "40000000-0000-4000-8000-0000000000b2";
    expect((await callAs("otherMember", { ...del, id: gone, path: `/api/plans/${gone}` })).status).toBe(404);
    expect((await callAs("member", { ...del, id: gone, path: `/api/plans/${gone}` })).status).toBe(200);
  });
});

describe("the shared password and the account system stack, in that order", () => {
  it("with ACCESS_PASSWORD set, a request without the shared-password cookie is refused 401 before anything else, for everyone", async () => {
    vi.stubEnv("ACCESS_PASSWORD", "a-long-shared-password-123");
    for (const r of GUARDED) for (const who of ["guest", "member", "admin"] as const) expect((await callAs(who, r)).status, `${r.key} as ${who}`).toBe(401);
    // and an account session alone does not get past it
    const res = await callAs("admin", GUARDED.find((x) => x.key === "GET /api/admin/users")!);
    expect(res.body).toMatchObject({ signIn: true });
  });
});

describe("the scheduler endpoint is not reachable as a user", () => {
  it("a signed-in administrator is no substitute for the scheduler's secret", async () => {
    vi.stubEnv("CRON_SECRET", "cron-secret-0123456789abcdef");
    const { POST } = await import("@/app/api/cron/refresh/route");
    const r = await people.admin.call(POST, "/api/cron/refresh", { method: "POST" });
    expect(r.status).toBe(401);
  });
});
