/** The scheduler's HTTP surface: the cron endpoint, its exemption from the password gate, and the per-plan watch route. */
import { NextRequest } from "next/server";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { POST as cron } from "@/app/api/cron/refresh/route";
import { GET as getWatchRoute, PUT as putWatchRoute } from "@/app/api/plans/[id]/watch/route";
import { deletePlan, getWatch, savePlan } from "@/lib/db";
import { env } from "@/lib/env";
import { COOKIE, hmac } from "@/lib/identity";
import { proxy } from "@/proxy";
import { EMPTY_CHARTS, UUID_A, UUID_B, makePlan } from "./fixtures";

const SECRET = "cron-secret-0123456789abcdef";
const ALICE = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
const BOB = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb";

const post = (headers: Record<string, string> = {}, ip = "10.0.0.1") =>
  cron(new Request("http://localhost/api/cron/refresh", { method: "POST", headers: { "x-forwarded-for": ip, ...headers } }));

beforeEach(() => {
  delete process.env.CRON_SECRET;
  delete process.env.CRON_BATCH;
  delete process.env.ACCESS_PASSWORD;
  (globalThis as { __refreshRunning?: boolean }).__refreshRunning = false;
});

afterEach(async () => {
  delete process.env.CRON_SECRET;
  delete process.env.CRON_BATCH;
  delete process.env.ACCESS_PASSWORD;
  for (const id of [UUID_A, UUID_B]) for (const owner of [ALICE, BOB]) await deletePlan(id, owner);
});

describe("POST /api/cron/refresh", () => {
  it("is switched off until CRON_SECRET is set (and a short secret does not count)", async () => {
    expect((await post({ authorization: `Bearer ${SECRET}` })).status).toBe(503);
    process.env.CRON_SECRET = "too-short";
    expect(env.cronSecret).toBe("");
    expect((await post({ authorization: "Bearer too-short" })).status).toBe(503);
  });

  it("rejects a missing, wrong or malformed credential", async () => {
    process.env.CRON_SECRET = SECRET;
    const bad: Record<string, string>[] = [
      {},
      { authorization: "" },
      { authorization: "Bearer " },
      { authorization: "Bearer wrong-secret-0123456789" },
      { authorization: SECRET }, // no scheme
      { authorization: `Basic ${SECRET}` },
      { authorization: `Bearer ${SECRET}x` },
      { authorization: `Bearer ${SECRET.slice(0, -1)}` },
    ];
    for (const [i, headers] of bad.entries()) {
      const res = await post(headers, `10.1.0.${i}`);
      expect(res.status, JSON.stringify(headers)).toBe(401);
      expect(res.headers.get("www-authenticate")).toBe("Bearer");
    }
  });

  it("accepts the right secret and reports what it did", async () => {
    process.env.CRON_SECRET = SECRET;
    const res = await post({ authorization: `Bearer ${SECRET}` }, "10.2.0.1");
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ claimed: 0, refreshed: 0, failed: 0, results: [] }); // nothing is due
  });

  it("slows down someone guessing secrets, without ever throttling the real scheduler", async () => {
    process.env.CRON_SECRET = SECRET;
    const statuses: number[] = [];
    for (let i = 0; i < 12; i++) statuses.push((await post({ authorization: "Bearer guess" }, "10.3.0.1")).status);
    expect(statuses.slice(0, 10).every((s) => s === 401)).toBe(true);
    expect(statuses.slice(10)).toEqual([429, 429]);
    // Valid calls do not use up the allowance, however often the scheduler calls.
    for (let i = 0; i < 15; i++) expect((await post({ authorization: `Bearer ${SECRET}` }, "10.4.0.1")).status).toBe(200);
  });

  it("will not start a second batch while one is running on this instance", async () => {
    process.env.CRON_SECRET = SECRET;
    (globalThis as { __refreshRunning?: boolean }).__refreshRunning = true;
    const res = await post({ authorization: `Bearer ${SECRET}` }, "10.5.0.1");
    expect(res.status).toBe(409);
    expect(await res.json()).toMatchObject({ running: true });
  });

  it("never reveals the secret, and answers every refusal as JSON", async () => {
    process.env.CRON_SECRET = SECRET;
    const res = await post({ authorization: "Bearer nope" }, "10.6.0.1");
    expect(res.headers.get("content-type")).toContain("application/json");
    expect(await res.text()).not.toContain(SECRET);
  });

  it("limits how many plans one call may refresh to 1 by default and 5 at most", () => {
    expect(env.cronBatch).toBe(1);
    for (const [v, want] of [["3", 3], ["9", 5], ["0", 1], ["-2", 1], ["abc", 1], ["2.7", 2]] as const) {
      process.env.CRON_BATCH = v;
      expect(env.cronBatch, v).toBe(want);
    }
  });
});

describe("the password gate and the scheduler", () => {
  const req = (path: string, method = "GET") => new NextRequest(`http://localhost${path}`, { method });

  it("lets the cron endpoint through (it checks its own secret) but still blocks every other API route", () => {
    process.env.ACCESS_PASSWORD = "a-long-shared-password-123";
    expect(proxy(req("/api/cron/refresh", "POST")).status).toBe(200);
    expect(proxy(req("/api/plans")).status).toBe(401);
    expect(proxy(req(`/api/plans/${UUID_A}/watch`)).status).toBe(401);
    expect(proxy(req("/api/cronjob")).status).toBe(401); // only the /api/cron/ prefix is exempt
    expect(proxy(req("/")).status).toBe(307);
  });

  it("does not let the exemption widen: the cron route still refuses without the secret while the gate is on", async () => {
    process.env.ACCESS_PASSWORD = "a-long-shared-password-123";
    process.env.CRON_SECRET = SECRET;
    expect((await post({}, "10.7.0.1")).status).toBe(401);
    expect((await post({ authorization: `Bearer ${SECRET}` }, "10.7.0.2")).status).toBe(200);
  });
});

describe("/api/plans/:id/watch", () => {
  const cookie = (uid: string) => `${COOKIE}=${uid}.${hmac(uid)}`;
  const ctx = (id: string) => ({ params: Promise.resolve({ id }) }) as never;
  const get = (id: string, uid?: string) =>
    getWatchRoute(new Request(`http://localhost/api/plans/${id}/watch`, { headers: uid ? { cookie: cookie(uid) } : {} }), ctx(id));
  const put = (id: string, body: unknown, uid?: string, extra: Record<string, string> = {}) =>
    putWatchRoute(
      new Request(`http://localhost/api/plans/${id}/watch`, {
        method: "PUT",
        headers: { "content-type": "application/json", ...(uid ? { cookie: cookie(uid) } : {}), ...extra },
        body: typeof body === "string" ? body : JSON.stringify(body),
      }),
      ctx(id),
    );

  beforeEach(async () => {
    await savePlan(makePlan({ id: UUID_A }), EMPTY_CHARTS, ALICE, "s");
  });

  it("reports whether scheduling is available, without needing a plan to be scheduled", async () => {
    let body = await (await get(UUID_A, ALICE)).json();
    expect(body).toMatchObject({ watch: null, available: false, intervals: [24, 168, 720], max: 5 });
    process.env.CRON_SECRET = SECRET;
    body = await (await get(UUID_A, ALICE)).json();
    expect(body.available).toBe(true);
    expect(JSON.stringify(body)).not.toContain(SECRET);
  });

  it("schedules, changes and cancels a plan", async () => {
    process.env.CRON_SECRET = SECRET;
    let res = await put(UUID_A, { everyHours: 168 }, ALICE);
    expect(res.status).toBe(200);
    expect((await res.json()).watch).toMatchObject({ planId: UUID_A, everyHours: 168 });
    expect(await getWatch(UUID_A, ALICE)).toMatchObject({ everyHours: 168 });

    res = await put(UUID_A, { everyHours: 24 }, ALICE);
    expect((await res.json()).watch.everyHours).toBe(24);

    res = await put(UUID_A, { everyHours: null }, ALICE);
    expect(res.status).toBe(200);
    expect((await res.json()).watch).toBeNull();
    expect(await getWatch(UUID_A, ALICE)).toBeNull();
  });

  it("only accepts the offered intervals", async () => {
    process.env.CRON_SECRET = SECRET;
    for (const bad of [{ everyHours: 1 }, { everyHours: 0 }, { everyHours: -24 }, { everyHours: "24" }, { everyHours: 100000 }, {}, { every: 24 }, [], "nope"]) {
      expect((await put(UUID_A, bad, ALICE)).status, JSON.stringify(bad)).toBe(400);
    }
    expect((await put(UUID_A, "{not json", ALICE)).status).toBe(400);
    expect(await getWatch(UUID_A, ALICE)).toBeNull();
  });

  it("refuses to schedule when no scheduler is configured, but still lets a plan be taken off", async () => {
    const res = await put(UUID_A, { everyHours: 24 }, ALICE);
    expect(res.status).toBe(409);
    expect((await res.json()).error).toMatch(/CRON_SECRET/);
    expect(await getWatch(UUID_A, ALICE)).toBeNull();

    process.env.CRON_SECRET = SECRET;
    await put(UUID_A, { everyHours: 24 }, ALICE);
    delete process.env.CRON_SECRET;
    expect((await put(UUID_A, { everyHours: null }, ALICE)).status).toBe(200);
    expect(await getWatch(UUID_A, ALICE)).toBeNull();
  });

  it("answers 404 for someone else's plan, an unknown plan, and 400 for a bad id, revealing nothing", async () => {
    process.env.CRON_SECRET = SECRET;
    await put(UUID_A, { everyHours: 24 }, ALICE);

    expect((await put(UUID_A, { everyHours: 24 }, BOB)).status).toBe(404);
    expect((await put(UUID_A, { everyHours: null }, BOB)).status).toBe(404);
    expect((await put(UUID_B, { everyHours: 24 }, ALICE)).status).toBe(404);
    expect((await put(UUID_A, { everyHours: 24 })).status).toBe(404); // no cookie: a fresh identity owns nothing
    expect((await put("not-a-uuid", { everyHours: 24 }, ALICE)).status).toBe(400);
    expect(await getWatch(UUID_A, ALICE)).not.toBeNull(); // Bob could not cancel it

    const seen = await (await get(UUID_A, BOB)).json();
    expect(seen.watch).toBeNull();
    expect((await get("not-a-uuid", ALICE)).status).toBe(400);
  });

  it("blocks a cross-site request", async () => {
    process.env.CRON_SECRET = SECRET;
    const res = await put(UUID_A, { everyHours: 24 }, ALICE, { origin: "https://evil.example", host: "localhost" });
    expect(res.status).toBe(403);
    expect(await getWatch(UUID_A, ALICE)).toBeNull();
  });

  it("stops at five scheduled plans per browser", async () => {
    process.env.CRON_SECRET = SECRET;
    const ids = Array.from({ length: 6 }, (_, i) => `6000000${i}-0000-4000-8000-000000000000`);
    for (const id of ids) await savePlan(makePlan({ id }), EMPTY_CHARTS, ALICE, "s");
    for (const id of ids.slice(0, 5)) expect((await put(id, { everyHours: 24 }, ALICE)).status).toBe(200);
    const res = await put(ids[5], { everyHours: 24 }, ALICE);
    expect(res.status).toBe(409);
    expect((await res.json()).error).toMatch(/up to 5/);
    for (const id of ids) await deletePlan(id, ALICE);
  });

  it("is subject to the password gate", async () => {
    process.env.CRON_SECRET = SECRET;
    process.env.ACCESS_PASSWORD = "a-long-shared-password-123";
    expect((await get(UUID_A, ALICE)).status).toBe(401);
    expect((await put(UUID_A, { everyHours: 24 }, ALICE)).status).toBe(401);
  });
});
