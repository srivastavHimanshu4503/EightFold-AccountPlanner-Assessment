/** The "Email me" switch on a plan's schedule: who may turn it on, and what has to be in place first. */
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { GET, PUT } from "@/app/api/plans/[id]/watch/route";
import { POST as register } from "@/app/api/auth/register/route";
import { GET as listPlans } from "@/app/api/plans/route";
import { savePlan } from "@/lib/db";
import { EMPTY_CHARTS, makePlan } from "./fixtures";
import { STRONG, browser, freshEmail, type Browser } from "./browser";
import { startInbox, type Inbox } from "./smtp";

const SECRET = "cron-secret-0123456789abcdef";
let inbox: Inbox;
beforeAll(async () => {
  inbox = await startInbox();
});
afterAll(() => inbox.close());
beforeEach(() => {
  (globalThis as unknown as { __rate?: Map<string, number[]> }).__rate?.clear();
  vi.stubEnv("CRON_SECRET", SECRET);
  inbox.use();
});
afterEach(() => vi.unstubAllEnvs());

let n = 0;
const planId = () => `80000000-0000-4000-8000-${String(++n).padStart(12, "0")}`;

async function accountWithPlan(): Promise<{ b: Browser; id: string; email: string }> {
  const b = browser();
  const email = freshEmail("alerts");
  const r = await b.call(register, "/api/auth/register", { body: { email, password: STRONG } });
  const id = planId();
  await savePlan(makePlan({ id }), EMPTY_CHARTS, r.body!.user.id, "sess");
  return { b, id, email };
}
async function guestWithPlan(): Promise<{ b: Browser; id: string }> {
  const b = browser();
  await b.call(listPlans, "/api/plans");
  const id = planId();
  await savePlan(makePlan({ id }), EMPTY_CHARTS, (b.cookie("ap_uid") ?? "").split(".")[0], "sess");
  return { b, id };
}
const put = (b: Browser, id: string, body: unknown, origin?: string) => b.call(PUT, `/api/plans/${id}/watch`, { method: "PUT", id, body, ...(origin ? { origin } : {}) });
const get = (b: Browser, id: string) => b.call(GET, `/api/plans/${id}/watch`, { id });

describe("turning alerts on", () => {
  it("works for an account once the plan is on a schedule, and says where the email goes", async () => {
    const { b, id, email } = await accountWithPlan();
    expect((await get(b, id)).body!.alerts).toEqual({ available: true, signedIn: true, to: email });
    expect((await put(b, id, { notify: true })).status).toBe(409); // no schedule yet
    expect((await put(b, id, { everyHours: 24 })).body!.watch.notify).toBe(false); // off by default
    const on = await put(b, id, { notify: true });
    expect(on.status, JSON.stringify(on.body)).toBe(200);
    expect(on.body!.watch).toMatchObject({ everyHours: 24, notify: true });
    expect((await get(b, id)).body!.watch.notify).toBe(true);
    expect((await put(b, id, { notify: false })).body!.watch.notify).toBe(false);
  });

  it("can schedule and turn alerts on in one request", async () => {
    const { b, id } = await accountWithPlan();
    const r = await put(b, id, { everyHours: 168, notify: true });
    expect(r.body!.watch).toMatchObject({ everyHours: 168, notify: true });
  });

  it("refuses a guest, who has no email address", async () => {
    const { b, id } = await guestWithPlan();
    await put(b, id, { everyHours: 24 });
    expect((await get(b, id)).body!.alerts).toEqual({ available: true, signedIn: false });
    const r = await put(b, id, { notify: true });
    expect(r.status).toBe(403);
    expect(r.body!.error).toMatch(/Sign in/);
    expect((await get(b, id)).body!.watch.notify).toBe(false);
  });

  it("refuses when email is not set up on the server", async () => {
    const { b, id } = await accountWithPlan();
    await put(b, id, { everyHours: 24 });
    vi.stubEnv("SMTP_HOST", "");
    expect((await get(b, id)).body!.alerts.available).toBe(false);
    expect((await put(b, id, { notify: true })).status).toBe(409);
    // Turning alerts off is always allowed.
    expect((await put(b, id, { notify: false })).status).toBe(200);
  });

  it("answers 404 for someone else's plan and changes nothing", async () => {
    const alice = await accountWithPlan();
    await put(alice.b, alice.id, { everyHours: 24 });
    const mallory = await accountWithPlan();
    expect((await put(mallory.b, alice.id, { notify: true })).status).toBe(404);
    expect((await get(alice.b, alice.id)).body!.watch.notify).toBe(false);
  });

  it("rejects a body that changes nothing, a non-boolean, and a cross-site request", async () => {
    const { b, id } = await accountWithPlan();
    await put(b, id, { everyHours: 24 });
    expect((await put(b, id, {})).status).toBe(400);
    expect((await put(b, id, { notify: "yes" })).status).toBe(400);
    expect((await put(b, id, { notify: true }, "https://evil.example")).status).toBe(403);
    expect((await get(b, id)).body!.watch.notify).toBe(false);
  });
});
