import { afterEach, describe, expect, it } from "vitest";
import { GET } from "@/app/api/plans/[id]/changes/route";
import { db, deletePlan, getPreviousPlan, savePlan } from "@/lib/db";
import { COOKIE, hmac } from "@/lib/identity";
import { EMPTY_CHARTS, UUID_A, UUID_B, makePlan } from "./fixtures";

const versions = () => (db().prepare("SELECT COUNT(*) c FROM plan_versions").get() as { c: number }).c;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

afterEach(() => {
  db().prepare("DELETE FROM plans").run(); // plan_versions goes with it (ON DELETE CASCADE)
});

describe("plan version history", () => {
  it("keeps the version that a newer save replaces, and compares against the latest one", () => {
    savePlan(makePlan({ id: UUID_A, version: 1, company_overview: "First text." }), EMPTY_CHARTS, "alice", "s");
    expect(getPreviousPlan(UUID_A, "alice")).toBeNull();

    savePlan(makePlan({ id: UUID_A, version: 2, company_overview: "Second text." }), EMPTY_CHARTS, "alice", "s");
    savePlan(makePlan({ id: UUID_A, version: 3, company_overview: "Third text." }), EMPTY_CHARTS, "alice", "s");

    const prev = getPreviousPlan(UUID_A, "alice")!;
    expect(prev.kind).toBe("version");
    expect(prev.plan.version).toBe(2);
    expect(prev.plan.company_overview).toBe("Second text.");
    expect(versions()).toBe(2);
  });

  it("does not add history when the same version is saved again", () => {
    savePlan(makePlan({ id: UUID_A, version: 1 }), EMPTY_CHARTS, "alice", "s");
    savePlan(makePlan({ id: UUID_A, version: 1, company_overview: "Refined." }), EMPTY_CHARTS, "alice", "s");
    expect(versions()).toBe(0);
    expect(getPreviousPlan(UUID_A, "alice")).toBeNull();
  });

  it("removes the history when the plan is deleted", () => {
    savePlan(makePlan({ id: UUID_A, version: 1 }), EMPTY_CHARTS, "alice", "s");
    savePlan(makePlan({ id: UUID_A, version: 2 }), EMPTY_CHARTS, "alice", "s");
    expect(versions()).toBe(1);
    deletePlan(UUID_A, "alice");
    expect(versions()).toBe(0);
  });

  it("never records history for, or reveals it to, someone who does not own the plan", () => {
    savePlan(makePlan({ id: UUID_A, version: 1 }), EMPTY_CHARTS, "alice", "s");
    savePlan(makePlan({ id: UUID_A, version: 2 }), EMPTY_CHARTS, "bob", "s"); // refused: not bob's plan
    expect(versions()).toBe(0);

    savePlan(makePlan({ id: UUID_A, version: 2 }), EMPTY_CHARTS, "alice", "s");
    expect(getPreviousPlan(UUID_A, "alice")).not.toBeNull();
    expect(getPreviousPlan(UUID_A, "bob")).toBeNull();
    expect(getPreviousPlan(UUID_A, "")).toBeNull();
  });
});

describe("falling back to the earlier plan for the same company", () => {
  it("compares a re-researched company with the owner's earlier plan, not the other way round", async () => {
    savePlan(makePlan({ id: UUID_A, company: "Acme", company_overview: "Old view." }), EMPTY_CHARTS, "alice", "s1");
    await sleep(15);
    savePlan(makePlan({ id: UUID_B, company: "  acme ", company_overview: "New view." }), EMPTY_CHARTS, "alice", "s2");

    const prev = getPreviousPlan(UUID_B, "alice")!;
    expect(prev.kind).toBe("company");
    expect(prev.plan.company_overview).toBe("Old view.");
    expect(getPreviousPlan(UUID_A, "alice")).toBeNull();
  });

  it("does not compare with another company or another owner's plan", async () => {
    savePlan(makePlan({ id: UUID_A, company: "Globex" }), EMPTY_CHARTS, "alice", "s1");
    savePlan(makePlan({ id: UUID_B, company: "Acme" }), EMPTY_CHARTS, "bob", "s2");
    await sleep(15);
    const other = "33333333-3333-4333-8333-333333333333";
    savePlan(makePlan({ id: other, company: "Acme" }), EMPTY_CHARTS, "alice", "s3");
    expect(getPreviousPlan(other, "alice")).toBeNull();
  });

  it("prefers the plan's own earlier version over another plan for the same company", async () => {
    savePlan(makePlan({ id: UUID_A, company: "Acme", version: 1, company_overview: "Other plan." }), EMPTY_CHARTS, "alice", "s1");
    await sleep(15);
    savePlan(makePlan({ id: UUID_B, company: "Acme", version: 1, company_overview: "Own v1." }), EMPTY_CHARTS, "alice", "s2");
    savePlan(makePlan({ id: UUID_B, company: "Acme", version: 2, company_overview: "Own v2." }), EMPTY_CHARTS, "alice", "s2");
    const prev = getPreviousPlan(UUID_B, "alice")!;
    expect(prev.kind).toBe("version");
    expect(prev.plan.company_overview).toBe("Own v1.");
  });
});

describe("GET /api/plans/:id/changes", () => {
  const ownerCookie = (uid: string) => `${COOKIE}=${uid}.${hmac(uid)}`;
  const ALICE = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
  const BOB = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb";
  const call = (id: string, uid?: string) =>
    GET(new Request(`http://localhost/api/plans/${id}/changes`, { headers: uid ? { cookie: ownerCookie(uid) } : {} }), {
      params: Promise.resolve({ id }),
    } as never);

  it("returns the changes between two versions", async () => {
    savePlan(makePlan({ id: UUID_A, version: 1, pain_points: ["Manual reviews"] }), EMPTY_CHARTS, ALICE, "s");
    savePlan(makePlan({ id: UUID_A, version: 2, pain_points: ["Legacy core banking integration"] }), EMPTY_CHARTS, ALICE, "s");

    const res = await call(UUID_A, ALICE);
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.previous).toMatchObject({ kind: "version", version: 1, company: "Acme" });
    expect(body.diff.total).toBe(2);
    expect(body.diff.sections[0]).toMatchObject({ key: "pain_points", added: ["Legacy core banking integration"], removed: ["Manual reviews"] });
  });

  it("says there is nothing to compare for a first plan", async () => {
    savePlan(makePlan({ id: UUID_A }), EMPTY_CHARTS, ALICE, "s");
    const res = await call(UUID_A, ALICE);
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ previous: null });
  });

  it("answers 404 for a plan that belongs to someone else, or does not exist, and 400 for a bad id", async () => {
    savePlan(makePlan({ id: UUID_A, version: 1 }), EMPTY_CHARTS, ALICE, "s");
    savePlan(makePlan({ id: UUID_A, version: 2 }), EMPTY_CHARTS, ALICE, "s");
    expect((await call(UUID_A, BOB)).status).toBe(404);
    expect((await call(UUID_A)).status).toBe(404); // no cookie: a fresh identity owns nothing
    expect((await call(UUID_B, ALICE)).status).toBe(404);
    expect((await call("not-a-uuid", ALICE)).status).toBe(400);
    const leaked = JSON.stringify(await (await call(UUID_A, BOB)).json());
    expect(leaked).not.toContain("Acme");
  });
});
