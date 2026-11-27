/** The /changes route, end to end through the real storage backend (SQLite by default, Postgres with TEST_BACKEND=postgres). */
import { afterEach, describe, expect, it } from "vitest";
import { GET } from "@/app/api/plans/[id]/changes/route";
import { deletePlan, savePlan } from "@/lib/db";
import { COOKIE, hmac } from "@/lib/identity";
import { EMPTY_CHARTS, UUID_A, UUID_B, makePlan } from "./fixtures";

const ALICE = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa";
const BOB = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb";

afterEach(async () => {
  // Plan ids are global keys, so each test leaves the table as it found it.
  for (const id of [UUID_A, UUID_B]) for (const owner of [ALICE, BOB]) await deletePlan(id, owner);
});

describe("GET /api/plans/:id/changes", () => {
  const ownerCookie = (uid: string) => `${COOKIE}=${uid}.${hmac(uid)}`;
  const call = (id: string, uid?: string) =>
    GET(new Request(`http://localhost/api/plans/${id}/changes`, { headers: uid ? { cookie: ownerCookie(uid) } : {} }), {
      params: Promise.resolve({ id }),
    } as never);

  it("returns the changes between two versions", async () => {
    await savePlan(makePlan({ id: UUID_A, version: 1, pain_points: ["Manual reviews"] }), EMPTY_CHARTS, ALICE, "s");
    await savePlan(makePlan({ id: UUID_A, version: 2, pain_points: ["Legacy core banking integration"] }), EMPTY_CHARTS, ALICE, "s");

    const res = await call(UUID_A, ALICE);
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.previous).toMatchObject({ kind: "version", version: 1, company: "Acme" });
    expect(body.diff.total).toBe(2);
    expect(body.diff.sections[0]).toMatchObject({ key: "pain_points", added: ["Legacy core banking integration"], removed: ["Manual reviews"] });
  });

  it("says there is nothing to compare for a first plan", async () => {
    await savePlan(makePlan({ id: UUID_A }), EMPTY_CHARTS, ALICE, "s");
    const res = await call(UUID_A, ALICE);
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ previous: null });
  });

  it("answers 404 for a plan that belongs to someone else, or does not exist, and 400 for a bad id", async () => {
    await savePlan(makePlan({ id: UUID_A, version: 1 }), EMPTY_CHARTS, ALICE, "s");
    await savePlan(makePlan({ id: UUID_A, version: 2 }), EMPTY_CHARTS, ALICE, "s");
    expect((await call(UUID_A, BOB)).status).toBe(404);
    expect((await call(UUID_A)).status).toBe(404); // no cookie: a fresh identity owns nothing
    expect((await call(UUID_B, ALICE)).status).toBe(404);
    expect((await call("not-a-uuid", ALICE)).status).toBe(400);
    const leaked = JSON.stringify(await (await call(UUID_A, BOB)).json());
    expect(leaked).not.toContain("Acme");
  });
});
