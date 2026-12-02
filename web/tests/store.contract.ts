/**
 * The behaviour every plan store must have, whichever database is behind it. The SQLite and Postgres test files
 * both call this, so the two backends cannot drift apart unnoticed.
 */
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { PlanStore } from "@/lib/store/types";
import { EMPTY_CHARTS, UUID_A, UUID_B, makePlan } from "./fixtures";

export interface StoreHandle {
  store: PlanStore;
  /** Drops everything the test created. */
  cleanup(): Promise<void>;
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const UUID_C = "33333333-3333-4333-8333-333333333333";

export function defineStoreContract(label: string, make: () => Promise<StoreHandle>) {
  describe(`${label}: plan storage is scoped to its owner`, () => {
    let h: StoreHandle;
    let s: PlanStore;
    beforeEach(async () => {
      h = await make();
      s = h.store;
    });
    afterEach(() => h.cleanup());

    it("lists, opens and deletes only the caller's own plans", async () => {
      await s.savePlan(makePlan({ id: UUID_A, company: "OwnedByAlice" }), EMPTY_CHARTS, "alice", "sess-a");
      await s.savePlan(makePlan({ id: UUID_B, company: "OwnedByBob" }), EMPTY_CHARTS, "bob", "sess-b");

      expect((await s.listPlans("alice")).map((p) => p.company)).toEqual(["OwnedByAlice"]);
      expect((await s.listPlans("bob")).map((p) => p.company)).toEqual(["OwnedByBob"]);
      expect(await s.listPlans("mallory")).toEqual([]);

      expect((await s.getPlan(UUID_A, "alice"))?.plan.company).toBe("OwnedByAlice");
      expect(await s.getPlan(UUID_A, "bob")).toBeNull();
      expect(await s.getPlan(UUID_A, "")).toBeNull();

      expect(await s.deletePlan(UUID_A, "bob")).toBe(false);
      expect(await s.getPlan(UUID_A, "alice")).not.toBeNull();
      expect(await s.deletePlan(UUID_A, "alice")).toBe(true);
      expect(await s.getPlan(UUID_A, "alice")).toBeNull();
    });

    it("returns the client session id, not an internal namespaced thread id", async () => {
      await s.savePlan(makePlan({ id: UUID_A }), EMPTY_CHARTS, "alice", "client-session-1");
      expect((await s.listPlans("alice"))[0].threadId).toBe("client-session-1");
      expect((await s.getPlan(UUID_A, "alice"))?.threadId).toBe("client-session-1");
    });

    it("will not let another owner overwrite a plan id they do not own", async () => {
      await s.savePlan(makePlan({ id: UUID_A, company: "Original" }), EMPTY_CHARTS, "alice", "s");
      await s.savePlan(makePlan({ id: UUID_A, company: "Hijacked" }), EMPTY_CHARTS, "bob", "s");
      expect((await s.getPlan(UUID_A, "alice"))?.plan.company).toBe("Original");
      expect(await s.getPlan(UUID_A, "bob")).toBeNull();
    });

    it("updates in place for the same owner and bumps the stored version", async () => {
      await s.savePlan(makePlan({ id: UUID_A, version: 1 }), EMPTY_CHARTS, "alice", "s");
      await s.savePlan(makePlan({ id: UUID_A, version: 2, company: "Renamed" }), EMPTY_CHARTS, "alice", "s");
      const list = await s.listPlans("alice");
      expect(list).toHaveLength(1);
      expect(list[0]).toMatchObject({ version: 2, company: "Renamed" });
    });

    it("refuses to save a plan without an owner", async () => {
      await expect(s.savePlan(makePlan(), EMPTY_CHARTS, "", "s")).rejects.toThrow(/owner/i);
    });

    it("orders plans by most recently updated and honours the limit", async () => {
      await s.savePlan(makePlan({ id: UUID_A, company: "First" }), EMPTY_CHARTS, "carol", "s");
      await sleep(15);
      await s.savePlan(makePlan({ id: UUID_B, company: "Second" }), EMPTY_CHARTS, "carol", "s");
      expect((await s.listPlans("carol")).map((p) => p.company)).toEqual(["Second", "First"]);
      expect((await s.listPlans("carol", 1)).map((p) => p.company)).toEqual(["Second"]);
    });

    it("stores a plan exactly as written, keys in the same order, with non-Latin text intact", async () => {
      const plan = makePlan({
        id: UUID_A,
        company_overview: "Acme \u2014 \u682a\u5f0f\u4f1a\u793e \ud83d\ude80 \u00fc\u00f1\u00ee",
        confidence: { pain_points: { level: "LOW", rationale: "z" }, company_overview: { level: "HIGH", rationale: "a" } },
      });
      await s.savePlan(plan, EMPTY_CHARTS, "alice", "s");
      const back = (await s.getPlan(UUID_A, "alice"))!;
      expect(back.plan).toEqual(plan);
      expect(Object.keys(back.plan.confidence!)).toEqual(["pain_points", "company_overview"]);
      expect(back.charts).toEqual(EMPTY_CHARTS);
    });

    it("treats SQL-looking text as data", async () => {
      const evil = "Acme'); DROP TABLE plans; --";
      await s.savePlan(makePlan({ id: UUID_A, company: evil }), EMPTY_CHARTS, evil, "s");
      expect((await s.listPlans(evil))[0].company).toBe(evil);
      expect(await s.listPlans("someone-else")).toEqual([]);
    });

    it("survives many saves of the same plan at once and ends in a consistent state", async () => {
      await s.savePlan(makePlan({ id: UUID_A, version: 1 }), EMPTY_CHARTS, "alice", "s");
      const saves = Array.from({ length: 12 }, (_, i) => s.savePlan(makePlan({ id: UUID_A, version: i + 2 }), EMPTY_CHARTS, "alice", "s"));
      await expect(Promise.all(saves)).resolves.toBeDefined();
      const row = (await s.listPlans("alice"))[0];
      const stored = (await s.getPlan(UUID_A, "alice"))!;
      expect(stored.plan.version).toBe(row.version); // the summary row and the stored plan agree
      expect(row.version).toBeGreaterThanOrEqual(2);
      expect((await s.getPreviousPlan(UUID_A, "alice"))!.plan.version).toBeLessThan(row.version);
    });
  });

  describe(`${label}: plan version history`, () => {
    let h: StoreHandle;
    let s: PlanStore;
    beforeEach(async () => {
      h = await make();
      s = h.store;
    });
    afterEach(() => h.cleanup());

    it("keeps the version that a newer save replaces, and compares against the latest one", async () => {
      await s.savePlan(makePlan({ id: UUID_A, version: 1, company_overview: "First text." }), EMPTY_CHARTS, "alice", "s");
      expect(await s.getPreviousPlan(UUID_A, "alice")).toBeNull();

      await s.savePlan(makePlan({ id: UUID_A, version: 2, company_overview: "Second text." }), EMPTY_CHARTS, "alice", "s");
      await s.savePlan(makePlan({ id: UUID_A, version: 3, company_overview: "Third text." }), EMPTY_CHARTS, "alice", "s");

      const prev = (await s.getPreviousPlan(UUID_A, "alice"))!;
      expect(prev.kind).toBe("version");
      expect(prev.plan.version).toBe(2);
      expect(prev.plan.company_overview).toBe("Second text.");
    });

    it("does not add history when the same version is saved again", async () => {
      await s.savePlan(makePlan({ id: UUID_A, version: 1 }), EMPTY_CHARTS, "alice", "s");
      await s.savePlan(makePlan({ id: UUID_A, version: 1, company_overview: "Refined." }), EMPTY_CHARTS, "alice", "s");
      expect(await s.getPreviousPlan(UUID_A, "alice")).toBeNull();
    });

    it("removes the history when the plan is deleted", async () => {
      await s.savePlan(makePlan({ id: UUID_A, version: 1, company_overview: "Old." }), EMPTY_CHARTS, "alice", "s");
      await s.savePlan(makePlan({ id: UUID_A, version: 2 }), EMPTY_CHARTS, "alice", "s");
      expect(await s.getPreviousPlan(UUID_A, "alice")).not.toBeNull();
      await s.deletePlan(UUID_A, "alice");
      // The same id, saved fresh at a higher version, must not pick up the deleted plan's old snapshot.
      await s.savePlan(makePlan({ id: UUID_A, version: 3 }), EMPTY_CHARTS, "alice", "s");
      expect(await s.getPreviousPlan(UUID_A, "alice")).toBeNull();
    });

    it("never records history for, or reveals it to, someone who does not own the plan", async () => {
      await s.savePlan(makePlan({ id: UUID_A, version: 1 }), EMPTY_CHARTS, "alice", "s");
      await s.savePlan(makePlan({ id: UUID_A, version: 2 }), EMPTY_CHARTS, "bob", "s"); // refused: not bob's plan
      expect(await s.getPreviousPlan(UUID_A, "alice")).toBeNull(); // so nothing was snapshotted either

      await s.savePlan(makePlan({ id: UUID_A, version: 2 }), EMPTY_CHARTS, "alice", "s");
      expect(await s.getPreviousPlan(UUID_A, "alice")).not.toBeNull();
      expect(await s.getPreviousPlan(UUID_A, "bob")).toBeNull();
      expect(await s.getPreviousPlan(UUID_A, "")).toBeNull();
    });

    it("compares a re-researched company with the owner's earlier plan, not the other way round", async () => {
      await s.savePlan(makePlan({ id: UUID_A, company: "Acme", company_overview: "Old view." }), EMPTY_CHARTS, "alice", "s1");
      await sleep(15);
      await s.savePlan(makePlan({ id: UUID_B, company: "  acme ", company_overview: "New view." }), EMPTY_CHARTS, "alice", "s2");

      const prev = (await s.getPreviousPlan(UUID_B, "alice"))!;
      expect(prev.kind).toBe("company");
      expect(prev.plan.company_overview).toBe("Old view.");
      expect(await s.getPreviousPlan(UUID_A, "alice")).toBeNull();
    });

    it("does not compare with another company or another owner's plan", async () => {
      await s.savePlan(makePlan({ id: UUID_A, company: "Globex" }), EMPTY_CHARTS, "alice", "s1");
      await s.savePlan(makePlan({ id: UUID_B, company: "Acme" }), EMPTY_CHARTS, "bob", "s2");
      await sleep(15);
      await s.savePlan(makePlan({ id: UUID_C, company: "Acme" }), EMPTY_CHARTS, "alice", "s3");
      expect(await s.getPreviousPlan(UUID_C, "alice")).toBeNull();
    });

    it("prefers the plan's own earlier version over another plan for the same company", async () => {
      await s.savePlan(makePlan({ id: UUID_A, company: "Acme", version: 1, company_overview: "Other plan." }), EMPTY_CHARTS, "alice", "s1");
      await sleep(15);
      await s.savePlan(makePlan({ id: UUID_B, company: "Acme", version: 1, company_overview: "Own v1." }), EMPTY_CHARTS, "alice", "s2");
      await s.savePlan(makePlan({ id: UUID_B, company: "Acme", version: 2, company_overview: "Own v2." }), EMPTY_CHARTS, "alice", "s2");
      const prev = (await s.getPreviousPlan(UUID_B, "alice"))!;
      expect(prev.kind).toBe("version");
      expect(prev.plan.company_overview).toBe("Own v1.");
    });
  });

  describe(`${label}: seller profiles belong to their owner`, () => {
    let h: StoreHandle;
    let s: PlanStore;
    beforeEach(async () => {
      h = await make();
      s = h.store;
    });
    afterEach(() => h.cleanup());

    const profile = (over: Record<string, unknown> = {}) => ({
      company: "Sift",
      product: "A fraud detection API for online payments",
      idealCustomer: "Marketplaces with over $100M GMV",
      problems: ["Chargebacks", "Account takeover"],
      differentiators: ["Real-time scoring"],
      competitors: ["Riskified", "Forter"],
      proof: ["Cut chargebacks 40% at a travel marketplace"],
      ...over,
    });

    it("has none until one is saved, then reads back exactly what was saved", async () => {
      expect(await s.getProfile("alice")).toBeNull();
      await s.saveProfile("alice", profile(), new Date("2026-12-01T10:00:00Z"));
      expect(await s.getProfile("alice")).toEqual({ profile: profile(), updatedAt: "2026-12-01T10:00:00.000Z" });
    });

    it("keeps one profile per owner: a second save replaces the first", async () => {
      await s.saveProfile("alice", profile());
      await s.saveProfile("alice", profile({ product: "Identity verification for banks", competitors: [] }), new Date("2026-12-02T00:00:00Z"));
      const got = await s.getProfile("alice");
      expect(got?.profile.product).toBe("Identity verification for banks");
      expect(got?.profile.competitors).toEqual([]);
      expect(got?.updatedAt).toBe("2026-12-02T00:00:00.000Z");
    });

    it("never shows one owner's profile to another, and deletes only the owner's own", async () => {
      await s.saveProfile("alice", profile());
      await s.saveProfile("bob", profile({ company: "BobCo" }));
      expect((await s.getProfile("bob"))?.profile.company).toBe("BobCo");
      expect(await s.getProfile("mallory")).toBeNull();
      expect(await s.deleteProfile("mallory")).toBe(false);
      expect(await s.deleteProfile("alice")).toBe(true);
      expect(await s.getProfile("alice")).toBeNull();
      expect((await s.getProfile("bob"))?.profile.company).toBe("BobCo");
      expect(await s.deleteProfile("alice")).toBe(false);
    });

    it("stores hostile text as data", async () => {
      const evil = "x'); DROP TABLE seller_profiles; --";
      await s.saveProfile("alice", profile({ product: evil }));
      expect((await s.getProfile("alice"))?.profile.product).toBe(evil);
    });

    it("refuses a profile with no owner", async () => {
      await expect(s.saveProfile("", profile())).rejects.toThrow(/owner/);
    });
  });

  describe(`${label}: share links`, () => {
    let h: StoreHandle;
    let s: PlanStore;
    beforeEach(async () => {
      h = await make();
      s = h.store;
    });
    afterEach(() => h.cleanup());

    const T1 = "t".repeat(43);
    const T2 = "u".repeat(43);
    const now = new Date("2026-12-01T00:00:00Z");
    const later = (days: number) => new Date(now.getTime() + days * 86_400_000);

    it("opens the plan as it is now, not as it was when the link was made", async () => {
      await s.savePlan(makePlan({ id: UUID_A, company: "Shared Co", version: 1 }), EMPTY_CHARTS, "alice", "sess");
      const share = await s.createShare(UUID_A, "alice", T1, now);
      expect(share).toEqual({ token: T1, planId: UUID_A, createdAt: now.toISOString(), expiresAt: later(30).toISOString() });
      await s.savePlan(makePlan({ id: UUID_A, company: "Shared Co", version: 2, goal: "New goal" }), EMPTY_CHARTS, "alice", "sess");
      const opened = await s.openShare(T1, later(1));
      expect(opened?.plan.version).toBe(2);
      expect(opened?.plan.goal).toBe("New goal");
      expect(await s.getShare(UUID_A, "alice", later(1))).toMatchObject({ token: T1 });
    });

    it("only lets the plan's owner make, see or end its link", async () => {
      await s.savePlan(makePlan({ id: UUID_A }), EMPTY_CHARTS, "alice", "sess");
      expect(await s.createShare(UUID_A, "mallory", T1, now)).toBeNull();
      expect(await s.openShare(T1, now)).toBeNull();
      await s.createShare(UUID_A, "alice", T1, now);
      expect(await s.getShare(UUID_A, "mallory", now)).toBeNull();
      expect(await s.deleteShare(UUID_A, "mallory")).toBe(false);
      expect(await s.openShare(T1, now)).not.toBeNull();
      expect(await s.createShare(UUID_B, "alice", T2, now)).toBeNull(); // no such plan
    });

    it("keeps one link per plan: a new one ends the old one", async () => {
      await s.savePlan(makePlan({ id: UUID_A }), EMPTY_CHARTS, "alice", "sess");
      await s.createShare(UUID_A, "alice", T1, now);
      await s.createShare(UUID_A, "alice", T2, now);
      expect(await s.openShare(T1, now)).toBeNull();
      expect((await s.openShare(T2, now))?.plan.id).toBe(UUID_A);
      expect((await s.getShare(UUID_A, "alice", now))?.token).toBe(T2);
    });

    it("stops working when ended, when it expires, and when the plan is deleted", async () => {
      await s.savePlan(makePlan({ id: UUID_A }), EMPTY_CHARTS, "alice", "sess");
      await s.createShare(UUID_A, "alice", T1, now);
      expect(await s.openShare(T1, later(30))).toBeNull(); // expiry is exclusive
      expect(await s.getShare(UUID_A, "alice", later(31))).toBeNull();
      expect(await s.openShare(T1, later(29))).not.toBeNull();
      expect(await s.deleteShare(UUID_A, "alice")).toBe(true);
      expect(await s.openShare(T1, now)).toBeNull();
      expect(await s.deleteShare(UUID_A, "alice")).toBe(false);

      await s.createShare(UUID_A, "alice", T2, now);
      await s.deletePlan(UUID_A, "alice");
      expect(await s.openShare(T2, now)).toBeNull();
      await s.savePlan(makePlan({ id: UUID_A }), EMPTY_CHARTS, "alice", "sess"); // same id again: the old link stays dead
      expect(await s.openShare(T2, now)).toBeNull();
    });

    it("treats an unknown or hostile token as no link", async () => {
      expect(await s.openShare("' OR '1'='1", now)).toBeNull();
      expect(await s.openShare("", now)).toBeNull();
    });
  });
}