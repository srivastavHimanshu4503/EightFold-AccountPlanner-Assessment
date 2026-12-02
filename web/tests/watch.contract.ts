/** Scheduled re-research: the behaviour both plan stores must share. Called from the SQLite and Postgres test files. */
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { SCHEDULE_SLACK_HOURS, type PlanStore } from "@/lib/store/types";
import { EMPTY_CHARTS, UUID_A, UUID_B, makePlan } from "./fixtures";
import type { StoreHandle } from "./store.contract";

const HOUR = 3_600_000;
/** A plan is due SLACK hours before its full interval, so it lands on the same scheduler slot (see SCHEDULE_SLACK_HOURS). */
const SLACK = SCHEDULE_SLACK_HOURS;
const ids = Array.from({ length: 8 }, (_, i) => `4000000${i}-0000-4000-8000-000000000000`);

export function defineWatchContract(label: string, make: () => Promise<StoreHandle>) {
  describe(`${label}: scheduled re-research (watches)`, () => {
    let h: StoreHandle;
    let s: PlanStore;
    beforeEach(async () => {
      h = await make();
      s = h.store;
    });
    afterEach(() => h.cleanup());

    const save = (id: string, owner = "alice", company = "Acme", over: Parameters<typeof makePlan>[0] = {}) =>
      s.savePlan(makePlan({ id, company, ...over }), EMPTY_CHARTS, owner, `sess-${id.slice(0, 8)}`);

    it("puts only the owner's own plan on a schedule, first run one interval away", async () => {
      await save(UUID_A);
      expect(await s.setWatch(UUID_A, "bob", 24)).toEqual({ ok: false, reason: "not_found" });
      expect(await s.setWatch(UUID_B, "alice", 24)).toEqual({ ok: false, reason: "not_found" });

      const before = Date.now();
      const res = await s.setWatch(UUID_A, "alice", 168);
      expect(res.ok).toBe(true);
      const w = (res as { watch: { planId: string; everyHours: number; nextRunAt: string } }).watch;
      expect(w).toMatchObject({ planId: UUID_A, everyHours: 168 });
      expect(Date.parse(w.nextRunAt) - before).toBeGreaterThan((168 - SLACK) * HOUR - 5_000);
      expect(Date.parse(w.nextRunAt) - before).toBeLessThan((168 - SLACK) * HOUR + 5_000);

      expect((await s.getWatch(UUID_A, "alice"))?.everyHours).toBe(168);
      expect(await s.getWatch(UUID_A, "bob")).toBeNull();
      expect(await s.getWatch(UUID_A, "")).toBeNull();
    });

    it("takes a plan off the schedule, and only for its owner", async () => {
      await save(UUID_A);
      await s.setWatch(UUID_A, "alice", 24);
      await s.setWatch(UUID_A, "bob", null); // not bob's plan: no effect
      expect(await s.getWatch(UUID_A, "alice")).not.toBeNull();
      expect(await s.setWatch(UUID_A, "alice", null)).toEqual({ ok: true, watch: null });
      expect(await s.getWatch(UUID_A, "alice")).toBeNull();
    });

    it("allows five scheduled plans per owner, lets an existing one change, and frees a slot when one is removed", async () => {
      for (const id of ids.slice(0, 6)) await save(id);
      for (const id of ids.slice(0, 5)) expect((await s.setWatch(id, "alice", 24)).ok).toBe(true);
      expect(await s.setWatch(ids[5], "alice", 24)).toEqual({ ok: false, reason: "limit" });
      expect((await s.setWatch(ids[0], "alice", 720)).ok).toBe(true); // changing one that is already scheduled
      await s.setWatch(ids[1], "alice", null);
      expect((await s.setWatch(ids[5], "alice", 24)).ok).toBe(true);

      await save(ids[6], "bob");
      expect((await s.setWatch(ids[6], "bob", 24)).ok).toBe(true); // limits are per owner
    });

    it("moves the next run when the interval changes", async () => {
      await save(UUID_A);
      const a = (await s.setWatch(UUID_A, "alice", 24)) as { watch: { nextRunAt: string } };
      const b = (await s.setWatch(UUID_A, "alice", 720)) as { watch: { nextRunAt: string; everyHours: number } };
      expect(b.watch.everyHours).toBe(720);
      expect(Date.parse(b.watch.nextRunAt)).toBeGreaterThan(Date.parse(a.watch.nextRunAt) + 600 * HOUR);
    });

    it("claims a plan only when it is due, with what the scheduler needs, and only once per lease", async () => {
      await save(UUID_A, "alice", "Acme", { goal: "Sell fraud detection" });
      await s.setWatch(UUID_A, "alice", 24);
      const now = Date.now();

      expect(await s.claimDueWatches(new Date(now + (23 - SLACK) * HOUR), 5)).toEqual([]); // not due yet

      const due = await s.claimDueWatches(new Date(now + 25 * HOUR), 5);
      expect(due).toEqual([{ planId: UUID_A, ownerId: "alice", threadId: `sess-${UUID_A.slice(0, 8)}`, company: "Acme", goal: "Sell fraud detection", everyHours: 24, notify: false }]);

      // A second scheduler a moment later finds nothing: the first one holds the lease.
      expect(await s.claimDueWatches(new Date(now + 25 * HOUR + 60_000), 5)).toEqual([]);
      // If the first scheduler died, the plan is picked up again once the lease runs out.
      expect((await s.claimDueWatches(new Date(now + 26 * HOUR), 5)).map((d) => d.planId)).toEqual([UUID_A]);
    });

    it("hands out at most `limit` plans per call, each plan once, across all owners", async () => {
      for (const [i, id] of ids.entries()) await save(id, i < 4 ? "alice" : "bob", `Co${i}`);
      for (const [i, id] of ids.entries()) await s.setWatch(id, i < 4 ? "alice" : "bob", 24);
      const later = new Date(Date.now() + 30 * HOUR);

      const got: string[] = [];
      for (let i = 0; i < 3; i++) {
        const batch = await s.claimDueWatches(later, 3);
        expect(batch.length).toBeLessThanOrEqual(3);
        got.push(...batch.map((d) => d.planId));
      }
      expect(got).toHaveLength(8);
      expect(new Set(got).size).toBe(8);
      expect(await s.claimDueWatches(later, 3)).toEqual([]);
    });

    it("records a successful refresh and schedules the next one a full interval later", async () => {
      await save(UUID_A);
      await s.setWatch(UUID_A, "alice", 168);
      await s.finishWatch(UUID_A, { ok: true, changes: 7 }, new Date("2027-03-01T10:00:00.000Z"));
      expect(await s.getWatch(UUID_A, "alice")).toEqual({
        planId: UUID_A,
        everyHours: 168,
        nextRunAt: "2027-03-08T08:00:00.000Z", // a week, less the slack
        lastRunAt: "2027-03-01T10:00:00.000Z",
        lastStatus: "ok",
        lastChanges: 7,
        notify: false,
      });
    });

    it("keeps a daily plan on the same slot of a scheduler that calls every 12 hours, even when it starts late", async () => {
      await save(UUID_A);
      await s.setWatch(UUID_A, "alice", 24);
      // The scheduler calls at 00:17 and 12:17 UTC, up to 40 minutes late, and each refresh takes 10 minutes.
      let t = Date.parse("2027-03-01T00:17:00.000Z");
      await s.finishWatch(UUID_A, { ok: true }, new Date(t + 10 * 60_000));
      const runs: string[] = [];
      for (let call = 1; call <= 12; call++) {
        t += 12 * HOUR;
        const start = new Date(t + ((call * 7) % 41) * 60_000);
        const due = await s.claimDueWatches(start, 5);
        if (due.length) {
          runs.push(start.toISOString().slice(0, 13));
          await s.finishWatch(UUID_A, { ok: true }, new Date(start.getTime() + 10 * 60_000));
        }
      }
      // Six days, six runs, always on the 00:17 call: once a day, never skipped to 36 hours.
      expect(runs).toEqual(["2027-03-02T00", "2027-03-03T00", "2027-03-04T00", "2027-03-05T00", "2027-03-06T00", "2027-03-07T00"]);
    });

    it("records a failed refresh, keeps the last known change count, and does not retry sooner than the interval", async () => {
      await save(UUID_A);
      await s.setWatch(UUID_A, "alice", 24);
      await s.finishWatch(UUID_A, { ok: true, changes: 3 }, new Date("2027-03-01T10:00:00.000Z"));
      await s.finishWatch(UUID_A, { ok: false, error: "Every provider\nfailed.   " + "x".repeat(500) }, new Date("2027-03-02T10:00:00.000Z"));
      const w = (await s.getWatch(UUID_A, "alice"))!;
      expect(w.lastStatus).toBe("failed");
      expect(w.lastChanges).toBe(3);
      expect(w.nextRunAt).toBe("2027-03-03T08:00:00.000Z");
      expect(w.lastError).toMatch(/^Every provider failed\. x+$/);
      expect(w.lastError!.length).toBeLessThanOrEqual(300);
    });

    it("ignores the result of a run whose plan was unscheduled meanwhile", async () => {
      await save(UUID_A);
      await s.setWatch(UUID_A, "alice", 24);
      await s.setWatch(UUID_A, "alice", null);
      await expect(s.finishWatch(UUID_A, { ok: true, changes: 1 }, new Date())).resolves.toBeUndefined();
      expect(await s.getWatch(UUID_A, "alice")).toBeNull();
    });

    it("shows the schedule in the plan list, only for plans that have one", async () => {
      await save(UUID_A, "alice", "Watched");
      await save(UUID_B, "alice", "Plain");
      await s.setWatch(UUID_A, "alice", 24);
      await s.finishWatch(UUID_A, { ok: true, changes: 2 }, new Date("2027-03-01T10:00:00.000Z"));
      const list = await s.listPlans("alice");
      const watched = list.find((p) => p.company === "Watched")!;
      const plain = list.find((p) => p.company === "Plain")!;
      expect(watched.watch).toEqual({ everyHours: 24, lastRunAt: "2027-03-01T10:00:00.000Z", lastStatus: "ok", lastChanges: 2 });
      expect("watch" in plain).toBe(false);
    });

    it("removes the schedule when the plan is deleted", async () => {
      await save(UUID_A);
      await s.setWatch(UUID_A, "alice", 24);
      await s.deletePlan(UUID_A, "alice");
      expect(await s.claimDueWatches(new Date(Date.now() + 48 * HOUR), 5)).toEqual([]);
      await save(UUID_A); // same id again: it must not inherit the old schedule
      expect(await s.getWatch(UUID_A, "alice")).toBeNull();
    });
  });

  describe(`${label}: email alerts on a schedule`, () => {
    let h: StoreHandle;
    let s: PlanStore;
    beforeEach(async () => {
      h = await make();
      s = h.store;
    });
    afterEach(() => h.cleanup());
    const save = (id = UUID_A, owner = "alice") => s.savePlan(makePlan({ id }), EMPTY_CHARTS, owner, `sess-${id.slice(0, 8)}`);

    it("is off by default, switches on and off, and the scheduler sees it", async () => {
      await save();
      expect((await s.setWatch(UUID_A, "alice", 24)).ok).toBe(true);
      expect((await s.getWatch(UUID_A, "alice"))?.notify).toBe(false);
      expect((await s.setWatchNotify(UUID_A, "alice", true))?.notify).toBe(true);
      const due = await s.claimDueWatches(new Date(Date.now() + 25 * HOUR), 5);
      expect(due.map((d) => d.notify)).toEqual([true]);
      expect((await s.setWatchNotify(UUID_A, "alice", false))?.notify).toBe(false);
    });

    it("keeps the choice when the interval changes, and forgets it when the schedule is turned off", async () => {
      await save();
      await s.setWatch(UUID_A, "alice", 24);
      await s.setWatchNotify(UUID_A, "alice", true);
      await s.setWatch(UUID_A, "alice", 168);
      expect((await s.getWatch(UUID_A, "alice"))?.notify).toBe(true);
      await s.setWatch(UUID_A, "alice", null);
      await s.setWatch(UUID_A, "alice", 24);
      expect((await s.getWatch(UUID_A, "alice"))?.notify).toBe(false);
    });

    it("only lets the owner change it, and needs a schedule to exist", async () => {
      await save();
      expect(await s.setWatchNotify(UUID_A, "alice", true)).toBeNull(); // no schedule yet
      await s.setWatch(UUID_A, "alice", 24);
      expect(await s.setWatchNotify(UUID_A, "mallory", true)).toBeNull();
      expect((await s.getWatch(UUID_A, "alice"))?.notify).toBe(false);
      expect(await s.setWatchNotify(UUID_B, "alice", true)).toBeNull(); // no such plan
    });

    it("records a sent alert, and a failed one without losing when the last one went out", async () => {
      await save();
      await s.setWatch(UUID_A, "alice", 24);
      const t1 = new Date("2026-12-01T10:00:00Z");
      await s.finishNotification(UUID_A, { ok: true }, t1);
      expect(await s.getWatch(UUID_A, "alice")).toMatchObject({ lastNotifiedAt: t1.toISOString() });
      await s.finishNotification(UUID_A, { ok: false, error: "535 Authentication failed\n  at line 2" }, new Date("2026-12-02T10:00:00Z"));
      const w = (await s.getWatch(UUID_A, "alice"))!;
      expect(w.lastNotifiedAt).toBe(t1.toISOString());
      expect(w.lastNotifyError).toBe("535 Authentication failed at line 2"); // one line
      await s.finishNotification(UUID_A, { ok: true }, new Date("2026-12-03T10:00:00Z"));
      expect((await s.getWatch(UUID_A, "alice"))?.lastNotifyError).toBeUndefined();
    });
  });
}