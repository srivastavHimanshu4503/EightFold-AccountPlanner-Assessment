/** Accounts and sessions: the behaviour both databases must share. Called from the SQLite and Postgres test files. */
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import type { PlanStore } from "@/lib/store/types";
import type { StoreHandle } from "./store.contract";

const U1 = "10000000-0000-4000-8000-000000000001";
const U2 = "10000000-0000-4000-8000-000000000002";
const U3 = "10000000-0000-4000-8000-000000000003";
const HOUR = 3_600_000;
const T0 = new Date("2027-01-01T10:00:00.000Z");
const later = (ms: number) => new Date(T0.getTime() + ms);

export function defineAccountsContract(label: string, make: () => Promise<StoreHandle>) {
  describe(`${label}: accounts`, () => {
    let h: StoreHandle;
    let s: PlanStore;
    beforeEach(async () => {
      h = await make();
      s = h.store;
    });
    afterEach(() => h.cleanup());

    const add = (id: string, email: string, role: "admin" | "member" = "member") => s.createUser({ id, email, passwordHash: `hash-of-${email}`, role });

    it("creates a user and returns it without the password hash", async () => {
      const res = await add(U1, "ana@example.com");
      expect(res.ok).toBe(true);
      const user = (res as unknown as { user: Record<string, unknown> }).user;
      expect(user).toMatchObject({ id: U1, email: "ana@example.com", role: "member", disabled: false });
      expect(typeof user.createdAt).toBe("string");
      expect(JSON.stringify(user)).not.toContain("hash");
      expect(JSON.stringify(await s.getUser(U1))).not.toContain("hash");
      expect(JSON.stringify(await s.listUsers())).not.toContain("hash");
    });

    it("refuses a second account for the same email, and a second account with the same id", async () => {
      await add(U1, "ana@example.com");
      expect(await add(U2, "ana@example.com")).toEqual({ ok: false, reason: "email_taken" });
      expect(await add(U1, "other@example.com")).toEqual({ ok: false, reason: "id_taken" });
      expect((await s.listUsers()).map((u) => u.email)).toEqual(["ana@example.com"]);
    });

    it("keeps the hash and lockout state on the sign-in record only", async () => {
      await add(U1, "ana@example.com");
      const rec = (await s.findUserByEmail("ana@example.com"))!;
      expect(rec).toMatchObject({ id: U1, passwordHash: "hash-of-ana@example.com", failedLogins: 0 });
      expect(rec.lockedUntil).toBeUndefined();
      expect(await s.findUserByEmail("nobody@example.com")).toBeNull();
      expect(await s.getUser(U3)).toBeNull();
    });

    it("rejects a role the schema does not allow", async () => {
      await expect(s.createUser({ id: U1, email: "x@example.com", passwordHash: "h", role: "root" as never })).rejects.toThrow();
    });

    it("lists users oldest first and honours the limit", async () => {
      await add(U1, "a@example.com");
      await new Promise((r) => setTimeout(r, 5));
      await add(U2, "b@example.com");
      expect((await s.listUsers()).map((u) => u.email)).toEqual(["a@example.com", "b@example.com"]);
      expect(await s.listUsers(1)).toHaveLength(1);
    });

    it("changes a role, and counts only enabled administrators", async () => {
      await add(U1, "boss@example.com", "admin");
      await add(U2, "ana@example.com");
      expect(await s.countActiveAdmins()).toBe(1);
      expect(await s.setRole(U2, "admin")).toBe("ok");
      expect(await s.countActiveAdmins()).toBe(2);
      expect(await s.setDisabled(U1, true)).toBe("ok");
      expect(await s.countActiveAdmins()).toBe(1);
      expect(await s.setRole(U3, "admin")).toBe("not_found");
    });

    it("never removes the last enabled administrator, by demotion or by disabling", async () => {
      await add(U1, "boss@example.com", "admin");
      expect(await s.setRole(U1, "member")).toBe("last_admin");
      expect(await s.setDisabled(U1, true)).toBe("last_admin");
      expect(await s.countActiveAdmins()).toBe(1);
      expect((await s.getUser(U1))?.role).toBe("admin");

      await add(U2, "second@example.com", "admin");
      expect(await s.setRole(U1, "member")).toBe("ok"); // fine once there is another
      expect(await s.setRole(U2, "member")).toBe("last_admin"); // and now U2 is the last one
      expect(await s.setDisabled(U2, true)).toBe("last_admin");
    });

    it("a disabled administrator does not count, so the only enabled one stays protected", async () => {
      await add(U1, "boss@example.com", "admin");
      await add(U2, "other@example.com", "admin");
      await s.setDisabled(U2, true);
      expect(await s.setRole(U1, "member")).toBe("last_admin");
      expect(await s.setRole(U2, "member")).toBe("ok"); // demoting an already-disabled admin removes nobody
    });

    it("lets members be demoted, disabled and re-enabled freely", async () => {
      await add(U1, "boss@example.com", "admin");
      await add(U2, "ana@example.com");
      expect(await s.setDisabled(U2, true)).toBe("ok");
      expect(await s.setDisabled(U2, false)).toBe("ok");
      expect(await s.setRole(U2, "member")).toBe("ok");
    });

    it("two administrators demoting each other at the same moment cannot leave none", async () => {
      await add(U1, "a@example.com", "admin");
      await add(U2, "b@example.com", "admin");
      const results = await Promise.all([s.setRole(U1, "member"), s.setRole(U2, "member")]);
      expect(results.filter((r) => r === "ok")).toHaveLength(1);
      expect(results.filter((r) => r === "last_admin")).toHaveLength(1);
      expect(await s.countActiveAdmins()).toBe(1);
    });
  });

  describe(`${label}: sessions`, () => {
    let h: StoreHandle;
    let s: PlanStore;
    beforeEach(async () => {
      h = await make();
      s = h.store;
      await s.createUser({ id: U1, email: "ana@example.com", passwordHash: "h", role: "member" });
    });
    afterEach(() => h.cleanup());

    const open = (hash: string, user = U1, now = T0, ttl = 24 * HOUR) => s.createSession({ tokenHash: hash, userId: user, now, ttlMs: ttl, userAgent: "test-agent" });

    it("finds a live session with its user, and nothing for an unknown token", async () => {
      await open("tok-1");
      const found = (await s.getSession("tok-1", later(HOUR)))!;
      expect(found.user).toMatchObject({ id: U1, email: "ana@example.com" });
      expect(found.expiresAt).toBe(later(24 * HOUR).toISOString());
      expect(await s.getSession("tok-unknown", later(HOUR))).toBeNull();
    });

    it("stops honouring a session at its expiry", async () => {
      await open("tok-1", U1, T0, HOUR);
      expect(await s.getSession("tok-1", later(HOUR - 1))).not.toBeNull();
      expect(await s.getSession("tok-1", later(HOUR))).toBeNull();
      expect(await s.getSession("tok-1", later(HOUR + 1))).toBeNull();
    });

    it("slides the expiry forward when touched", async () => {
      await open("tok-1", U1, T0, HOUR);
      await s.touchSession("tok-1", later(30 * 60_000), later(5 * HOUR));
      const found = (await s.getSession("tok-1", later(2 * HOUR)))!;
      expect(found.expiresAt).toBe(later(5 * HOUR).toISOString());
      expect(found.lastSeenAt).toBe(later(30 * 60_000).toISOString());
    });

    it("ends the session on sign-out and leaves other sessions alone", async () => {
      await open("tok-1");
      await open("tok-2");
      await s.deleteSession("tok-1");
      expect(await s.getSession("tok-1", later(HOUR))).toBeNull();
      expect(await s.getSession("tok-2", later(HOUR))).not.toBeNull();
    });

    it("ends every session of a user the moment the account is disabled, and enabling does not bring them back", async () => {
      await open("tok-1");
      await open("tok-2");
      expect(await s.setDisabled(U1, true)).toBe("ok");
      expect(await s.getSession("tok-1", later(HOUR))).toBeNull();
      expect(await s.getSession("tok-2", later(HOUR))).toBeNull();
      await s.setDisabled(U1, false);
      expect(await s.getSession("tok-1", later(HOUR))).toBeNull();
      expect(await s.setDisabled(U3, true)).toBe("not_found");
    });

    it("refuses a session for a user who is disabled, even if its row was somehow left behind", async () => {
      await open("tok-1");
      await h.store.setRole(U1, "member"); // touch the row, nothing else
      await s.setDisabled(U1, true);
      await open("tok-late"); // a session created after disabling
      expect(await s.getSession("tok-late", later(HOUR))).toBeNull();
    });

    it("purges expired sessions and reports how many", async () => {
      await open("old-1", U1, T0, HOUR);
      await open("old-2", U1, T0, 2 * HOUR);
      await open("fresh", U1, T0, 48 * HOUR);
      expect(await s.purgeExpiredSessions(later(3 * HOUR))).toBe(2);
      expect(await s.getSession("fresh", later(3 * HOUR))).not.toBeNull();
      expect(await s.purgeExpiredSessions(later(3 * HOUR))).toBe(0);
    });

    it("changing the password ends every other session but keeps the one making the change", async () => {
      await open("mine");
      await open("other-device");
      expect(await s.setPassword(U1, "new-hash", "mine")).toBe(true);
      expect(await s.getSession("mine", later(HOUR))).not.toBeNull();
      expect(await s.getSession("other-device", later(HOUR))).toBeNull();
      expect((await s.findUserByEmail("ana@example.com"))?.passwordHash).toBe("new-hash");
      expect(await s.setPassword(U3, "x")).toBe(false);
    });

    it("a password change without a kept session ends all of them", async () => {
      await open("a");
      await open("b");
      await s.setPassword(U1, "new-hash");
      expect(await s.getSession("a", later(HOUR))).toBeNull();
      expect(await s.getSession("b", later(HOUR))).toBeNull();
    });
  });

  describe(`${label}: sign-in lockout`, () => {
    let h: StoreHandle;
    let s: PlanStore;
    const policy = { maxFailures: 5, lockMs: 15 * 60_000 };
    beforeEach(async () => {
      h = await make();
      s = h.store;
      await s.createUser({ id: U1, email: "ana@example.com", passwordHash: "h", role: "member" });
    });
    afterEach(() => h.cleanup());

    const state = async () => (await s.findUserByEmail("ana@example.com"))!;

    it("locks the account on the fifth wrong password in a row, for the configured time", async () => {
      for (let i = 1; i <= 4; i++) expect((await s.recordLoginFailure(U1, later(i * 1000), policy)).locked).toBe(false);
      const fifth = await s.recordLoginFailure(U1, later(5000), policy);
      expect(fifth).toEqual({ locked: true, lockedUntil: later(5000 + 15 * 60_000).toISOString() });
      const rec = await state();
      expect(rec.failedLogins).toBe(5);
      expect(rec.lockedUntil).toBe(later(5000 + 15 * 60_000).toISOString());
    });

    it("starts counting again from one once a lock has run out", async () => {
      for (let i = 1; i <= 5; i++) await s.recordLoginFailure(U1, later(i * 1000), policy);
      const afterLock = later(5000 + 15 * 60_000 + 1);
      const res = await s.recordLoginFailure(U1, afterLock, policy);
      expect(res.locked).toBe(false);
      const rec = await state();
      expect(rec.failedLogins).toBe(1);
      expect(rec.lockedUntil).toBeUndefined();
    });

    it("keeps counting while a lock is still active", async () => {
      for (let i = 1; i <= 5; i++) await s.recordLoginFailure(U1, later(i * 1000), policy);
      await s.recordLoginFailure(U1, later(60_000), policy);
      expect((await state()).failedLogins).toBe(6);
    });

    it("clears the count and the lock on a successful sign-in, and records when", async () => {
      for (let i = 1; i <= 5; i++) await s.recordLoginFailure(U1, later(i * 1000), policy);
      await s.recordLoginSuccess(U1, later(HOUR));
      const rec = await state();
      expect(rec).toMatchObject({ failedLogins: 0, lastLoginAt: later(HOUR).toISOString() });
      expect(rec.lockedUntil).toBeUndefined();
    });

    it("does nothing for an account that does not exist", async () => {
      expect(await s.recordLoginFailure(U3, T0, policy)).toEqual({ locked: false });
    });

    it("loses no failures when guesses arrive at the same moment", async () => {
      await Promise.all(Array.from({ length: 12 }, (_, i) => s.recordLoginFailure(U1, later(i), policy)));
      const rec = await state();
      expect(rec.failedLogins).toBe(12);
      expect(rec.lockedUntil).toBeDefined();
    });
  });
}
