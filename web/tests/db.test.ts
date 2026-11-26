import fs from "node:fs";
import path from "node:path";
import Database from "better-sqlite3";
import { afterEach, describe, expect, it } from "vitest";
import { db, deletePlan, getPlan, listPlans, savePlan } from "@/lib/db";
import { DATA_DIR } from "@/lib/paths";
import { EMPTY_CHARTS, UUID_A, UUID_B, makePlan } from "./fixtures";

describe("plan storage is scoped to its owner", () => {
  // Plan ids are global primary keys, so every test must leave the table empty for the next one.
  afterEach(() => {
    db().prepare("DELETE FROM plans").run();
  });

  it("lists, opens and deletes only the caller's own plans", () => {
    savePlan(makePlan({ id: UUID_A, company: "OwnedByAlice" }), EMPTY_CHARTS, "alice", "sess-a");
    savePlan(makePlan({ id: UUID_B, company: "OwnedByBob" }), EMPTY_CHARTS, "bob", "sess-b");

    expect(listPlans("alice").map((p) => p.company)).toEqual(["OwnedByAlice"]);
    expect(listPlans("bob").map((p) => p.company)).toEqual(["OwnedByBob"]);
    expect(listPlans("mallory")).toEqual([]);

    expect(getPlan(UUID_A, "alice")?.plan.company).toBe("OwnedByAlice");
    expect(getPlan(UUID_A, "bob")).toBeNull();
    expect(getPlan(UUID_A, "")).toBeNull();

    expect(deletePlan(UUID_A, "bob")).toBe(false);
    expect(getPlan(UUID_A, "alice")).not.toBeNull();
    expect(deletePlan(UUID_A, "alice")).toBe(true);
    expect(getPlan(UUID_A, "alice")).toBeNull();
  });

  it("returns the client session id, not an internal namespaced thread id", () => {
    savePlan(makePlan({ id: UUID_A }), EMPTY_CHARTS, "alice", "client-session-1");
    expect(listPlans("alice")[0].threadId).toBe("client-session-1");
    deletePlan(UUID_A, "alice");
  });

  it("will not let another owner overwrite a plan id they do not own", () => {
    savePlan(makePlan({ id: UUID_A, company: "Original" }), EMPTY_CHARTS, "alice", "s");
    savePlan(makePlan({ id: UUID_A, company: "Hijacked" }), EMPTY_CHARTS, "bob", "s");
    expect(getPlan(UUID_A, "alice")?.plan.company).toBe("Original");
    expect(getPlan(UUID_A, "bob")).toBeNull();
    deletePlan(UUID_A, "alice");
  });

  it("updates in place for the same owner and bumps the stored version", () => {
    savePlan(makePlan({ id: UUID_A, version: 1 }), EMPTY_CHARTS, "alice", "s");
    savePlan(makePlan({ id: UUID_A, version: 2, company: "Renamed" }), EMPTY_CHARTS, "alice", "s");
    expect(listPlans("alice")).toHaveLength(1);
    expect(listPlans("alice")[0]).toMatchObject({ version: 2, company: "Renamed" });
    deletePlan(UUID_A, "alice");
  });

  it("refuses to save a plan without an owner", () => {
    expect(() => savePlan(makePlan(), EMPTY_CHARTS, "", "s")).toThrow(/owner/i);
  });

  it("orders plans by most recently updated", async () => {
    savePlan(makePlan({ id: UUID_A, company: "First" }), EMPTY_CHARTS, "carol", "s");
    await new Promise((r) => setTimeout(r, 15));
    savePlan(makePlan({ id: UUID_B, company: "Second" }), EMPTY_CHARTS, "carol", "s");
    expect(listPlans("carol").map((p) => p.company)).toEqual(["Second", "First"]);
    deletePlan(UUID_A, "carol");
    deletePlan(UUID_B, "carol");
  });
});

describe("migrating a database from before owner scoping existed", () => {
  it("adds the owner column and hides legacy rows instead of exposing them", () => {
    db().close();
    (globalThis as unknown as { __appDb?: unknown }).__appDb = undefined;
    const file = path.join(DATA_DIR, "app.db");
    for (const ext of ["", "-wal", "-shm"]) fs.rmSync(file + ext, { force: true });

    const legacy = new Database(file);
    legacy.exec(`CREATE TABLE plans (id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, company TEXT NOT NULL, goal TEXT NOT NULL DEFAULT '', version INTEGER NOT NULL DEFAULT 1, plan_json TEXT NOT NULL, charts_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)`);
    legacy.prepare("INSERT INTO plans VALUES (?, 'old', 'LegacyCo', 'g', 1, '{}', '{}', '2026-01-01', '2026-01-01')").run(UUID_A);
    legacy.close();

    const cols = (db().prepare("PRAGMA table_info(plans)").all() as { name: string }[]).map((c) => c.name);
    expect(cols).toContain("owner_id");
    expect(listPlans("anyone")).toEqual([]);
    expect(getPlan(UUID_A, "anyone")).toBeNull();
    expect(deletePlan(UUID_A, "anyone")).toBe(false);
    expect((db().prepare("SELECT COUNT(*) c FROM plans").get() as { c: number }).c).toBe(1); // kept, not destroyed
  });
});
