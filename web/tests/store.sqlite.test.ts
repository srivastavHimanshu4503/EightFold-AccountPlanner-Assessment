import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import Database from "better-sqlite3";
import { describe, expect, it } from "vitest";
import { createSqliteStore, openSqlite } from "@/lib/store/sqlite";
import { UUID_A } from "./fixtures";
import { defineStoreContract } from "./store.contract";
import { defineAccountsContract } from "./accounts.contract";
import { defineWatchContract } from "./watch.contract";

const make = async () => {
  const store = createSqliteStore(openSqlite(":memory:"));
  return { store, cleanup: () => store.close() };
};
defineStoreContract("sqlite", make);
defineWatchContract("sqlite", make);
defineAccountsContract("sqlite", make);

describe("sqlite: migrating a database from before owner scoping existed", () => {
  it("adds the owner column and hides legacy rows instead of exposing them", async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), "planner-legacy-"));
    const file = path.join(dir, "app.db");

    const legacy = new Database(file);
    legacy.exec(`CREATE TABLE plans (id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, company TEXT NOT NULL, goal TEXT NOT NULL DEFAULT '', version INTEGER NOT NULL DEFAULT 1, plan_json TEXT NOT NULL, charts_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)`);
    legacy.prepare("INSERT INTO plans VALUES (?, 'old', 'LegacyCo', 'g', 1, '{}', '{}', '2026-01-01', '2026-01-01')").run(UUID_A);
    legacy.close();

    const conn = openSqlite(file);
    const store = createSqliteStore(conn);
    const cols = (conn.prepare("PRAGMA table_info(plans)").all() as { name: string }[]).map((c) => c.name);
    expect(cols).toContain("owner_id");
    expect(await store.listPlans("anyone")).toEqual([]);
    expect(await store.getPlan(UUID_A, "anyone")).toBeNull();
    expect(await store.deletePlan(UUID_A, "anyone")).toBe(false);
    expect((conn.prepare("SELECT COUNT(*) c FROM plans").get() as { c: number }).c).toBe(1); // kept, not destroyed
    await store.close();
    fs.rmSync(dir, { recursive: true, force: true });
  });
});
