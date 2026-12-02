import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import Database from "better-sqlite3";
import { afterEach, describe, expect, it } from "vitest";
import { MIGRATIONS, migrateSqlite, type Migration } from "@/lib/store/migrations";
import { createSqliteStore, openSqlite } from "@/lib/store/sqlite";

const applied = (db: Database.Database) => (db.prepare("SELECT id FROM schema_migrations ORDER BY id").all() as { id: number }[]).map((r) => r.id);
const tables = (db: Database.Database) => (db.prepare("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name").all() as { name: string }[]).map((r) => r.name);

describe("the list of migrations", () => {
  it("has ids 1, 2, 3... in order with no gaps and no repeats", () => {
    expect(MIGRATIONS.map((m) => m.id)).toEqual(MIGRATIONS.map((_, i) => i + 1));
  });

  it("every migration has a name and SQL for both databases", () => {
    for (const m of MIGRATIONS) {
      expect(m.name.length).toBeGreaterThan(5);
      expect(typeof m.sqlite).toBe("function");
      expect(m.postgres.trim().length).toBeGreaterThan(20);
    }
  });

  // A migration that has shipped has already run on real databases. Editing it changes nothing for them and
  // makes new databases differ from old ones. Change the schema with a NEW migration instead.
  it("has not edited a migration that already shipped", () => {
    const sha = (s: string) => crypto.createHash("sha256").update(s).digest("hex").slice(0, 16);
    // Postgres: the SQL text. SQLite: the schema that running the migrations up to this one produces.
    const schemaAfter = (upTo: number) => {
      const db = new Database(":memory:");
      for (const m of MIGRATIONS.filter((x) => x.id <= upTo)) m.sqlite(db);
      return sha((db.prepare("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL ORDER BY name").all() as { sql: string }[]).map((r) => r.sql).join("\n"));
    };
    const shipped: Record<number, { postgres: string; sqlite: string }> = {
      1: { postgres: "3d18c97318f307af", sqlite: "7cf90792cdfe9a20" },
      2: { postgres: "306430d154db9fc5", sqlite: "88c1343c4e60ae8c" },
      3: { postgres: "b79f450e9d336ed6", sqlite: "d8e14b6f4539665a" },
      4: { postgres: "4c3989e3e038c428", sqlite: "b5e4ae17db143653" },
      5: { postgres: "bec0eb156d66175f", sqlite: "509a1ca5df499bf3" },
    };
    for (const [id, want] of Object.entries(shipped)) {
      const m = MIGRATIONS.find((x) => x.id === Number(id))!;
      const why = `migration ${id} (${m.name}) was edited after shipping; add a new migration instead`;
      expect(sha(m.postgres), why).toBe(want.postgres);
      expect(schemaAfter(Number(id)), why).toBe(want.sqlite);
    }
  });
});

describe("migrating SQLite", () => {
  const dirs: string[] = [];
  const tmp = () => {
    const d = fs.mkdtempSync(path.join(os.tmpdir(), "planner-mig-"));
    dirs.push(d);
    return d;
  };
  afterEach(() => {
    for (const d of dirs.splice(0)) fs.rmSync(d, { recursive: true, force: true });
  });

  it("builds a fresh database and records every migration", () => {
    const db = openSqlite(":memory:");
    expect(applied(db)).toEqual(MIGRATIONS.map((m) => m.id));
    expect(tables(db)).toEqual(expect.arrayContaining(["plans", "plan_versions", "plan_watches", "users", "sessions", "schema_migrations"]));
  });

  it("does nothing the second time", () => {
    const db = openSqlite(":memory:");
    expect(migrateSqlite(db)).toEqual([]);
    expect(applied(db)).toEqual(MIGRATIONS.map((m) => m.id));
  });

  it("adopts a database made before migrations existed, keeping its plans", () => {
    const file = path.join(tmp(), "app.db");
    const old = new Database(file);
    old.exec(`CREATE TABLE plans (id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, company TEXT NOT NULL, goal TEXT NOT NULL DEFAULT '', version INTEGER NOT NULL DEFAULT 1, plan_json TEXT NOT NULL, charts_json TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL, owner_id TEXT)`);
    old.prepare("INSERT INTO plans VALUES ('p1', 't', 'KeptCo', 'g', 3, '{}', '{}', '2026-01-01', '2026-01-02', 'owner-1')").run();
    old.close();

    const db = openSqlite(file);
    expect(applied(db)).toEqual(MIGRATIONS.map((m) => m.id));
    expect((db.prepare("SELECT company, version, owner_id FROM plans WHERE id = 'p1'").get() as { company: string; version: number; owner_id: string })).toEqual({ company: "KeptCo", version: 3, owner_id: "owner-1" });
    expect(tables(db)).toEqual(expect.arrayContaining(["users", "sessions", "plan_versions", "plan_watches"]));
    db.close(); // Windows will not delete a database file that is still open
  });

  it("applies only the migrations a database is missing", () => {
    const db = new Database(":memory:");
    db.pragma("foreign_keys = ON");
    db.exec("CREATE TABLE schema_migrations (id INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)");
    // Pretend a database that already ran migration 1.
    MIGRATIONS[0].sqlite(db);
    db.prepare("INSERT INTO schema_migrations VALUES (1, 'x', 'now')").run();
    expect(migrateSqlite(db)).toEqual(MIGRATIONS.slice(1).map((m) => m.id));
    expect(applied(db)).toEqual(MIGRATIONS.map((m) => m.id));
  });

  it("rolls a failed migration back completely, records nothing, and retries it next time", () => {
    const db = openSqlite(":memory:");
    const bad: Migration = {
      id: MIGRATIONS.length + 1,
      name: "a migration that fails half way",
      sqlite: (d) => {
        d.exec("CREATE TABLE half_done (x INTEGER)");
        d.exec("SELECT * FROM table_that_does_not_exist");
      },
      postgres: "SELECT 1; SELECT 1;",
    };
    MIGRATIONS.push(bad);
    try {
      expect(() => migrateSqlite(db)).toThrow();
      expect(tables(db)).not.toContain("half_done"); // the partial work is gone
      expect(applied(db)).toEqual(MIGRATIONS.slice(0, -1).map((m) => m.id)); // and it is not recorded
      bad.sqlite = (d) => d.exec("CREATE TABLE half_done (x INTEGER)"); // fixed in a later release
      expect(migrateSqlite(db)).toEqual([bad.id]);
      expect(tables(db)).toContain("half_done");
    } finally {
      MIGRATIONS.pop();
    }
  });

  it("enforces what the schema promises: one account per email, a valid role, sessions that follow their user", () => {
    const db = openSqlite(":memory:");
    const store = createSqliteStore(db);
    void store;
    const add = (id: string, email: string, role = "member") => db.prepare("INSERT INTO users (id, email, password_hash, role, created_at, updated_at) VALUES (?, ?, 'h', ?, 'n', 'n')").run(id, email, role);
    add("u1", "a@example.com");
    expect(() => add("u2", "a@example.com")).toThrow(/UNIQUE/);
    expect(() => add("u3", "b@example.com", "root")).toThrow(/CHECK/);
    db.prepare("INSERT INTO sessions VALUES ('t1', 'u1', 'n', 'n', 'n', NULL)").run();
    expect(() => db.prepare("INSERT INTO sessions VALUES ('t2', 'ghost', 'n', 'n', 'n', NULL)").run()).toThrow(/FOREIGN KEY/);
    db.prepare("DELETE FROM users WHERE id = 'u1'").run();
    expect((db.prepare("SELECT COUNT(*) c FROM sessions").get() as { c: number }).c).toBe(0); // cascade
  });
});
