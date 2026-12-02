/**
 * Versioned schema migrations for both databases.
 *
 * Each migration has an id and runs once, in order, inside a transaction; applied ids are recorded in
 * `schema_migrations`. Add new schema changes as a NEW entry at the end. Never edit one that has shipped.
 *
 * Migration 1 is the schema as it was before migrations existed. It only uses IF NOT EXISTS, so a database
 * created by an earlier version adopts it without losing anything.
 */
import type Database from "better-sqlite3";
import type pg from "pg";
import { withSetupLock } from "@/lib/pg";

export interface Migration {
  id: number;
  name: string;
  sqlite: (db: Database.Database) => void;
  postgres: string;
}

export const MIGRATIONS: Migration[] = [
  {
    id: 1,
    name: "plans, plan history and re-research schedules",
    sqlite: (db) => {
      db.exec(`
        CREATE TABLE IF NOT EXISTS plans (
          id          TEXT PRIMARY KEY,
          thread_id   TEXT NOT NULL,
          company     TEXT NOT NULL,
          goal        TEXT NOT NULL DEFAULT '',
          version     INTEGER NOT NULL DEFAULT 1,
          plan_json   TEXT NOT NULL,
          charts_json TEXT NOT NULL,
          created_at  TEXT NOT NULL,
          updated_at  TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS plans_updated ON plans (updated_at DESC);
        CREATE INDEX IF NOT EXISTS plans_thread ON plans (thread_id);
      `);
      // Databases created before per-owner scoping have no owner column. Those legacy rows get a NULL
      // owner, which matches no visitor, so they are hidden rather than exposed to everyone.
      const cols = db.prepare("PRAGMA table_info(plans)").all() as { name: string }[];
      if (!cols.some((c) => c.name === "owner_id")) db.exec("ALTER TABLE plans ADD COLUMN owner_id TEXT");
      db.exec(`
        CREATE INDEX IF NOT EXISTS plans_owner ON plans (owner_id, updated_at DESC);
        CREATE TABLE IF NOT EXISTS plan_versions (
          plan_id     TEXT NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
          version     INTEGER NOT NULL,
          owner_id    TEXT NOT NULL,
          plan_json   TEXT NOT NULL,
          charts_json TEXT NOT NULL,
          saved_at    TEXT NOT NULL,
          PRIMARY KEY (plan_id, version)
        );
        CREATE TABLE IF NOT EXISTS plan_watches (
          plan_id      TEXT PRIMARY KEY REFERENCES plans(id) ON DELETE CASCADE,
          owner_id     TEXT NOT NULL,
          every_hours  INTEGER NOT NULL,
          next_run_at  TEXT NOT NULL,
          last_run_at  TEXT,
          last_status  TEXT,
          last_error   TEXT,
          last_changes INTEGER
        );
        CREATE INDEX IF NOT EXISTS plan_watches_due ON plan_watches (next_run_at);
        CREATE INDEX IF NOT EXISTS plan_watches_owner ON plan_watches (owner_id);
      `);
    },
    postgres: `
      CREATE TABLE IF NOT EXISTS plans (
        id          TEXT PRIMARY KEY,
        owner_id    TEXT NOT NULL,
        thread_id   TEXT NOT NULL,
        company     TEXT NOT NULL,
        goal        TEXT NOT NULL DEFAULT '',
        version     INTEGER NOT NULL DEFAULT 1,
        plan_json   TEXT NOT NULL,
        charts_json TEXT NOT NULL,
        created_at  TEXT NOT NULL,
        updated_at  TEXT NOT NULL
      );
      CREATE INDEX IF NOT EXISTS plans_owner ON plans (owner_id, updated_at DESC);
      CREATE INDEX IF NOT EXISTS plans_owner_company ON plans (owner_id, (lower(trim(company))));
      CREATE TABLE IF NOT EXISTS plan_versions (
        plan_id     TEXT NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
        version     INTEGER NOT NULL,
        owner_id    TEXT NOT NULL,
        plan_json   TEXT NOT NULL,
        charts_json TEXT NOT NULL,
        saved_at    TEXT NOT NULL,
        PRIMARY KEY (plan_id, version)
      );
      CREATE TABLE IF NOT EXISTS plan_watches (
        plan_id      TEXT PRIMARY KEY REFERENCES plans(id) ON DELETE CASCADE,
        owner_id     TEXT NOT NULL,
        every_hours  INTEGER NOT NULL,
        next_run_at  TEXT NOT NULL,
        last_run_at  TEXT,
        last_status  TEXT,
        last_error   TEXT,
        last_changes INTEGER
      );
      CREATE INDEX IF NOT EXISTS plan_watches_due ON plan_watches (next_run_at);
      CREATE INDEX IF NOT EXISTS plan_watches_owner ON plan_watches (owner_id);
    `,
  },
  {
    id: 2,
    name: "user accounts and sessions",
    // Timestamps are ISO-8601 text in both databases, so they compare the same way everywhere.
    // `disabled` is 0/1 in both. Emails are stored lowercased; the unique index enforces one account per address.
    sqlite: (db) => {
      db.exec(`
        CREATE TABLE users (
          id            TEXT PRIMARY KEY,
          email         TEXT NOT NULL,
          password_hash TEXT NOT NULL,
          role          TEXT NOT NULL DEFAULT 'member' CHECK (role IN ('admin', 'member')),
          disabled      INTEGER NOT NULL DEFAULT 0,
          failed_logins INTEGER NOT NULL DEFAULT 0,
          locked_until  TEXT,
          created_at    TEXT NOT NULL,
          updated_at    TEXT NOT NULL,
          last_login_at TEXT
        );
        CREATE UNIQUE INDEX users_email ON users (email);
        CREATE TABLE sessions (
          token_hash   TEXT PRIMARY KEY,
          user_id      TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
          created_at   TEXT NOT NULL,
          expires_at   TEXT NOT NULL,
          last_seen_at TEXT NOT NULL,
          user_agent   TEXT
        );
        CREATE INDEX sessions_user ON sessions (user_id);
        CREATE INDEX sessions_expires ON sessions (expires_at);
      `);
    },
    postgres: `
      CREATE TABLE users (
        id            TEXT PRIMARY KEY,
        email         TEXT NOT NULL,
        password_hash TEXT NOT NULL,
        role          TEXT NOT NULL DEFAULT 'member' CHECK (role IN ('admin', 'member')),
        disabled      INTEGER NOT NULL DEFAULT 0,
        failed_logins INTEGER NOT NULL DEFAULT 0,
        locked_until  TEXT,
        created_at    TEXT NOT NULL,
        updated_at    TEXT NOT NULL,
        last_login_at TEXT
      );
      CREATE UNIQUE INDEX users_email ON users (email);
      CREATE TABLE sessions (
        token_hash   TEXT PRIMARY KEY,
        user_id      TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        created_at   TEXT NOT NULL,
        expires_at   TEXT NOT NULL,
        last_seen_at TEXT NOT NULL,
        user_agent   TEXT
      );
      CREATE INDEX sessions_user ON sessions (user_id);
      CREATE INDEX sessions_expires ON sessions (expires_at);
    `,
  },
  {
    id: 3,
    name: "seller profiles",
    // One profile per owner (a guest id or an account id, like plans). Stored as JSON text, validated on the way in.
    sqlite: (db) => {
      db.exec(`
        CREATE TABLE seller_profiles (
          owner_id     TEXT PRIMARY KEY,
          profile_json TEXT NOT NULL,
          updated_at   TEXT NOT NULL
        );
      `);
    },
    postgres: `
      CREATE TABLE seller_profiles (
        owner_id     TEXT PRIMARY KEY,
        profile_json TEXT NOT NULL,
        updated_at   TEXT NOT NULL
      );
    `,
  },
  {
    id: 4,
    name: "read-only share links",
    // One link per plan. The token is the whole credential (256 random bits), so it is the key. Removed with its plan.
    sqlite: (db) => {
      db.exec(`
        CREATE TABLE plan_shares (
          token      TEXT PRIMARY KEY,
          plan_id    TEXT NOT NULL UNIQUE REFERENCES plans(id) ON DELETE CASCADE,
          owner_id   TEXT NOT NULL,
          created_at TEXT NOT NULL,
          expires_at TEXT NOT NULL
        );
      `);
    },
    postgres: `
      CREATE TABLE plan_shares (
        token      TEXT PRIMARY KEY,
        plan_id    TEXT NOT NULL UNIQUE REFERENCES plans(id) ON DELETE CASCADE,
        owner_id   TEXT NOT NULL,
        created_at TEXT NOT NULL,
        expires_at TEXT NOT NULL
      );
    `,
  },
  {
    id: 5,
    name: "email alerts on scheduled re-research",
    // Off for every existing schedule: nobody gets email they did not ask for.
    sqlite: (db) => {
      db.exec(`
        ALTER TABLE plan_watches ADD COLUMN notify_email INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE plan_watches ADD COLUMN last_notified_at TEXT;
        ALTER TABLE plan_watches ADD COLUMN last_notify_error TEXT;
      `);
    },
    postgres: `
      ALTER TABLE plan_watches ADD COLUMN notify_email INTEGER NOT NULL DEFAULT 0;
      ALTER TABLE plan_watches ADD COLUMN last_notified_at TEXT;
      ALTER TABLE plan_watches ADD COLUMN last_notify_error TEXT;
    `,
  },
];

/** Runs every migration that has not run yet. Safe to call on every start. */
export function migrateSqlite(db: Database.Database): number[] {
  db.exec("CREATE TABLE IF NOT EXISTS schema_migrations (id INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)");
  const done = new Set((db.prepare("SELECT id FROM schema_migrations").all() as { id: number }[]).map((r) => r.id));
  const ran: number[] = [];
  for (const m of MIGRATIONS) {
    if (done.has(m.id)) continue;
    db.transaction(() => {
      m.sqlite(db);
      db.prepare("INSERT INTO schema_migrations (id, name, applied_at) VALUES (?, ?, ?)").run(m.id, m.name, new Date().toISOString());
    })();
    ran.push(m.id);
  }
  return ran;
}

/**
 * Same for Postgres. Held under an advisory lock, so several instances starting together apply each migration once,
 * and the others wait and then find nothing to do.
 */
export async function migratePostgres(pool: pg.Pool): Promise<number[]> {
  return withSetupLock(pool, async () => {
    await pool.query("CREATE TABLE IF NOT EXISTS schema_migrations (id INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at TEXT NOT NULL)");
    const done = new Set((await pool.query<{ id: number }>("SELECT id FROM schema_migrations")).rows.map((r) => r.id));
    const ran: number[] = [];
    for (const m of MIGRATIONS) {
      if (done.has(m.id)) continue;
      const client = await pool.connect();
      try {
        await client.query("BEGIN");
        await client.query(m.postgres);
        await client.query("INSERT INTO schema_migrations (id, name, applied_at) VALUES ($1, $2, $3)", [m.id, m.name, new Date().toISOString()]);
        await client.query("COMMIT");
        ran.push(m.id);
      } catch (err) {
        await client.query("ROLLBACK").catch(() => undefined);
        throw new Error(`Migration ${m.id} (${m.name}) failed: ${err instanceof Error ? err.message : String(err)}`);
      } finally {
        client.release();
      }
    }
    return ran;
  });
}
