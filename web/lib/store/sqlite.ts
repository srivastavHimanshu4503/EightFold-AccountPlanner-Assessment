/** SQLite plan store (the default): one file, no server, one instance per file. */
import fs from "node:fs";
import path from "node:path";
import Database from "better-sqlite3";
import type { AccountPlan, ChartBundle } from "@/lib/schemas";
import { MAX_WATCHES, WATCH_LEASE_MS, type DueWatch, type PlanRow, type PlanStore, type PreviousPlan, type SetWatchResult, type Watch } from "./types";
import { addHours, shortError, toWatch, type WatchRow } from "./watch";

/** Opens (and migrates) a plan database. Pass ":memory:" for a throwaway one. */
export function openSqlite(file: string): Database.Database {
  if (file !== ":memory:") fs.mkdirSync(path.dirname(file), { recursive: true });
  const conn = new Database(file);
  conn.pragma("journal_mode = WAL");
  conn.exec(`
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
  const cols = conn.prepare("PRAGMA table_info(plans)").all() as { name: string }[];
  if (!cols.some((c) => c.name === "owner_id")) conn.exec("ALTER TABLE plans ADD COLUMN owner_id TEXT");
  conn.exec("CREATE INDEX IF NOT EXISTS plans_owner ON plans (owner_id, updated_at DESC)");
  // Earlier versions of a plan. A section update overwrites the plans row, so the row it replaces is kept here.
  // Deleting a plan removes its history (ON DELETE CASCADE needs foreign keys switched on for this connection).
  conn.pragma("foreign_keys = ON");
  conn.exec(`
    CREATE TABLE IF NOT EXISTS plan_versions (
      plan_id     TEXT NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
      version     INTEGER NOT NULL,
      owner_id    TEXT NOT NULL,
      plan_json   TEXT NOT NULL,
      charts_json TEXT NOT NULL,
      saved_at    TEXT NOT NULL,
      PRIMARY KEY (plan_id, version)
    );
    -- Plans that are re-researched on a schedule. Removed together with the plan.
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
  return conn;
}

export function createSqliteStore(conn: Database.Database): PlanStore {
  return {
    async savePlan(plan: AccountPlan, charts: ChartBundle, ownerId: string, sessionId: string) {
      if (!ownerId) throw new Error("savePlan requires an owner id.");
      const now = new Date().toISOString();
      conn.transaction(() => {
        // Keep the version that is about to be replaced, so "what changed" can compare against it.
        const current = conn
          .prepare(`SELECT version, plan_json, charts_json FROM plans WHERE id = ? AND owner_id = ?`)
          .get(plan.id, ownerId) as { version: number; plan_json: string; charts_json: string } | undefined;
        if (current && current.version < plan.version) {
          conn
            .prepare(
              `INSERT OR REPLACE INTO plan_versions (plan_id, version, owner_id, plan_json, charts_json, saved_at)
               VALUES (?, ?, ?, ?, ?, ?)`,
            )
            .run(plan.id, current.version, ownerId, current.plan_json, current.charts_json, now);
        }
        conn
          .prepare(
            `INSERT INTO plans (id, owner_id, thread_id, company, goal, version, plan_json, charts_json, created_at, updated_at)
             VALUES (@id, @owner, @sessionId, @company, @goal, @version, @plan, @charts, @now, @now)
             ON CONFLICT(id) DO UPDATE SET
               company=@company, goal=@goal, version=@version,
               plan_json=@plan, charts_json=@charts, updated_at=@now
             WHERE plans.owner_id = excluded.owner_id`,
          )
          .run({
            id: plan.id,
            owner: ownerId,
            sessionId,
            company: plan.company,
            goal: plan.goal,
            version: plan.version,
            plan: JSON.stringify(plan),
            charts: JSON.stringify(charts),
            now,
          });
      })();
    },

    async listPlans(ownerId: string, limit = 50): Promise<PlanRow[]> {
      const rows = conn
        .prepare(
          `SELECT p.id, p.thread_id, p.company, p.goal, p.version, p.updated_at,
                  w.every_hours, w.last_run_at, w.last_status, w.last_changes
           FROM plans p LEFT JOIN plan_watches w ON w.plan_id = p.id
           WHERE p.owner_id = ? ORDER BY p.updated_at DESC LIMIT ?`,
        )
        .all(ownerId, limit) as {
          id: string; thread_id: string; company: string; goal: string; version: number; updated_at: string;
          every_hours: number | null; last_run_at: string | null; last_status: string | null; last_changes: number | null;
        }[];
      return rows.map((r) => ({
        id: r.id,
        threadId: r.thread_id,
        company: r.company,
        goal: r.goal,
        version: r.version,
        updatedAt: r.updated_at,
        ...(r.every_hours !== null
          ? {
              watch: {
                everyHours: r.every_hours,
                ...(r.last_run_at ? { lastRunAt: r.last_run_at } : {}),
                ...(r.last_status === "ok" || r.last_status === "failed" ? { lastStatus: r.last_status } : {}),
                ...(r.last_changes !== null ? { lastChanges: r.last_changes } : {}),
              },
            }
          : {}),
      })) as PlanRow[];
    },

    async getPlan(id: string, ownerId: string) {
      const row = conn
        .prepare(`SELECT thread_id, plan_json, charts_json FROM plans WHERE id = ? AND owner_id = ?`)
        .get(id, ownerId) as { thread_id: string; plan_json: string; charts_json: string } | undefined;
      if (!row) return null;
      return { plan: JSON.parse(row.plan_json), charts: JSON.parse(row.charts_json), threadId: row.thread_id };
    },

    async deletePlan(id: string, ownerId: string) {
      return conn.prepare(`DELETE FROM plans WHERE id = ? AND owner_id = ?`).run(id, ownerId).changes > 0;
    },

    async getPreviousPlan(id: string, ownerId: string): Promise<PreviousPlan | null> {
      const cur = conn
        .prepare(`SELECT version, company, created_at FROM plans WHERE id = ? AND owner_id = ?`)
        .get(id, ownerId) as { version: number; company: string; created_at: string } | undefined;
      if (!cur) return null;

      const v = conn
        .prepare(
          `SELECT plan_json, charts_json, saved_at FROM plan_versions
           WHERE plan_id = ? AND owner_id = ? AND version < ? ORDER BY version DESC LIMIT 1`,
        )
        .get(id, ownerId, cur.version) as { plan_json: string; charts_json: string; saved_at: string } | undefined;
      if (v) return { plan: JSON.parse(v.plan_json), charts: JSON.parse(v.charts_json), kind: "version", savedAt: v.saved_at };

      const earlier = conn
        .prepare(
          `SELECT plan_json, charts_json, updated_at FROM plans
           WHERE owner_id = ? AND id <> ? AND lower(trim(company)) = lower(trim(?)) AND created_at < ?
           ORDER BY created_at DESC LIMIT 1`,
        )
        .get(ownerId, id, cur.company, cur.created_at) as { plan_json: string; charts_json: string; updated_at: string } | undefined;
      if (earlier) {
        return { plan: JSON.parse(earlier.plan_json), charts: JSON.parse(earlier.charts_json), kind: "company", savedAt: earlier.updated_at };
      }
      return null;
    },

    async setWatch(planId: string, ownerId: string, everyHours: number | null): Promise<SetWatchResult> {
      return conn.transaction((): SetWatchResult => {
        const plan = conn.prepare(`SELECT 1 FROM plans WHERE id = ? AND owner_id = ?`).get(planId, ownerId);
        if (!plan) return { ok: false, reason: "not_found" };
        if (everyHours === null) {
          conn.prepare(`DELETE FROM plan_watches WHERE plan_id = ? AND owner_id = ?`).run(planId, ownerId);
          return { ok: true, watch: null };
        }
        const others = conn.prepare(`SELECT COUNT(*) c FROM plan_watches WHERE owner_id = ? AND plan_id <> ?`).get(ownerId, planId) as { c: number };
        if (others.c >= MAX_WATCHES) return { ok: false, reason: "limit" };
        conn
          .prepare(
            `INSERT INTO plan_watches (plan_id, owner_id, every_hours, next_run_at) VALUES (?, ?, ?, ?)
             ON CONFLICT(plan_id) DO UPDATE SET every_hours = excluded.every_hours, next_run_at = excluded.next_run_at`,
          )
          .run(planId, ownerId, everyHours, addHours(new Date(), everyHours));
        const row = conn.prepare(`SELECT * FROM plan_watches WHERE plan_id = ?`).get(planId) as WatchRow;
        return { ok: true, watch: toWatch(row) };
      })();
    },

    async getWatch(planId: string, ownerId: string): Promise<Watch | null> {
      const row = conn.prepare(`SELECT * FROM plan_watches WHERE plan_id = ? AND owner_id = ?`).get(planId, ownerId) as WatchRow | undefined;
      return row ? toWatch(row) : null;
    },

    async claimDueWatches(now: Date, limit: number, leaseMs = WATCH_LEASE_MS): Promise<DueWatch[]> {
      return conn.transaction(() => {
        const rows = conn
          .prepare(
            `SELECT w.plan_id, w.owner_id, w.every_hours, p.thread_id, p.company, p.goal
             FROM plan_watches w JOIN plans p ON p.id = w.plan_id AND p.owner_id = w.owner_id
             WHERE w.next_run_at <= ? ORDER BY w.next_run_at LIMIT ?`,
          )
          .all(now.toISOString(), limit) as { plan_id: string; owner_id: string; every_hours: number; thread_id: string; company: string; goal: string }[];
        const lease = new Date(now.getTime() + leaseMs).toISOString();
        const push = conn.prepare(`UPDATE plan_watches SET next_run_at = ? WHERE plan_id = ?`);
        for (const r of rows) push.run(lease, r.plan_id);
        return rows.map((r) => ({ planId: r.plan_id, ownerId: r.owner_id, threadId: r.thread_id, company: r.company, goal: r.goal, everyHours: r.every_hours }));
      })();
    },

    async finishWatch(planId: string, result: { ok: boolean; error?: string; changes?: number }, now: Date) {
      const row = conn.prepare(`SELECT every_hours FROM plan_watches WHERE plan_id = ?`).get(planId) as { every_hours: number } | undefined;
      if (!row) return; // the plan was deleted or unwatched while the refresh ran
      conn
        .prepare(
          `UPDATE plan_watches SET last_run_at = ?, last_status = ?, last_error = ?,
             last_changes = CASE WHEN ? THEN ? ELSE last_changes END, next_run_at = ?
           WHERE plan_id = ?`,
        )
        .run(now.toISOString(), result.ok ? "ok" : "failed", result.ok ? null : shortError(result.error), result.ok ? 1 : 0, result.changes ?? null, addHours(now, row.every_hours), planId);
    },

    async close() {
      conn.close();
    },
  };
}
