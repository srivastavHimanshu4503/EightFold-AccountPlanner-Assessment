/** SQLite persistence for saved account plans (the agent's own conversation state lives in the LangGraph checkpointer). */
import fs from "node:fs";
import path from "node:path";
import { DATA_DIR } from "@/lib/paths";
import Database from "better-sqlite3";
import type { AccountPlan, ChartBundle } from "@/lib/schemas";

export { DATA_DIR };

const g = globalThis as unknown as { __appDb?: Database.Database };

export function db(): Database.Database {
  if (g.__appDb) return g.__appDb;
  fs.mkdirSync(DATA_DIR, { recursive: true });
  const conn = new Database(path.join(DATA_DIR, "app.db"));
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
  `);
  g.__appDb = conn;
  return conn;
}

export interface PlanRow {
  id: string;
  threadId: string;
  company: string;
  goal: string;
  version: number;
  updatedAt: string;
}

/** Every read and write below is scoped to an owner id; a plan belonging to someone else behaves as if it does not exist. */
export function savePlan(plan: AccountPlan, charts: ChartBundle, ownerId: string, sessionId: string): void {
  if (!ownerId) throw new Error("savePlan requires an owner id.");
  const now = new Date().toISOString();
  const conn = db();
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
}

export interface PreviousPlan {
  plan: AccountPlan;
  charts: ChartBundle;
  /** "version": an earlier version of this same plan. "company": the owner's earlier plan for the same company. */
  kind: "version" | "company";
  /** When that earlier plan was last saved. */
  savedAt: string;
}

/**
 * The plan to compare `id` against: its own previous version if it has one, otherwise the owner's most recent
 * earlier plan for the same company (re-researching a company creates a new plan rather than a new version).
 */
export function getPreviousPlan(id: string, ownerId: string): PreviousPlan | null {
  const conn = db();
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
}

export function listPlans(ownerId: string, limit = 50): PlanRow[] {
  const rows = db()
    .prepare(
      `SELECT id, thread_id, company, goal, version, updated_at FROM plans
       WHERE owner_id = ? ORDER BY updated_at DESC LIMIT ?`,
    )
    .all(ownerId, limit) as { id: string; thread_id: string; company: string; goal: string; version: number; updated_at: string }[];
  return rows.map((r) => ({
    id: r.id,
    threadId: r.thread_id,
    company: r.company,
    goal: r.goal,
    version: r.version,
    updatedAt: r.updated_at,
  }));
}

export function getPlan(id: string, ownerId: string): { plan: AccountPlan; charts: ChartBundle; threadId: string } | null {
  const row = db()
    .prepare(`SELECT thread_id, plan_json, charts_json FROM plans WHERE id = ? AND owner_id = ?`)
    .get(id, ownerId) as { thread_id: string; plan_json: string; charts_json: string } | undefined;
  if (!row) return null;
  return { plan: JSON.parse(row.plan_json), charts: JSON.parse(row.charts_json), threadId: row.thread_id };
}

export function deletePlan(id: string, ownerId: string): boolean {
  return db().prepare(`DELETE FROM plans WHERE id = ? AND owner_id = ?`).run(id, ownerId).changes > 0;
}