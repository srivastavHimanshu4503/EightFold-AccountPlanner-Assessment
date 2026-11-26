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
  db()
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