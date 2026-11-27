/**
 * Postgres plan store, for running more than one instance against shared data.
 *
 * Mirrors the SQLite store column for column. Plans are stored as TEXT (not JSONB) on purpose, so a plan reads
 * back exactly as it was written, with its keys in the same order, whichever backend is used.
 */
import type pg from "pg";
import { withSetupLock } from "@/lib/pg";
import type { AccountPlan, ChartBundle } from "@/lib/schemas";
import type { PlanRow, PlanStore, PreviousPlan } from "./types";

const SCHEMA = `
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
`;

export async function createPostgresStore(pool: pg.Pool): Promise<PlanStore> {
  await withSetupLock(pool, () => pool.query(SCHEMA));

  return {
    async savePlan(plan: AccountPlan, charts: ChartBundle, ownerId: string, sessionId: string) {
      if (!ownerId) throw new Error("savePlan requires an owner id.");
      const now = new Date().toISOString();
      const client = await pool.connect();
      try {
        await client.query("BEGIN");
        // FOR UPDATE: two instances saving the same plan at once take turns instead of both snapshotting.
        const cur = (
          await client.query<{ version: number; plan_json: string; charts_json: string }>(
            `SELECT version, plan_json, charts_json FROM plans WHERE id = $1 AND owner_id = $2 FOR UPDATE`,
            [plan.id, ownerId],
          )
        ).rows[0];
        if (cur && cur.version < plan.version) {
          await client.query(
            `INSERT INTO plan_versions (plan_id, version, owner_id, plan_json, charts_json, saved_at)
             VALUES ($1, $2, $3, $4, $5, $6)
             ON CONFLICT (plan_id, version) DO UPDATE SET
               owner_id = EXCLUDED.owner_id, plan_json = EXCLUDED.plan_json,
               charts_json = EXCLUDED.charts_json, saved_at = EXCLUDED.saved_at`,
            [plan.id, cur.version, ownerId, cur.plan_json, cur.charts_json, now],
          );
        }
        await client.query(
          `INSERT INTO plans (id, owner_id, thread_id, company, goal, version, plan_json, charts_json, created_at, updated_at)
           VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $9)
           ON CONFLICT (id) DO UPDATE SET
             company = EXCLUDED.company, goal = EXCLUDED.goal, version = EXCLUDED.version,
             plan_json = EXCLUDED.plan_json, charts_json = EXCLUDED.charts_json, updated_at = EXCLUDED.updated_at
           WHERE plans.owner_id = EXCLUDED.owner_id`,
          [plan.id, ownerId, sessionId, plan.company, plan.goal, plan.version, JSON.stringify(plan), JSON.stringify(charts), now],
        );
        await client.query("COMMIT");
      } catch (err) {
        await client.query("ROLLBACK").catch(() => undefined);
        throw err;
      } finally {
        client.release();
      }
    },

    async listPlans(ownerId: string, limit = 50): Promise<PlanRow[]> {
      const { rows } = await pool.query<{ id: string; thread_id: string; company: string; goal: string; version: number; updated_at: string }>(
        `SELECT id, thread_id, company, goal, version, updated_at FROM plans
         WHERE owner_id = $1 ORDER BY updated_at DESC LIMIT $2`,
        [ownerId, limit],
      );
      return rows.map((r) => ({ id: r.id, threadId: r.thread_id, company: r.company, goal: r.goal, version: r.version, updatedAt: r.updated_at }));
    },

    async getPlan(id: string, ownerId: string) {
      const { rows } = await pool.query<{ thread_id: string; plan_json: string; charts_json: string }>(
        `SELECT thread_id, plan_json, charts_json FROM plans WHERE id = $1 AND owner_id = $2`,
        [id, ownerId],
      );
      const row = rows[0];
      if (!row) return null;
      return { plan: JSON.parse(row.plan_json), charts: JSON.parse(row.charts_json), threadId: row.thread_id };
    },

    async deletePlan(id: string, ownerId: string) {
      const res = await pool.query(`DELETE FROM plans WHERE id = $1 AND owner_id = $2`, [id, ownerId]);
      return (res.rowCount ?? 0) > 0;
    },

    async getPreviousPlan(id: string, ownerId: string): Promise<PreviousPlan | null> {
      const cur = (
        await pool.query<{ version: number; company: string; created_at: string }>(
          `SELECT version, company, created_at FROM plans WHERE id = $1 AND owner_id = $2`,
          [id, ownerId],
        )
      ).rows[0];
      if (!cur) return null;

      const v = (
        await pool.query<{ plan_json: string; charts_json: string; saved_at: string }>(
          `SELECT plan_json, charts_json, saved_at FROM plan_versions
           WHERE plan_id = $1 AND owner_id = $2 AND version < $3 ORDER BY version DESC LIMIT 1`,
          [id, ownerId, cur.version],
        )
      ).rows[0];
      if (v) return { plan: JSON.parse(v.plan_json), charts: JSON.parse(v.charts_json), kind: "version", savedAt: v.saved_at };

      const earlier = (
        await pool.query<{ plan_json: string; charts_json: string; updated_at: string }>(
          `SELECT plan_json, charts_json, updated_at FROM plans
           WHERE owner_id = $1 AND id <> $2 AND lower(trim(company)) = lower(trim($3)) AND created_at < $4
           ORDER BY created_at DESC LIMIT 1`,
          [ownerId, id, cur.company, cur.created_at],
        )
      ).rows[0];
      if (earlier) {
        return { plan: JSON.parse(earlier.plan_json), charts: JSON.parse(earlier.charts_json), kind: "company", savedAt: earlier.updated_at };
      }
      return null;
    },

    async close() {
      await pool.end();
    },
  };
}
