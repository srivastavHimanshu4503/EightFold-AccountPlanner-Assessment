/**
 * Postgres plan store, for running more than one instance against shared data.
 *
 * Mirrors the SQLite store column for column. Plans are stored as TEXT (not JSONB) on purpose, so a plan reads
 * back exactly as it was written, with its keys in the same order, whichever backend is used.
 */
import type pg from "pg";
import { withSetupLock } from "@/lib/pg";
import type { AccountPlan, ChartBundle } from "@/lib/schemas";
import { MAX_WATCHES, WATCH_LEASE_MS, type DueWatch, type PlanRow, type PlanStore, type PreviousPlan, type SetWatchResult, type Watch } from "./types";
import { addHours, shortError, toWatch, type WatchRow } from "./watch";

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
      const { rows } = await pool.query<{
        id: string; thread_id: string; company: string; goal: string; version: number; updated_at: string;
        every_hours: number | null; last_run_at: string | null; last_status: string | null; last_changes: number | null;
      }>(
        `SELECT p.id, p.thread_id, p.company, p.goal, p.version, p.updated_at,
                w.every_hours, w.last_run_at, w.last_status, w.last_changes
         FROM plans p LEFT JOIN plan_watches w ON w.plan_id = p.id
         WHERE p.owner_id = $1 ORDER BY p.updated_at DESC LIMIT $2`,
        [ownerId, limit],
      );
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

    async setWatch(planId: string, ownerId: string, everyHours: number | null): Promise<SetWatchResult> {
      const client = await pool.connect();
      try {
        await client.query("BEGIN");
        // Serialises one owner's changes, so two requests cannot both pass the limit check.
        await client.query(`SELECT pg_advisory_xact_lock(hashtext($1))`, [`watch:${ownerId}`]);
        const plan = await client.query(`SELECT 1 FROM plans WHERE id = $1 AND owner_id = $2`, [planId, ownerId]);
        let result: SetWatchResult;
        if (plan.rowCount === 0) {
          result = { ok: false, reason: "not_found" };
        } else if (everyHours === null) {
          await client.query(`DELETE FROM plan_watches WHERE plan_id = $1 AND owner_id = $2`, [planId, ownerId]);
          result = { ok: true, watch: null };
        } else {
          const others = await client.query<{ c: string }>(`SELECT COUNT(*) AS c FROM plan_watches WHERE owner_id = $1 AND plan_id <> $2`, [ownerId, planId]);
          if (Number(others.rows[0].c) >= MAX_WATCHES) {
            result = { ok: false, reason: "limit" };
          } else {
            const { rows } = await client.query<WatchRow>(
              `INSERT INTO plan_watches (plan_id, owner_id, every_hours, next_run_at) VALUES ($1, $2, $3, $4)
               ON CONFLICT (plan_id) DO UPDATE SET every_hours = EXCLUDED.every_hours, next_run_at = EXCLUDED.next_run_at
               RETURNING *`,
              [planId, ownerId, everyHours, addHours(new Date(), everyHours)],
            );
            result = { ok: true, watch: toWatch(rows[0]) };
          }
        }
        await client.query("COMMIT");
        return result;
      } catch (err) {
        await client.query("ROLLBACK").catch(() => undefined);
        throw err;
      } finally {
        client.release();
      }
    },

    async getWatch(planId: string, ownerId: string): Promise<Watch | null> {
      const { rows } = await pool.query<WatchRow>(`SELECT * FROM plan_watches WHERE plan_id = $1 AND owner_id = $2`, [planId, ownerId]);
      return rows[0] ? toWatch(rows[0]) : null;
    },

    async claimDueWatches(now: Date, limit: number, leaseMs = WATCH_LEASE_MS): Promise<DueWatch[]> {
      // SKIP LOCKED: schedulers on several instances never wait for, or pick, the same plan.
      const { rows } = await pool.query<{ plan_id: string; owner_id: string; every_hours: number; thread_id: string; company: string; goal: string }>(
        `WITH due AS (
           SELECT w.plan_id FROM plan_watches w
           JOIN plans p ON p.id = w.plan_id AND p.owner_id = w.owner_id
           WHERE w.next_run_at <= $1 ORDER BY w.next_run_at LIMIT $2
           FOR UPDATE OF w SKIP LOCKED
         )
         UPDATE plan_watches w SET next_run_at = $3
         FROM due, plans p
         WHERE w.plan_id = due.plan_id AND p.id = w.plan_id
         RETURNING w.plan_id, w.owner_id, w.every_hours, p.thread_id, p.company, p.goal`,
        [now.toISOString(), limit, new Date(now.getTime() + leaseMs).toISOString()],
      );
      return rows.map((r) => ({ planId: r.plan_id, ownerId: r.owner_id, threadId: r.thread_id, company: r.company, goal: r.goal, everyHours: r.every_hours }));
    },

    async finishWatch(planId: string, result: { ok: boolean; error?: string; changes?: number }, now: Date) {
      await pool.query(
        `UPDATE plan_watches SET last_run_at = $2::text, last_status = $3, last_error = $4,
           last_changes = CASE WHEN $5::boolean THEN $6::integer ELSE last_changes END,
           next_run_at = to_char((($2::text)::timestamptz + every_hours * interval '1 hour') AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"')
         WHERE plan_id = $1`,
        [planId, now.toISOString(), result.ok ? "ok" : "failed", result.ok ? null : shortError(result.error), result.ok, result.changes ?? null],
      );
    },

    async close() {
      await pool.end();
    },
  };
}
