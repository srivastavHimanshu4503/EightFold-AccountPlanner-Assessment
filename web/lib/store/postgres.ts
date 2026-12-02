/**
 * Postgres plan store, for running more than one instance against shared data.
 *
 * Mirrors the SQLite store column for column. Plans are stored as TEXT (not JSONB) on purpose, so a plan reads
 * back exactly as it was written, with its keys in the same order, whichever backend is used.
 */
import type pg from "pg";
import type { AccountPlan, ChartBundle } from "@/lib/schemas";
import { MAX_WATCHES, SCHEDULE_SLACK_HOURS, SHARE_TTL_MS, WATCH_LEASE_MS, type AdminChange, type CreateUserResult, type DueWatch, type PlanRow, type PlanStore, type PreviousPlan, type Role, type SessionInfo, type SetWatchResult, type User, type UserRecord, type Watch } from "./types";
import { nextRunAt, shortError, toWatch, type WatchRow } from "./watch";
import { addMs, nextFailureState, toRecord, toShare, toUser, type ShareRow, type UserRow } from "./accounts";
import { migratePostgres } from "./migrations";

export async function createPostgresStore(pool: pg.Pool): Promise<PlanStore> {
  await migratePostgres(pool);

  /**
   * Runs `apply` for one user inside a transaction that first locks every enabled administrator (always in id order, so
   * two of these cannot deadlock). If `removesAdmin` and the target is the last enabled administrator, nothing is changed.
   */
  async function changeAdmin(id: string, removesAdmin: boolean, apply: (client: pg.PoolClient) => Promise<void>): Promise<AdminChange> {
    const client = await pool.connect();
    try {
      await client.query("BEGIN");
      const admins = (await client.query<{ id: string }>(`SELECT id FROM users WHERE role = 'admin' AND disabled = 0 ORDER BY id FOR UPDATE`)).rows.map((r) => r.id);
      const target = (await client.query<{ role: string; disabled: number }>(`SELECT role, disabled FROM users WHERE id = $1 FOR UPDATE`, [id])).rows[0];
      if (!target) {
        await client.query("COMMIT");
        return "not_found";
      }
      const isActiveAdmin = target.role === "admin" && target.disabled === 0;
      if (removesAdmin && isActiveAdmin && admins.filter((a) => a !== id).length === 0) {
        await client.query("COMMIT");
        return "last_admin";
      }
      await apply(client);
      await client.query("COMMIT");
      return "ok";
    } catch (err) {
      await client.query("ROLLBACK").catch(() => undefined);
      throw err;
    } finally {
      client.release();
    }
  }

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
              [planId, ownerId, everyHours, nextRunAt(new Date(), everyHours)],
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
      const { rows } = await pool.query<{ plan_id: string; owner_id: string; every_hours: number; notify_email: number; thread_id: string; company: string; goal: string }>(
        `WITH due AS (
           SELECT w.plan_id FROM plan_watches w
           JOIN plans p ON p.id = w.plan_id AND p.owner_id = w.owner_id
           WHERE w.next_run_at <= $1 ORDER BY w.next_run_at LIMIT $2
           FOR UPDATE OF w SKIP LOCKED
         )
         UPDATE plan_watches w SET next_run_at = $3
         FROM due, plans p
         WHERE w.plan_id = due.plan_id AND p.id = w.plan_id
         RETURNING w.plan_id, w.owner_id, w.every_hours, w.notify_email, p.thread_id, p.company, p.goal`,
        [now.toISOString(), limit, new Date(now.getTime() + leaseMs).toISOString()],
      );
      return rows.map((r) => ({ planId: r.plan_id, ownerId: r.owner_id, threadId: r.thread_id, company: r.company, goal: r.goal, everyHours: r.every_hours, notify: r.notify_email === 1 }));
    },

    async setWatchNotify(planId: string, ownerId: string, notify: boolean): Promise<Watch | null> {
      const { rows } = await pool.query<WatchRow>(`UPDATE plan_watches SET notify_email = $3 WHERE plan_id = $1 AND owner_id = $2 RETURNING *`, [planId, ownerId, notify ? 1 : 0]);
      return rows[0] ? toWatch(rows[0]) : null;
    },

    async finishNotification(planId: string, result: { ok: boolean; error?: string }, now: Date) {
      await pool.query(
        `UPDATE plan_watches SET last_notified_at = CASE WHEN $2::boolean THEN $3::text ELSE last_notified_at END, last_notify_error = $4 WHERE plan_id = $1`,
        [planId, result.ok, now.toISOString(), result.ok ? null : shortError(result.error)],
      );
    },

    async finishWatch(planId: string, result: { ok: boolean; error?: string; changes?: number }, now: Date) {
      await pool.query(
        `UPDATE plan_watches SET last_run_at = $2::text, last_status = $3, last_error = $4,
           last_changes = CASE WHEN $5::boolean THEN $6::integer ELSE last_changes END,
           next_run_at = to_char((($2::text)::timestamptz + (every_hours - $7::integer) * interval '1 hour') AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS.MS"Z"')
         WHERE plan_id = $1`,
        [planId, now.toISOString(), result.ok ? "ok" : "failed", result.ok ? null : shortError(result.error), result.ok, result.changes ?? null, SCHEDULE_SLACK_HOURS],
      );
    },

    // ── accounts and sessions ───────────────────────────────────────────────

    async createUser({ id, email, passwordHash, role }: { id: string; email: string; passwordHash: string; role: Role }): Promise<CreateUserResult> {
      const now = new Date().toISOString();
      try {
        const { rows } = await pool.query<UserRow>(
          `INSERT INTO users (id, email, password_hash, role, created_at, updated_at) VALUES ($1, $2, $3, $4, $5, $5) RETURNING *`,
          [id, email, passwordHash, role, now],
        );
        return { ok: true, user: toUser(rows[0]) };
      } catch (err) {
        const e = err as { code?: string; constraint?: string };
        if (e.code === "23505") return { ok: false, reason: e.constraint === "users_email" ? "email_taken" : "id_taken" };
        throw err;
      }
    },

    async findUserByEmail(email: string): Promise<UserRecord | null> {
      const { rows } = await pool.query<UserRow>(`SELECT * FROM users WHERE email = $1`, [email]);
      return rows[0] ? toRecord(rows[0]) : null;
    },

    async getUser(id: string): Promise<User | null> {
      const { rows } = await pool.query<UserRow>(`SELECT * FROM users WHERE id = $1`, [id]);
      return rows[0] ? toUser(rows[0]) : null;
    },

    async listUsers(limit = 200): Promise<User[]> {
      const { rows } = await pool.query<UserRow>(`SELECT * FROM users ORDER BY created_at, email LIMIT $1`, [limit]);
      return rows.map(toUser);
    },

    async countActiveAdmins(): Promise<number> {
      const { rows } = await pool.query<{ c: string }>(`SELECT COUNT(*) AS c FROM users WHERE role = 'admin' AND disabled = 0`);
      return Number(rows[0].c);
    },

    async setRole(id: string, role: Role): Promise<AdminChange> {
      return changeAdmin(id, role === "member", async (client) => {
        await client.query(`UPDATE users SET role = $2, updated_at = $3 WHERE id = $1`, [id, role, new Date().toISOString()]);
      });
    },

    async setDisabled(id: string, disabled: boolean): Promise<AdminChange> {
      return changeAdmin(id, disabled, async (client) => {
        await client.query(`UPDATE users SET disabled = $2, updated_at = $3 WHERE id = $1`, [id, disabled ? 1 : 0, new Date().toISOString()]);
        if (disabled) await client.query(`DELETE FROM sessions WHERE user_id = $1`, [id]);
      });
    },

    async setPassword(id: string, passwordHash: string, keepTokenHash?: string): Promise<boolean> {
      const client = await pool.connect();
      try {
        await client.query("BEGIN");
        const res = await client.query(`UPDATE users SET password_hash = $2, failed_logins = 0, locked_until = NULL, updated_at = $3 WHERE id = $1`, [id, passwordHash, new Date().toISOString()]);
        const changed = (res.rowCount ?? 0) > 0;
        if (changed) await client.query(`DELETE FROM sessions WHERE user_id = $1 AND token_hash <> $2`, [id, keepTokenHash ?? ""]);
        await client.query("COMMIT");
        return changed;
      } catch (err) {
        await client.query("ROLLBACK").catch(() => undefined);
        throw err;
      } finally {
        client.release();
      }
    },

    async recordLoginFailure(id: string, now: Date, policy: { maxFailures: number; lockMs: number }) {
      const client = await pool.connect();
      try {
        await client.query("BEGIN");
        // The row lock makes concurrent wrong guesses count one after another, so none is lost.
        const { rows } = await client.query<{ failed_logins: number; locked_until: string | null }>(`SELECT failed_logins, locked_until FROM users WHERE id = $1 FOR UPDATE`, [id]);
        if (!rows[0]) {
          await client.query("COMMIT");
          return { locked: false };
        }
        const next = nextFailureState({ failedLogins: rows[0].failed_logins, lockedUntil: rows[0].locked_until }, now, policy);
        await client.query(`UPDATE users SET failed_logins = $2, locked_until = $3, updated_at = $4 WHERE id = $1`, [id, next.failedLogins, next.lockedUntil, now.toISOString()]);
        await client.query("COMMIT");
        return next.locked ? { locked: true, lockedUntil: next.lockedUntil ?? undefined } : { locked: false };
      } catch (err) {
        await client.query("ROLLBACK").catch(() => undefined);
        throw err;
      } finally {
        client.release();
      }
    },

    async recordLoginSuccess(id: string, now: Date) {
      await pool.query(`UPDATE users SET failed_logins = 0, locked_until = NULL, last_login_at = $2, updated_at = $2 WHERE id = $1`, [id, now.toISOString()]);
    },

    async createSession({ tokenHash, userId, now, ttlMs, userAgent }: { tokenHash: string; userId: string; now: Date; ttlMs: number; userAgent?: string }) {
      await pool.query(`INSERT INTO sessions (token_hash, user_id, created_at, expires_at, last_seen_at, user_agent) VALUES ($1, $2, $3, $4, $3, $5)`, [
        tokenHash,
        userId,
        now.toISOString(),
        addMs(now, ttlMs),
        userAgent?.slice(0, 200) ?? null,
      ]);
    },

    async getSession(tokenHash: string, now: Date): Promise<SessionInfo | null> {
      const { rows } = await pool.query<UserRow & { s_created: string; s_expires: string; s_seen: string }>(
        `SELECT u.*, s.created_at AS s_created, s.expires_at AS s_expires, s.last_seen_at AS s_seen
         FROM sessions s JOIN users u ON u.id = s.user_id
         WHERE s.token_hash = $1 AND s.expires_at > $2 AND u.disabled = 0`,
        [tokenHash, now.toISOString()],
      );
      const row = rows[0];
      return row ? { user: toUser(row), createdAt: row.s_created, expiresAt: row.s_expires, lastSeenAt: row.s_seen } : null;
    },

    async touchSession(tokenHash: string, now: Date, expiresAt: Date) {
      await pool.query(`UPDATE sessions SET last_seen_at = $2, expires_at = $3 WHERE token_hash = $1`, [tokenHash, now.toISOString(), expiresAt.toISOString()]);
    },

    async deleteSession(tokenHash: string) {
      await pool.query(`DELETE FROM sessions WHERE token_hash = $1`, [tokenHash]);
    },

    async purgeExpiredSessions(now: Date): Promise<number> {
      const res = await pool.query(`DELETE FROM sessions WHERE expires_at <= $1`, [now.toISOString()]);
      return res.rowCount ?? 0;
    },

    async getShare(planId: string, ownerId: string, now = new Date()) {
      const { rows } = await pool.query<ShareRow>(
        `SELECT token, plan_id, created_at, expires_at FROM plan_shares WHERE plan_id = $1 AND owner_id = $2 AND expires_at > $3`,
        [planId, ownerId, now.toISOString()],
      );
      return rows[0] ? toShare(rows[0]) : null;
    },

    async createShare(planId: string, ownerId: string, token: string, now = new Date(), ttlMs = SHARE_TTL_MS) {
      const client = await pool.connect();
      try {
        await client.query("BEGIN");
        const owned = await client.query(`SELECT 1 FROM plans WHERE id = $1 AND owner_id = $2 FOR UPDATE`, [planId, ownerId]);
        if (!owned.rowCount) {
          await client.query("COMMIT");
          return null;
        }
        await client.query(`DELETE FROM plan_shares WHERE plan_id = $1`, [planId]);
        const row: ShareRow = { token, plan_id: planId, created_at: now.toISOString(), expires_at: addMs(now, ttlMs) };
        await client.query(`INSERT INTO plan_shares (token, plan_id, owner_id, created_at, expires_at) VALUES ($1, $2, $3, $4, $5)`, [token, planId, ownerId, row.created_at, row.expires_at]);
        await client.query("COMMIT");
        return toShare(row);
      } catch (err) {
        await client.query("ROLLBACK").catch(() => undefined);
        throw err;
      } finally {
        client.release();
      }
    },

    async deleteShare(planId: string, ownerId: string) {
      return ((await pool.query(`DELETE FROM plan_shares WHERE plan_id = $1 AND owner_id = $2`, [planId, ownerId])).rowCount ?? 0) > 0;
    },

    async openShare(token: string, now = new Date()) {
      const { rows } = await pool.query<ShareRow & { plan_json: string; charts_json: string }>(
        `SELECT s.token, s.plan_id, s.created_at, s.expires_at, p.plan_json, p.charts_json
         FROM plan_shares s JOIN plans p ON p.id = s.plan_id AND p.owner_id = s.owner_id
         WHERE s.token = $1 AND s.expires_at > $2`,
        [token, now.toISOString()],
      );
      const row = rows[0];
      return row ? { plan: JSON.parse(row.plan_json), charts: JSON.parse(row.charts_json), share: toShare(row) } : null;
    },
    async getProfile(ownerId: string) {
      const { rows } = await pool.query<{ profile_json: string; updated_at: string }>(`SELECT profile_json, updated_at FROM seller_profiles WHERE owner_id = $1`, [ownerId]);
      return rows[0] ? { profile: JSON.parse(rows[0].profile_json), updatedAt: rows[0].updated_at } : null;
    },

    async saveProfile(ownerId: string, profile, now = new Date()) {
      if (!ownerId) throw new Error("A profile needs an owner.");
      await pool.query(
        `INSERT INTO seller_profiles (owner_id, profile_json, updated_at) VALUES ($1, $2, $3)
         ON CONFLICT (owner_id) DO UPDATE SET profile_json = EXCLUDED.profile_json, updated_at = EXCLUDED.updated_at`,
        [ownerId, JSON.stringify(profile), now.toISOString()],
      );
    },

    async deleteProfile(ownerId: string) {
      return ((await pool.query(`DELETE FROM seller_profiles WHERE owner_id = $1`, [ownerId])).rowCount ?? 0) > 0;
    },

    async close() {
      await pool.end();
    },
  };
}
