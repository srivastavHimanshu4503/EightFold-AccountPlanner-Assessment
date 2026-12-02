/** SQLite plan store (the default): one file, no server, one instance per file. */
import fs from "node:fs";
import path from "node:path";
import Database from "better-sqlite3";
import type { AccountPlan, ChartBundle } from "@/lib/schemas";
import { MAX_WATCHES, SHARE_TTL_MS, WATCH_LEASE_MS, type AdminChange, type CreateUserResult, type DueWatch, type PlanRow, type PlanStore, type PreviousPlan, type Role, type SessionInfo, type SetWatchResult, type User, type UserRecord, type Watch } from "./types";
import { nextRunAt, shortError, toWatch, type WatchRow } from "./watch";
import { addMs, nextFailureState, toRecord, toShare, toUser, type ShareRow, type UserRow } from "./accounts";
import { migrateSqlite } from "./migrations";

/** Opens a database and brings its schema up to date (see migrations.ts). Pass ":memory:" for a throwaway one. */
export function openSqlite(file: string): Database.Database {
  if (file !== ":memory:") fs.mkdirSync(path.dirname(file), { recursive: true });
  const conn = new Database(file);
  conn.pragma("journal_mode = WAL");
  // Off by default in SQLite. The plan history, schedules and sessions are removed with their parent through it.
  conn.pragma("foreign_keys = ON");
  migrateSqlite(conn);
  return conn;
}
export function createSqliteStore(conn: Database.Database): PlanStore {
  const otherActiveAdmins = (excludeId: string) =>
    (conn.prepare(`SELECT COUNT(*) c FROM users WHERE role = 'admin' AND disabled = 0 AND id <> ?`).get(excludeId) as { c: number }).c;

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
          .run(planId, ownerId, everyHours, nextRunAt(new Date(), everyHours));
        const row = conn.prepare(`SELECT * FROM plan_watches WHERE plan_id = ?`).get(planId) as WatchRow;
        return { ok: true, watch: toWatch(row) };
      })();
    },

    async getWatch(planId: string, ownerId: string): Promise<Watch | null> {
      const row = conn.prepare(`SELECT * FROM plan_watches WHERE plan_id = ? AND owner_id = ?`).get(planId, ownerId) as WatchRow | undefined;
      return row ? toWatch(row) : null;
    },

    async setWatchNotify(planId: string, ownerId: string, notify: boolean): Promise<Watch | null> {
      const changed = conn.prepare(`UPDATE plan_watches SET notify_email = ? WHERE plan_id = ? AND owner_id = ?`).run(notify ? 1 : 0, planId, ownerId).changes;
      if (!changed) return null;
      return toWatch(conn.prepare(`SELECT * FROM plan_watches WHERE plan_id = ?`).get(planId) as WatchRow);
    },

    async finishNotification(planId: string, result: { ok: boolean; error?: string }, now: Date) {
      conn
        .prepare(`UPDATE plan_watches SET last_notified_at = CASE WHEN ? THEN ? ELSE last_notified_at END, last_notify_error = ? WHERE plan_id = ?`)
        .run(result.ok ? 1 : 0, now.toISOString(), result.ok ? null : shortError(result.error), planId);
    },

    async claimDueWatches(now: Date, limit: number, leaseMs = WATCH_LEASE_MS): Promise<DueWatch[]> {
      return conn.transaction(() => {
        const rows = conn
          .prepare(
            `SELECT w.plan_id, w.owner_id, w.every_hours, w.notify_email, p.thread_id, p.company, p.goal
             FROM plan_watches w JOIN plans p ON p.id = w.plan_id AND p.owner_id = w.owner_id
             WHERE w.next_run_at <= ? ORDER BY w.next_run_at LIMIT ?`,
          )
          .all(now.toISOString(), limit) as { plan_id: string; owner_id: string; every_hours: number; notify_email: number; thread_id: string; company: string; goal: string }[];
        const lease = new Date(now.getTime() + leaseMs).toISOString();
        const push = conn.prepare(`UPDATE plan_watches SET next_run_at = ? WHERE plan_id = ?`);
        for (const r of rows) push.run(lease, r.plan_id);
        return rows.map((r) => ({ planId: r.plan_id, ownerId: r.owner_id, threadId: r.thread_id, company: r.company, goal: r.goal, everyHours: r.every_hours, notify: r.notify_email === 1 }));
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
        .run(now.toISOString(), result.ok ? "ok" : "failed", result.ok ? null : shortError(result.error), result.ok ? 1 : 0, result.changes ?? null, nextRunAt(now, row.every_hours), planId);
    },

    // ── accounts and sessions ───────────────────────────────────────────────

    async createUser({ id, email, passwordHash, role }: { id: string; email: string; passwordHash: string; role: Role }): Promise<CreateUserResult> {
      const now = new Date().toISOString();
      try {
        conn.prepare(`INSERT INTO users (id, email, password_hash, role, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)`).run(id, email, passwordHash, role, now, now);
      } catch (err) {
        const msg = err instanceof Error ? err.message : "";
        if (/UNIQUE constraint failed: users\.email/.test(msg)) return { ok: false, reason: "email_taken" };
        if (/UNIQUE constraint failed: users\.id/.test(msg)) return { ok: false, reason: "id_taken" };
        throw err;
      }
      return { ok: true, user: toUser(conn.prepare(`SELECT * FROM users WHERE id = ?`).get(id) as UserRow) };
    },

    async findUserByEmail(email: string): Promise<UserRecord | null> {
      const row = conn.prepare(`SELECT * FROM users WHERE email = ?`).get(email) as UserRow | undefined;
      return row ? toRecord(row) : null;
    },

    async getUser(id: string): Promise<User | null> {
      const row = conn.prepare(`SELECT * FROM users WHERE id = ?`).get(id) as UserRow | undefined;
      return row ? toUser(row) : null;
    },

    async listUsers(limit = 200): Promise<User[]> {
      return (conn.prepare(`SELECT * FROM users ORDER BY created_at, email LIMIT ?`).all(limit) as UserRow[]).map(toUser);
    },

    async countActiveAdmins(): Promise<number> {
      return (conn.prepare(`SELECT COUNT(*) c FROM users WHERE role = 'admin' AND disabled = 0`).get() as { c: number }).c;
    },

    async setRole(id: string, role: Role): Promise<AdminChange> {
      return conn.transaction((): AdminChange => {
        const target = conn.prepare(`SELECT role, disabled FROM users WHERE id = ?`).get(id) as { role: string; disabled: number } | undefined;
        if (!target) return "not_found";
        if (role === "member" && target.role === "admin" && target.disabled === 0 && otherActiveAdmins(id) === 0) return "last_admin";
        conn.prepare(`UPDATE users SET role = ?, updated_at = ? WHERE id = ?`).run(role, new Date().toISOString(), id);
        return "ok";
      })();
    },

    async setDisabled(id: string, disabled: boolean): Promise<AdminChange> {
      return conn.transaction((): AdminChange => {
        const target = conn.prepare(`SELECT role, disabled FROM users WHERE id = ?`).get(id) as { role: string; disabled: number } | undefined;
        if (!target) return "not_found";
        if (disabled && target.role === "admin" && target.disabled === 0 && otherActiveAdmins(id) === 0) return "last_admin";
        conn.prepare(`UPDATE users SET disabled = ?, updated_at = ? WHERE id = ?`).run(disabled ? 1 : 0, new Date().toISOString(), id);
        if (disabled) conn.prepare(`DELETE FROM sessions WHERE user_id = ?`).run(id);
        return "ok";
      })();
    },

    async setPassword(id: string, passwordHash: string, keepTokenHash?: string): Promise<boolean> {
      return conn.transaction(() => {
        const changed =
          conn
            .prepare(`UPDATE users SET password_hash = ?, failed_logins = 0, locked_until = NULL, updated_at = ? WHERE id = ?`)
            .run(passwordHash, new Date().toISOString(), id).changes > 0;
        if (changed) conn.prepare(`DELETE FROM sessions WHERE user_id = ? AND token_hash <> ?`).run(id, keepTokenHash ?? "");
        return changed;
      })();
    },

    async recordLoginFailure(id: string, now: Date, policy: { maxFailures: number; lockMs: number }) {
      return conn.transaction(() => {
        const row = conn.prepare(`SELECT failed_logins, locked_until FROM users WHERE id = ?`).get(id) as { failed_logins: number; locked_until: string | null } | undefined;
        if (!row) return { locked: false };
        const next = nextFailureState({ failedLogins: row.failed_logins, lockedUntil: row.locked_until }, now, policy);
        conn.prepare(`UPDATE users SET failed_logins = ?, locked_until = ?, updated_at = ? WHERE id = ?`).run(next.failedLogins, next.lockedUntil, now.toISOString(), id);
        return next.locked ? { locked: true, lockedUntil: next.lockedUntil ?? undefined } : { locked: false };
      })();
    },

    async recordLoginSuccess(id: string, now: Date) {
      conn.prepare(`UPDATE users SET failed_logins = 0, locked_until = NULL, last_login_at = ?, updated_at = ? WHERE id = ?`).run(now.toISOString(), now.toISOString(), id);
    },

    async createSession({ tokenHash, userId, now, ttlMs, userAgent }: { tokenHash: string; userId: string; now: Date; ttlMs: number; userAgent?: string }) {
      conn
        .prepare(`INSERT INTO sessions (token_hash, user_id, created_at, expires_at, last_seen_at, user_agent) VALUES (?, ?, ?, ?, ?, ?)`)
        .run(tokenHash, userId, now.toISOString(), addMs(now, ttlMs), now.toISOString(), userAgent?.slice(0, 200) ?? null);
    },

    async getSession(tokenHash: string, now: Date): Promise<SessionInfo | null> {
      const row = conn
        .prepare(
          `SELECT u.*, s.created_at AS s_created, s.expires_at AS s_expires, s.last_seen_at AS s_seen
           FROM sessions s JOIN users u ON u.id = s.user_id
           WHERE s.token_hash = ? AND s.expires_at > ? AND u.disabled = 0`,
        )
        .get(tokenHash, now.toISOString()) as (UserRow & { s_created: string; s_expires: string; s_seen: string }) | undefined;
      return row ? { user: toUser(row), createdAt: row.s_created, expiresAt: row.s_expires, lastSeenAt: row.s_seen } : null;
    },

    async touchSession(tokenHash: string, now: Date, expiresAt: Date) {
      conn.prepare(`UPDATE sessions SET last_seen_at = ?, expires_at = ? WHERE token_hash = ?`).run(now.toISOString(), expiresAt.toISOString(), tokenHash);
    },

    async deleteSession(tokenHash: string) {
      conn.prepare(`DELETE FROM sessions WHERE token_hash = ?`).run(tokenHash);
    },

    async purgeExpiredSessions(now: Date): Promise<number> {
      return conn.prepare(`DELETE FROM sessions WHERE expires_at <= ?`).run(now.toISOString()).changes;
    },

    async getShare(planId: string, ownerId: string, now = new Date()) {
      const row = conn
        .prepare(`SELECT token, plan_id, created_at, expires_at FROM plan_shares WHERE plan_id = ? AND owner_id = ? AND expires_at > ?`)
        .get(planId, ownerId, now.toISOString()) as ShareRow | undefined;
      return row ? toShare(row) : null;
    },

    async createShare(planId: string, ownerId: string, token: string, now = new Date(), ttlMs = SHARE_TTL_MS) {
      return conn.transaction(() => {
        const owned = conn.prepare(`SELECT 1 FROM plans WHERE id = ? AND owner_id = ?`).get(planId, ownerId);
        if (!owned) return null;
        conn.prepare(`DELETE FROM plan_shares WHERE plan_id = ?`).run(planId);
        const row: ShareRow = { token, plan_id: planId, created_at: now.toISOString(), expires_at: addMs(now, ttlMs) };
        conn.prepare(`INSERT INTO plan_shares (token, plan_id, owner_id, created_at, expires_at) VALUES (?, ?, ?, ?, ?)`).run(token, planId, ownerId, row.created_at, row.expires_at);
        return toShare(row);
      })();
    },

    async deleteShare(planId: string, ownerId: string) {
      return conn.prepare(`DELETE FROM plan_shares WHERE plan_id = ? AND owner_id = ?`).run(planId, ownerId).changes > 0;
    },

    async openShare(token: string, now = new Date()) {
      // The owner check on the join means a link can only ever open a plan its creator owns.
      const row = conn
        .prepare(
          `SELECT s.token, s.plan_id, s.created_at, s.expires_at, p.plan_json, p.charts_json
           FROM plan_shares s JOIN plans p ON p.id = s.plan_id AND p.owner_id = s.owner_id
           WHERE s.token = ? AND s.expires_at > ?`,
        )
        .get(token, now.toISOString()) as (ShareRow & { plan_json: string; charts_json: string }) | undefined;
      return row ? { plan: JSON.parse(row.plan_json), charts: JSON.parse(row.charts_json), share: toShare(row) } : null;
    },
    async getProfile(ownerId: string) {
      const row = conn.prepare(`SELECT profile_json, updated_at FROM seller_profiles WHERE owner_id = ?`).get(ownerId) as { profile_json: string; updated_at: string } | undefined;
      return row ? { profile: JSON.parse(row.profile_json), updatedAt: row.updated_at } : null;
    },

    async saveProfile(ownerId: string, profile, now = new Date()) {
      if (!ownerId) throw new Error("A profile needs an owner.");
      conn
        .prepare(`INSERT INTO seller_profiles (owner_id, profile_json, updated_at) VALUES (?, ?, ?)
                  ON CONFLICT (owner_id) DO UPDATE SET profile_json = excluded.profile_json, updated_at = excluded.updated_at`)
        .run(ownerId, JSON.stringify(profile), now.toISOString());
    },

    async deleteProfile(ownerId: string) {
      return conn.prepare(`DELETE FROM seller_profiles WHERE owner_id = ?`).run(ownerId).changes > 0;
    },

    async close() {
      conn.close();
    },
  };
}
