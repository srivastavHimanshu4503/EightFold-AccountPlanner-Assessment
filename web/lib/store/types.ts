import type { SellerProfile } from "@/lib/profile";
import type { AccountPlan, ChartBundle } from "@/lib/schemas";

/** A plan that is re-researched on a schedule. */
export interface Watch {
  planId: string;
  everyHours: number;
  /** When the scheduler will next pick it up (ISO). */
  nextRunAt: string;
  lastRunAt?: string;
  lastStatus?: "ok" | "failed";
  lastError?: string;
  /** New evidence the last successful refresh found: new sources plus changed verified figures. */
  lastChanges?: number;
  /** Email the owner when a refresh finds new evidence. Accounts only; off by default. */
  notify: boolean;
  /** When the last alert was sent, or the error that stopped it. */
  lastNotifiedAt?: string;
  lastNotifyError?: string;
}

/** Allowed re-research intervals, in hours. Daily at most: each run costs model and search quota. */
export const WATCH_INTERVALS = [24, 168, 720] as const;
/** Scheduled plans per owner. */
export const MAX_WATCHES = 5;
/**
 * A plan is due this much before a full interval has passed. The scheduler only calls in every few hours (every 12 on
 * GitHub Actions, which can also start a little late), so a plan due a few minutes after one call would otherwise
 * wait for the next: a daily plan would slip to every 36 hours. Two hours early keeps it on the same slot every day.
 */
export const SCHEDULE_SLACK_HOURS = 2;
/** How long a claimed refresh may run before another scheduler call may pick it up again. */
export const WATCH_LEASE_MS = 30 * 60 * 1000;

export type Role = "admin" | "member";

/** A person with an account. Never carries the password hash. */
export interface User {
  id: string;
  email: string;
  role: Role;
  disabled: boolean;
  createdAt: string;
  lastLoginAt?: string;
}

/** What sign-in needs: the user plus the hash and the lockout state. Stays inside the server. */
export interface UserRecord extends User {
  passwordHash: string;
  failedLogins: number;
  lockedUntil?: string;
}

export interface SessionInfo {
  user: User;
  createdAt: string;
  expiresAt: string;
  lastSeenAt: string;
}

export type AdminChange = "ok" | "not_found" | "last_admin";

export type CreateUserResult = { ok: true; user: User } | { ok: false; reason: "email_taken" | "id_taken" };

/** Accounts and sessions. Implemented by both databases and checked by the same contract tests. */
export interface AccountStore {
  /** Emails are compared case-insensitively: pass them lowercased. `id` is normally new, or the visitor's guest id. */
  createUser(input: { id: string; email: string; passwordHash: string; role: Role }): Promise<CreateUserResult>;
  findUserByEmail(email: string): Promise<UserRecord | null>;
  getUser(id: string): Promise<User | null>;
  listUsers(limit?: number): Promise<User[]>;
  /** Enabled administrators. Used to stop the last one being removed. */
  countActiveAdmins(): Promise<number>;
  /**
   * "last_admin": refused because it would leave no enabled administrator. Checked and applied atomically, so two
   * administrators demoting each other at the same moment cannot both succeed.
   */
  setRole(id: string, role: Role): Promise<AdminChange>;
  /** Disabling also ends every session of that user. Same last-administrator rule as `setRole`. */
  setDisabled(id: string, disabled: boolean): Promise<AdminChange>;
  /** Replaces the hash, clears the lockout, and ends every session except `keepTokenHash`. */
  setPassword(id: string, passwordHash: string, keepTokenHash?: string): Promise<boolean>;
  /**
   * Counts a wrong password. At `maxFailures` in a row the account locks for `lockMs`. A failure after a lock has
   * expired starts the count again. Atomic, so concurrent guesses cannot slip past the limit.
   */
  recordLoginFailure(id: string, now: Date, policy: { maxFailures: number; lockMs: number }): Promise<{ locked: boolean; lockedUntil?: string }>;
  recordLoginSuccess(id: string, now: Date): Promise<void>;

  createSession(input: { tokenHash: string; userId: string; now: Date; ttlMs: number; userAgent?: string }): Promise<void>;
  /** The session and its user, only while the session has not expired and the account is enabled. */
  getSession(tokenHash: string, now: Date): Promise<SessionInfo | null>;
  /** Slides a session's expiry forward. */
  touchSession(tokenHash: string, now: Date, expiresAt: Date): Promise<void>;
  deleteSession(tokenHash: string): Promise<void>;
  purgeExpiredSessions(now: Date): Promise<number>;
}

export interface PlanRow {
  id: string;
  threadId: string;
  company: string;
  goal: string;
  version: number;
  updatedAt: string;
  /** Present when the plan is on a re-research schedule. */
  watch?: Pick<Watch, "everyHours" | "lastRunAt" | "lastStatus" | "lastChanges">;
}

/** What the scheduler needs to re-run one plan. */
export interface DueWatch {
  planId: string;
  ownerId: string;
  /** The conversation thread the plan was built in. Refreshing on it keeps that conversation's memory current. */
  threadId: string;
  company: string;
  goal: string;
  everyHours: number;
  /** Email the owner if this refresh finds something new. */
  notify: boolean;
}

export type SetWatchResult = { ok: true; watch: Watch | null } | { ok: false; reason: "not_found" | "limit" };

export interface PreviousPlan {
  plan: AccountPlan;
  charts: ChartBundle;
  /** "version": an earlier version of this same plan. "company": the owner's earlier plan for the same company. */
  kind: "version" | "company";
  /** When that earlier plan was last saved. */
  savedAt: string;
}

/**
 * Where saved account plans live. Two implementations (SQLite files, Postgres) behave identically; the same
 * contract tests run against both.
 *
 * Every method is scoped to an owner id. A plan that belongs to someone else behaves as if it does not exist.
 */
/** A read-only link to one plan. */
export interface Share {
  token: string;
  planId: string;
  createdAt: string;
  expiresAt: string;
}

/** How long a share link works. Making a new link starts the clock again. */
export const SHARE_TTL_MS = 30 * 24 * 60 * 60 * 1000;

export interface PlanStore extends AccountStore {
  /** The plan's current share link, if it has one that has not expired. Scoped to the owner like every plan read. */
  getShare(planId: string, ownerId: string, now?: Date): Promise<Share | null>;
  /**
   * Gives the plan a new link, replacing (and so ending) any earlier one. Null when the plan does not exist or is not
   * the owner's. The caller makes the token.
   */
  createShare(planId: string, ownerId: string, token: string, now?: Date, ttlMs?: number): Promise<Share | null>;
  /** Ends the plan's link. */
  deleteShare(planId: string, ownerId: string): Promise<boolean>;
  /** What a link opens: the plan as it is now. Null for an unknown, ended or expired link. */
  openShare(token: string, now?: Date): Promise<{ plan: AccountPlan; charts: ChartBundle; share: Share } | null>;

  /** What this owner sells. One per owner; null until they set it. */
  getProfile(ownerId: string): Promise<{ profile: SellerProfile; updatedAt: string } | null>;
  /** Replaces the owner's profile (pass an already validated one). */
  saveProfile(ownerId: string, profile: SellerProfile, now?: Date): Promise<void>;
  deleteProfile(ownerId: string): Promise<boolean>;

  /** Inserts or updates a plan. A save with a higher version first keeps the version it replaces. Throws without an owner. */
  savePlan(plan: AccountPlan, charts: ChartBundle, ownerId: string, sessionId: string): Promise<void>;
  listPlans(ownerId: string, limit?: number): Promise<PlanRow[]>;
  getPlan(id: string, ownerId: string): Promise<{ plan: AccountPlan; charts: ChartBundle; threadId: string } | null>;
  /** Also removes the plan's version history. */
  deletePlan(id: string, ownerId: string): Promise<boolean>;
  /** The plan's own previous version, else the owner's most recent earlier plan for the same company. */
  getPreviousPlan(id: string, ownerId: string): Promise<PreviousPlan | null>;

  /** Puts a plan on a schedule (everyHours) or takes it off (null). First run is one interval from now. */
  setWatch(planId: string, ownerId: string, everyHours: number | null): Promise<SetWatchResult>;
  getWatch(planId: string, ownerId: string): Promise<Watch | null>;
  /** Turns email alerts on or off for a plan that is on a schedule. Null when it is not (or is not the owner's). */
  setWatchNotify(planId: string, ownerId: string, notify: boolean): Promise<Watch | null>;
  /** Records that an alert was sent, or why it was not. */
  finishNotification(planId: string, result: { ok: boolean; error?: string }, now: Date): Promise<void>;
  /**
   * Claims up to `limit` watches that are due. Each claimed watch is leased (its next run is pushed out by
   * `leaseMs`), so two schedulers never run the same plan, and a crashed run is retried after the lease.
   */
  claimDueWatches(now: Date, limit: number, leaseMs?: number): Promise<DueWatch[]>;
  /** Records the outcome and schedules the next run: a full interval after success, sooner after a failure. */
  finishWatch(planId: string, result: { ok: boolean; error?: string; changes?: number }, now: Date): Promise<void>;
  close(): Promise<void>;
}
