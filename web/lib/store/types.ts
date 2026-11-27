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
}

/** Allowed re-research intervals, in hours. Daily at most: each run costs model and search quota. */
export const WATCH_INTERVALS = [24, 168, 720] as const;
/** Scheduled plans per owner. */
export const MAX_WATCHES = 5;
/** How long a claimed refresh may run before another scheduler call may pick it up again. */
export const WATCH_LEASE_MS = 30 * 60 * 1000;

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
export interface PlanStore {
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
  /**
   * Claims up to `limit` watches that are due. Each claimed watch is leased (its next run is pushed out by
   * `leaseMs`), so two schedulers never run the same plan, and a crashed run is retried after the lease.
   */
  claimDueWatches(now: Date, limit: number, leaseMs?: number): Promise<DueWatch[]>;
  /** Records the outcome and schedules the next run: a full interval after success, sooner after a failure. */
  finishWatch(planId: string, result: { ok: boolean; error?: string; changes?: number }, now: Date): Promise<void>;
  close(): Promise<void>;
}
