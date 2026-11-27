import type { AccountPlan, ChartBundle } from "@/lib/schemas";

export interface PlanRow {
  id: string;
  threadId: string;
  company: string;
  goal: string;
  version: number;
  updatedAt: string;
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
  close(): Promise<void>;
}
