/**
 * Persistence for saved account plans. The agent's own conversation memory lives in the LangGraph checkpointer
 * (see lib/agent/graph.ts); both follow the same switch:
 *
 *   DATABASE_URL unset -> SQLite files under DATA_DIR (one instance per data directory)
 *   DATABASE_URL set   -> Postgres (any number of instances can share it)
 *
 * Every read and write is scoped to an owner id; a plan belonging to someone else behaves as if it does not exist.
 */
import path from "node:path";
import type Database from "better-sqlite3";
import { env } from "@/lib/env";
import { pgPool } from "@/lib/pg";
import { DATA_DIR } from "@/lib/paths";
import type { AccountPlan, ChartBundle } from "@/lib/schemas";
import { createPostgresStore } from "@/lib/store/postgres";
import { createSqliteStore, openSqlite } from "@/lib/store/sqlite";
import type { PlanRow, PlanStore, PreviousPlan } from "@/lib/store/types";

export { DATA_DIR };
export type { PlanRow, PlanStore, PreviousPlan };

const g = globalThis as unknown as { __appDb?: Database.Database; __planStore?: Promise<PlanStore> };

/** The SQLite connection (SQLite mode only). */
export function db(): Database.Database {
  return (g.__appDb ??= openSqlite(path.join(DATA_DIR, "app.db")));
}

export function backend(): "postgres" | "sqlite" {
  return env.databaseUrl ? "postgres" : "sqlite";
}

/** The plan store for this process. A failed start (database not reachable yet) is retried on the next call. */
/** SQLite keeps everything in files, which a serverless platform throws away. Say so instead of failing on a write. */
function assertPersistentStorage() {
  if (env.onVercel && !env.databaseUrl) {
    throw new Error("On Vercel the file system is not kept, so set DATABASE_URL (Postgres, for example Neon from the Vercel Marketplace). See README, Deploy to Vercel.");
  }
}

export function planStore(): Promise<PlanStore> {
  assertPersistentStorage();
  if (!g.__planStore) {
    const start = env.databaseUrl ? createPostgresStore(pgPool()) : Promise.resolve(createSqliteStore(db()));
    g.__planStore = start.catch((err) => {
      g.__planStore = undefined;
      throw err;
    });
  }
  return g.__planStore;
}

export async function savePlan(plan: AccountPlan, charts: ChartBundle, ownerId: string, sessionId: string): Promise<void> {
  return (await planStore()).savePlan(plan, charts, ownerId, sessionId);
}
export async function listPlans(ownerId: string, limit?: number): Promise<PlanRow[]> {
  return (await planStore()).listPlans(ownerId, limit);
}
export async function getPlan(id: string, ownerId: string) {
  return (await planStore()).getPlan(id, ownerId);
}
export async function deletePlan(id: string, ownerId: string): Promise<boolean> {
  return (await planStore()).deletePlan(id, ownerId);
}
export async function getProfile(ownerId: string) {
  return (await (await planStore()).getProfile(ownerId))?.profile ?? null;
}
export async function getWatch(planId: string, ownerId: string) {
  return (await planStore()).getWatch(planId, ownerId);
}
export async function getPreviousPlan(id: string, ownerId: string): Promise<PreviousPlan | null> {
  return (await planStore()).getPreviousPlan(id, ownerId);
}
