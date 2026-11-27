/** Shared Postgres connection pool, used by the plan store and the LangGraph checkpointer. */
import pg from "pg";
import { env } from "@/lib/env";

const g = globalThis as unknown as { __pgPool?: pg.Pool };

/**
 * One pool per server process (survives Next.js hot reloads). Connection details come from DATABASE_URL, e.g.
 * postgresql://user:pass@host:5432/db?sslmode=require
 */
export function pgPool(): pg.Pool {
  if (g.__pgPool) return g.__pgPool;
  if (!env.databaseUrl) throw new Error("DATABASE_URL is not set.");
  const max = Number(process.env.PG_POOL_MAX);
  const pool = new pg.Pool({
    connectionString: env.databaseUrl,
    max: Number.isInteger(max) && max > 0 ? max : 10,
    connectionTimeoutMillis: 10_000,
  });
  // An error on an idle connection (database restart, network drop) would otherwise crash the process.
  pool.on("error", (err) => console.error("[postgres] idle connection error:", err.message));
  g.__pgPool = pool;
  return pool;
}

/** Arbitrary constant that identifies "creating tables" among this app's advisory locks. */
const SETUP_LOCK = 727_201;

/**
 * Runs table creation on one connection while holding a database-wide advisory lock, so several instances
 * starting at once do not race each other creating the same tables.
 */
export async function withSetupLock<T>(pool: pg.Pool, fn: () => Promise<T>): Promise<T> {
  const client = await pool.connect();
  try {
    await client.query("SELECT pg_advisory_lock($1)", [SETUP_LOCK]);
    try {
      return await fn();
    } finally {
      await client.query("SELECT pg_advisory_unlock($1)", [SETUP_LOCK]).catch(() => undefined);
    }
  } finally {
    client.release();
  }
}
