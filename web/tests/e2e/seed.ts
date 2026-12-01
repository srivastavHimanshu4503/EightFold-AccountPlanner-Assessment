/**
 * Puts a finished plan straight into the server's database (its SQLite file, or its Postgres schema).
 *
 * Making a plan through the API needs the research agent, which needs paid model and search keys the tests must not
 * use. Everything after the plan exists (listing, opening, exporting, isolation between people) is exercised over HTTP.
 * Call it after the server has handled one request, so its migrations have already run.
 */
import path from "node:path";
import pg from "pg";
import { createPostgresStore } from "@/lib/store/postgres";
import { createSqliteStore, openSqlite } from "@/lib/store/sqlite";
import type { AccountPlan } from "@/lib/schemas";
import { EMPTY_CHARTS, makePlan } from "../fixtures";
import type { RunningServer } from "./server";

export async function seedPlan(server: RunningServer, ownerId: string, over: Partial<AccountPlan> = {}): Promise<AccountPlan> {
  const plan = makePlan(over);
  if (server.databaseUrl) {
    const pool = new pg.Pool({ connectionString: server.databaseUrl, max: 2 });
    try {
      await (await createPostgresStore(pool)).savePlan(plan, EMPTY_CHARTS, ownerId, `session-${plan.id}`);
    } finally {
      await pool.end();
    }
    return plan;
  }
  const conn = openSqlite(path.join(server.dataDir, "app.db"));
  try {
    await createSqliteStore(conn).savePlan(plan, EMPTY_CHARTS, ownerId, `session-${plan.id}`);
    return plan;
  } finally {
    conn.close();
  }
}

/** The id inside a signed guest cookie value (`<uuid>.<signature>`). */
export const guestIdOf = (cookieValue: string) => cookieValue.slice(0, cookieValue.lastIndexOf("."));
