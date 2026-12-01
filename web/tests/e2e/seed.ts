/**
 * Puts a finished plan straight into the server's database file.
 *
 * Making a plan through the API needs the research agent, which needs paid model and search keys the tests must not
 * use. Everything after the plan exists (listing, opening, exporting, isolation between people) is exercised over HTTP.
 * Call it after the server has handled one request, so its migrations have already run.
 */
import path from "node:path";
import { createSqliteStore, openSqlite } from "@/lib/store/sqlite";
import { EMPTY_CHARTS, makePlan } from "../fixtures";
import type { AccountPlan } from "@/lib/schemas";

export async function seedPlan(dataDir: string, ownerId: string, over: Partial<AccountPlan> = {}): Promise<AccountPlan> {
  const conn = openSqlite(path.join(dataDir, "app.db"));
  try {
    const plan = makePlan(over);
    await createSqliteStore(conn).savePlan(plan, EMPTY_CHARTS, ownerId, `session-${plan.id}`);
    return plan;
  } finally {
    conn.close();
  }
}

/** The id inside a signed guest cookie value (`<uuid>.<signature>`). */
export const guestIdOf = (cookieValue: string) => cookieValue.slice(0, cookieValue.lastIndexOf("."));
