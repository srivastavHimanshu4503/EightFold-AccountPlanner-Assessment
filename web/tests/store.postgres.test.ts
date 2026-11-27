/**
 * Runs the plan-store contract against a real Postgres. Skipped unless TEST_DATABASE_URL points at a database
 * you do not mind writing to, for example:
 *
 *   docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=pw -e POSTGRES_DB=planner postgres:17-alpine
 *   TEST_DATABASE_URL=postgresql://postgres:pw@127.0.0.1:5432/planner npm test
 *
 * Each test gets its own schema, dropped afterwards, so tests do not see each other's rows.
 */
import crypto from "node:crypto";
import pg from "pg";
import { afterAll, describe, expect, it } from "vitest";
import { createPostgresStore } from "@/lib/store/postgres";
import { EMPTY_CHARTS, UUID_A, makePlan } from "./fixtures";
import { defineStoreContract } from "./store.contract";
import { defineWatchContract } from "./watch.contract";

const URL = process.env.TEST_DATABASE_URL?.trim();
const suite = URL ? describe : describe.skip;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

const admin = URL ? new pg.Pool({ connectionString: URL, max: 2 }) : null;
const schemas: string[] = [];

async function freshSchema(): Promise<{ name: string; pool: pg.Pool }> {
  const name = `t_${crypto.randomBytes(6).toString("hex")}`;
  await admin!.query(`CREATE SCHEMA ${name}`);
  schemas.push(name);
  return { name, pool: new pg.Pool({ connectionString: URL, max: 8, options: `-c search_path=${name}` }) };
}

afterAll(async () => {
  if (!admin) return;
  for (const s of schemas) await admin.query(`DROP SCHEMA IF EXISTS ${s} CASCADE`);
  await admin.end();
});

const make = async () => {
  const { name, pool } = await freshSchema();
  const store = await createPostgresStore(pool);
  return {
    store,
    cleanup: async () => {
      await store.close();
      await admin!.query(`DROP SCHEMA IF EXISTS ${name} CASCADE`);
    },
  };
};
if (URL) {
  defineStoreContract("postgres", make);
  defineWatchContract("postgres", make);
}

suite("postgres: several instances sharing one database", () => {
  it("lets instances start at the same time without racing on table creation", async () => {
    const { pool } = await freshSchema();
    const pools = Array.from({ length: 6 }, () => new pg.Pool({ connectionString: URL, max: 2, options: pool.options.options as string }));
    const stores = await Promise.all(pools.map((p) => createPostgresStore(p)));
    expect(stores).toHaveLength(6);
    await Promise.all([...pools, pool].map((p) => p.end()));
  });

  it("skips plans another scheduler is in the middle of claiming, instead of waiting for them or taking them", async () => {
    const { pool } = await freshSchema();
    const a = await createPostgresStore(pool);
    for (const [o, owner] of ["alice", "bob", "carol"].entries()) {
      for (let i = 0; i < 4; i++) {
        const id = `5000000${o}-0000-4000-8000-00000000000${i}`;
        await a.savePlan(makePlan({ id, company: `Co${o}${i}` }), EMPTY_CHARTS, owner, `s-${o}-${i}`);
        await a.setWatch(id, owner, 24);
      }
    }
    const later = new Date(Date.now() + 30 * 3_600_000);

    // Another instance has locked the three most overdue plans and has not finished claiming them.
    const rival = await pool.connect();
    await rival.query("BEGIN");
    const held = (await rival.query<{ plan_id: string }>(`SELECT plan_id FROM plan_watches ORDER BY next_run_at LIMIT 3 FOR UPDATE`)).rows.map((r) => r.plan_id);
    expect(held).toHaveLength(3);

    let finished = false;
    const claim = a.claimDueWatches(later, 20).then((r) => ((finished = true), r));
    await sleep(300);
    expect(finished).toBe(true); // did not block on the locked rows
    const got = (await claim).map((d) => d.planId);
    expect(got).toHaveLength(9); // everything else, and none of the three being claimed elsewhere
    for (const id of held) expect(got).not.toContain(id);

    await rival.query("COMMIT");
    rival.release();
    await a.close();
  });
  it("takes the row lock before snapshotting, so a concurrent writer's version is what gets kept as history", async () => {
    const { pool } = await freshSchema();
    const a = await createPostgresStore(pool);
    await a.savePlan(makePlan({ id: UUID_A, version: 1 }), EMPTY_CHARTS, "alice", "s");

    // Another instance is in the middle of saving version 5: it has updated the row but not committed yet.
    const rival = await pool.connect();
    await rival.query("BEGIN");
    await rival.query(`UPDATE plans SET version = 5, plan_json = $2 WHERE id = $1`, [UUID_A, JSON.stringify(makePlan({ id: UUID_A, version: 5, company_overview: "Rival v5." }))]);

    // Our save of version 6 must wait for it, then keep version 5 (not the stale version 1) as history.
    let finished = false;
    const ours = a.savePlan(makePlan({ id: UUID_A, version: 6 }), EMPTY_CHARTS, "alice", "s").then(() => (finished = true));
    await sleep(200);
    expect(finished).toBe(false);
    await rival.query("COMMIT");
    rival.release();
    await ours;

    const prev = (await a.getPreviousPlan(UUID_A, "alice"))!;
    expect(prev.plan.version).toBe(5);
    expect(prev.plan.company_overview).toBe("Rival v5.");
    await a.close();
  });

  it("shows one instance's save to another, and keeps history across them", async () => {
    const { pool } = await freshSchema();
    const other = new pg.Pool({ connectionString: URL, max: 2, options: pool.options.options as string });
    const a = await createPostgresStore(pool);
    const b = await createPostgresStore(other);

    await a.savePlan(makePlan({ id: UUID_A, version: 1, company_overview: "Seen first by A." }), EMPTY_CHARTS, "alice", "s");
    expect((await b.getPlan(UUID_A, "alice"))?.plan.company_overview).toBe("Seen first by A.");

    await b.savePlan(makePlan({ id: UUID_A, version: 2, company_overview: "Updated by B." }), EMPTY_CHARTS, "alice", "s");
    expect((await a.getPreviousPlan(UUID_A, "alice"))?.plan.company_overview).toBe("Seen first by A.");
    expect((await a.getPlan(UUID_A, "alice"))?.plan.version).toBe(2);

    await a.close();
    await b.close();
  });
});
