/**
 * Scheduled re-research. An external scheduler (cron, a platform scheduler) calls POST /api/cron/refresh; this
 * claims the plans that are due and re-runs the research agent on each one.
 *
 * A refresh runs on the plan's own conversation thread, so that thread's memory ends up pointing at the new
 * version rather than a stale one. It skips the model router (the agent already knows what to do) and saves as
 * the next version of the same plan, which is what lets the Changes tab show what moved.
 */
import { getGraph } from "@/lib/agent/graph";
import { RESET_INPUT } from "@/lib/agent/state";
import { getPlan, getPreviousPlan, planStore } from "@/lib/db";
import { diffPlans } from "@/lib/diff";
import type { AgentEvent } from "@/lib/schemas";
import type { DueWatch } from "@/lib/store/types";

/** A run that takes longer than this is abandoned and recorded as failed. */
const REFRESH_TIMEOUT_MS = 8 * 60_000;

export interface RefreshResult {
  planId: string;
  company: string;
  ok: boolean;
  version?: number;
  /** New evidence compared with the version before this refresh: new sources plus changed verified figures. */
  changes?: number;
  error?: string;
}

async function refreshOne(due: DueWatch): Promise<RefreshResult> {
  const base = { planId: due.planId, company: due.company };
  try {
    const graph = await getGraph();
    const stream = await graph.stream(
      { ...RESET_INPUT, userInput: `Refresh the research on ${due.company}. Goal: ${due.goal}` },
      {
        configurable: {
          // Same namespacing as the chat route: owner id first, then the plan's own session.
          thread_id: `${due.ownerId}:${due.threadId}`,
          owner_id: due.ownerId,
          session_id: due.threadId,
          refresh_of: due.planId,
          refresh_company: due.company,
          refresh_goal: due.goal,
        },
        streamMode: "custom",
        signal: AbortSignal.timeout(REFRESH_TIMEOUT_MS),
        runName: "account-planner-refresh",
        tags: ["account-planner", "scheduled"],
        metadata: { app: "account-planner-web", scheduled: true },
      },
    );

    let saved = false;
    let error: string | undefined;
    for await (const ev of stream as AsyncIterable<AgentEvent>) {
      if (ev.type === "plan") saved = true;
      else if (ev.type === "error") error = ev.message;
    }
    if (!saved) throw new Error(error ?? "The refresh finished without producing a plan.");

    const current = await getPlan(due.planId, due.ownerId);
    const previous = current ? await getPreviousPlan(due.planId, due.ownerId) : null;
    // What gets recorded and shown as "new" is evidence (new sources, changed verified figures), not the raw count of
    // differing sentences, which mostly measures how much the model reworded between runs.
    const changes = current && previous ? diffPlans({ plan: previous.plan, charts: previous.charts }, { plan: current.plan, charts: current.charts }).evidence : 0;
    return { ...base, ok: true, version: current?.plan.version, changes };
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { ...base, ok: false, error: message };
  }
}

const g = globalThis as unknown as { __refreshRunning?: boolean };

/** True while a batch is running in this process. The route refuses to start a second one on top of it. */
export const refreshRunning = () => !!g.__refreshRunning;

/**
 * Claims up to `limit` due plans and refreshes them one after another (sequentially, to stay inside model rate
 * limits). Every claimed plan gets its outcome recorded, whether it worked or not.
 */
export async function runDueRefreshes(limit: number, now: Date = new Date()): Promise<RefreshResult[]> {
  g.__refreshRunning = true;
  try {
    const store = await planStore();
    const due = await store.claimDueWatches(now, limit);
    const results: RefreshResult[] = [];
    for (const d of due) {
      const r = await refreshOne(d);
      results.push(r);
      await store.finishWatch(d.planId, { ok: r.ok, error: r.error, changes: r.changes }, new Date());
    }
    return results;
  } finally {
    g.__refreshRunning = false;
  }
}
