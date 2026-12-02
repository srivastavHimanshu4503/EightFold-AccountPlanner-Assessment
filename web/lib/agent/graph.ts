/**
 * The research agent as a LangGraph state machine.
 *
 *   START → route ─┬─ NEW_COMPANY / SECTION_UPDATE → plan_queries ─┬→ search → scrape ─┐
 *                  │                                                └→ financials ──────┤
 *                  │                                                                    ▼
 *                  │            synthesize → critic ─┬─ weak sections → refine ─┐
 *                  │                                 └──────────────────────────┴→ visualize → finalize → END
 *                  ├─ FOLLOWUP ──→ agent ⇄ tools (≤4 rounds) → remember → END
 *                  ├─ COMPARE  ──→ compare → END
 *                  └─ OTHER    ──→ reply → END
 */
import fs from "node:fs";
import path from "node:path";
import { END, START, StateGraph } from "@langchain/langgraph";
import { PostgresSaver } from "@langchain/langgraph-checkpoint-postgres";
import { SqliteSaver } from "@langchain/langgraph-checkpoint-sqlite";
import { env } from "@/lib/env";
import { pgPool, withSetupLock } from "@/lib/pg";
import { DATA_DIR } from "@/lib/paths";
import { AgentState } from "./state";
import {
  afterAgent,
  afterCritic,
  afterRoute,
  agentNode,
  compareNode,
  criticNode,
  finalizeNode,
  financialsNode,
  planQueriesNode,
  refineNode,
  rememberNode,
  replyNode,
  routeNode,
  scrapeNode,
  searchNode,
  synthesizeNode,
  toolsNode,
  visualizeNode,
} from "./nodes";

/** Conversation memory: Postgres when DATABASE_URL is set (shared by every instance), otherwise a local SQLite file. */
async function makeCheckpointer(): Promise<PostgresSaver | SqliteSaver> {
  if (env.databaseUrl) {
    const pool = pgPool();
    const saver = new PostgresSaver(pool);
    await withSetupLock(pool, () => saver.setup());
    return saver;
  }
  if (env.onVercel) throw new Error("On Vercel the file system is not kept, so set DATABASE_URL (Postgres) for conversation memory.");
  fs.mkdirSync(DATA_DIR, { recursive: true });
  return SqliteSaver.fromConnString(path.join(DATA_DIR, "checkpoints.db"));
}

async function build() {
  const checkpointer = await makeCheckpointer();

  return new StateGraph(AgentState)
    .addNode("route", routeNode)
    .addNode("plan_queries", planQueriesNode)
    .addNode("search", searchNode)
    .addNode("scrape", scrapeNode)
    .addNode("financials", financialsNode)
    .addNode("synthesize", synthesizeNode)
    .addNode("critic", criticNode)
    .addNode("refine", refineNode)
    .addNode("visualize", visualizeNode)
    .addNode("finalize", finalizeNode)
    .addNode("agent", agentNode)
    .addNode("tools", toolsNode)
    .addNode("remember", rememberNode)
    .addNode("compare", compareNode)
    .addNode("reply", replyNode)
    .addEdge(START, "route")
    .addConditionalEdges("route", afterRoute, ["plan_queries", "agent", "compare", "reply"])
    // fan-out: web research and market data run in parallel
    .addEdge("plan_queries", "search")
    .addEdge("plan_queries", "financials")
    .addEdge("search", "scrape")
    // fan-in: synthesis waits for both branches
    .addEdge(["scrape", "financials"], "synthesize")
    .addEdge("synthesize", "critic")
    .addConditionalEdges("critic", afterCritic, ["refine", "visualize"])
    .addEdge("refine", "visualize")
    .addEdge("visualize", "finalize")
    .addEdge("finalize", END)
    // follow-up Q&A agent loop
    .addConditionalEdges("agent", afterAgent, ["tools", "remember"])
    .addEdge("tools", "agent")
    .addEdge("remember", END)
    .addEdge("compare", END)
    .addEdge("reply", END)
    .compile({ checkpointer });
}

type Graph = Awaited<ReturnType<typeof build>>;
const g = globalThis as unknown as { __agentGraph?: Promise<Graph> };

/** One compiled graph per server process (survives Next.js hot reloads). A failed start is retried on the next call. */
export function getGraph(): Promise<Graph> {
  if (!g.__agentGraph) {
    g.__agentGraph = build().catch((err) => {
      g.__agentGraph = undefined;
      throw err;
    });
  }
  return g.__agentGraph;
}
