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
import { SqliteSaver } from "@langchain/langgraph-checkpoint-sqlite";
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

function build() {
  fs.mkdirSync(DATA_DIR, { recursive: true });
  const checkpointer = SqliteSaver.fromConnString(path.join(DATA_DIR, "checkpoints.db"));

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

type Graph = ReturnType<typeof build>;
const g = globalThis as unknown as { __agentGraph?: Graph };

/** One compiled graph per server process (survives Next.js hot reloads). */
export function getGraph(): Graph {
  return (g.__agentGraph ??= build());
}
