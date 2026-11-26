import type { NodeId } from "@/lib/schemas";

export interface RunNode {
  key: number;
  id: NodeId;
  status: "running" | "done" | "error";
  ms?: number;
  provider?: string;
  model?: string;
  detail?: string;
}

export interface RunTrace {
  nodes: RunNode[];
  logs: { node: NodeId; text: string }[];
  startedAt: number;
  endedAt?: number;
}

export type ChatMessage =
  | { id: string; role: "user"; text: string; voice?: boolean }
  | { id: string; role: "assistant"; text: string; streaming?: boolean; error?: boolean; run?: RunTrace; planId?: string };

export const NODE_LABEL: Record<NodeId, string> = {
  route: "Understand request",
  plan_queries: "Plan research",
  search: "Search the web",
  scrape: "Read pages",
  financials: "Fetch market data",
  synthesize: "Synthesize plan",
  critic: "Review quality",
  refine: "Refine weak sections",
  visualize: "Build charts",
  finalize: "Save plan",
  agent: "Reason",
  tools: "Use tools",
  compare: "Compare companies",
  reply: "Reply",
};

export const PROVIDER_LABEL: Record<string, string> = {
  gemini: "Gemini",
  nvidia: "DeepSeek · NVIDIA",
  groq: "Groq",
};
