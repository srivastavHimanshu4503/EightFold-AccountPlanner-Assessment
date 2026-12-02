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

export interface Health {
  access?: { required: boolean };
  storage?: { backend: "sqlite" | "postgres"; reachable?: boolean; error?: string };
  schedule?: { available: boolean };
  search?: { order: string[]; providers: Record<string, { configured: boolean; tripped: boolean; reason?: string }> };
  providers: { id: string; role: string; configured: boolean; model: string; tripped: boolean; lastError?: string }[];
  routing: { fast: { provider: string; model: string } | null; deep: { provider: string; model: string } | null };
}

export const PROVIDER_LABEL: Record<string, string> = {
  gemini: "Gemini",
  nvidia: "DeepSeek · NVIDIA",
  groq: "Groq",
};
