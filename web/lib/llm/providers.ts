/**
 * Multi-provider LLM layer.
 *
 *   fast role  -> Gemini 2.5 Flash first   (routing, query planning, critic, follow-up agent)
 *   deep role  -> DeepSeek on NVIDIA first (account-plan synthesis, comparisons)
 *   Groq (gpt-oss-120b) is the fallback for both.
 *
 * A provider that errors is "tripped" for a while so later calls skip it instead of
 * paying the timeout again. Order can be overridden with FAST_ORDER / DEEP_ORDER.
 */
import { ChatOpenAI } from "@langchain/openai";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { ChatGroq } from "@langchain/groq";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import {
  AIMessage,
  AIMessageChunk,
  HumanMessage,
  SystemMessage,
  type BaseMessage,
} from "@langchain/core/messages";
import { concat } from "@langchain/core/utils/stream";
import type { StructuredToolInterface } from "@langchain/core/tools";
import type { z } from "zod";
import { env, type ModelRole, type ProviderId } from "@/lib/env";
import { completedFields } from "./partial-json";

export interface LLMMeta {
  provider: ProviderId;
  model: string;
  ms: number;
}

// ── Circuit breaker ─────────────────────────────────────────────────────────

type Breaker = Map<ProviderId, { until: number; reason: string }>;
const g = globalThis as unknown as { __llmBreaker?: Breaker };
const breaker: Breaker = (g.__llmBreaker ??= new Map());

function errorText(err: unknown): string {
  if (err instanceof Error) return err.message.slice(0, 300);
  return String(err).slice(0, 300);
}

export function tripProvider(id: ProviderId, err: unknown) {
  const msg = errorText(err);
  // Bad key / retired model / permission problems will not fix themselves quickly.
  const permanent = /\b(401|403|404)\b|api key|permission|not found|deprecat|retired|invalid.*key|unauthor/i.test(msg);
  const rateLimited = /\b429\b|rate.?limit|quota|resource.?exhausted/i.test(msg);
  const ms = permanent ? 10 * 60_000 : rateLimited ? 60_000 : 30_000;
  breaker.set(id, { until: Date.now() + ms, reason: msg });
}

export function providerState(id: ProviderId): { configured: boolean; tripped: boolean; reason?: string; model: string } {
  const entry = breaker.get(id);
  const tripped = !!entry && entry.until > Date.now();
  return {
    configured: isConfigured(id),
    tripped,
    reason: tripped ? entry!.reason : undefined,
    model: modelName(id),
  };
}

export function resetBreaker() {
  breaker.clear();
}

export function isConfigured(id: ProviderId): boolean {
  if (id === "gemini") return !!env.googleKey;
  if (id === "nvidia") return !!env.nvidiaKey;
  return !!env.groqKey;
}

export function modelName(id: ProviderId): string {
  if (id === "gemini") return env.geminiModel;
  if (id === "nvidia") return env.nvidiaModel;
  return env.groqModel;
}

// ── Model factory ───────────────────────────────────────────────────────────

interface BuildOpts {
  temperature?: number;
  maxTokens?: number;
  json?: boolean;
}

function build(id: ProviderId, o: BuildOpts = {}): BaseChatModel {
  const temperature = o.temperature ?? 0.2;
  if (id === "gemini") {
    return new ChatGoogleGenerativeAI({
      model: env.geminiModel,
      apiKey: env.googleKey,
      temperature,
      maxOutputTokens: o.maxTokens,
      json: o.json,
      maxRetries: 0,
    });
  }
  if (id === "nvidia") {
    return new ChatOpenAI({
      model: env.nvidiaModel,
      apiKey: env.nvidiaKey,
      configuration: { baseURL: env.nvidiaBaseUrl },
      temperature,
      maxTokens: o.maxTokens,
      maxRetries: 0,
    });
  }
  return new ChatGroq({
    model: env.groqModel,
    apiKey: env.groqKey,
    ...(env.groqBaseUrl ? { baseUrl: env.groqBaseUrl } : {}),
    temperature,
    maxTokens: o.maxTokens,
    // gpt-oss is a reasoning model; keep reasoning short so latency stays low.
    reasoningEffort: "low",
    maxRetries: 0,
  });
}

function chain(role: ModelRole): ProviderId[] {
  const available = env.order(role).filter((id) => isConfigured(id) && !providerState(id).tripped);
  if (available.length) return available;
  // Everything configured is tripped: try them anyway rather than failing immediately.
  const configured = env.order(role).filter(isConfigured);
  if (configured.length) return configured;
  throw new Error(
    "No LLM provider is configured. Set at least one of GROQ_API_KEY, GOOGLE_API_KEY, NVIDIA_API_KEY in web/.env.local.",
  );
}

/** Which provider would serve this role right now (for UI display). */
export function plannedProvider(role: ModelRole): { provider: ProviderId; model: string } | null {
  try {
    const id = chain(role)[0];
    return { provider: id, model: modelName(id) };
  } catch {
    return null;
  }
}

// ── Text helpers ────────────────────────────────────────────────────────────

export function contentToText(content: unknown): string {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((b) => {
        if (typeof b === "string") return b;
        if (b && typeof b === "object" && "text" in b && typeof (b as { text: unknown }).text === "string") {
          return (b as { text: string }).text;
        }
        return "";
      })
      .join("");
  }
  return "";
}

/** Remove reasoning blocks some models (DeepSeek, gpt-oss) leak into content. */
export function stripThinking(text: string): string {
  return text.replace(/<think>[\s\S]*?<\/think>/gi, "").replace(/<\/?think>/gi, "").trim();
}

export function extractJson(raw: string): unknown {
  const text = stripThinking(raw);
  const fenced = text.match(/```(?:json)?\s*([\s\S]*?)```/i);
  const candidates = [fenced?.[1], text].filter((s): s is string => !!s);
  for (const c of candidates) {
    const start = c.indexOf("{");
    const end = c.lastIndexOf("}");
    if (start === -1 || end <= start) continue;
    const body = c.slice(start, end + 1);
    try {
      return JSON.parse(body);
    } catch {
      try {
        // Common model slip: trailing commas.
        return JSON.parse(body.replace(/,\s*([}\]])/g, "$1"));
      } catch {
        /* try next candidate */
      }
    }
  }
  throw new Error("Model did not return parseable JSON.");
}

// ── Structured (JSON) call with fallback ────────────────────────────────────

export interface JsonCall<T> {
  role: ModelRole;
  system: string;
  user: string;
  schema: z.ZodType<T>;
  maxTokens?: number;
  temperature?: number;
  timeoutMs?: number;
  /**
   * Streaming mode. When set, the first attempt on each provider streams the reply and calls this once for every
   * top-level field as soon as its value is complete (each key at most once per provider attempt).
   * The returned result is still the fully validated object, exactly as without streaming.
   */
  onField?: (key: string, value: unknown) => void;
  /** Called when a provider fails after fields were already reported, so the caller can discard them. */
  onReset?: () => void;
}

/** Reads a streamed reply to the end, reporting each newly completed field. Throws like invoke() would. */
async function streamReply(model: BaseChatModel, messages: BaseMessage[], timeout: number, onField: (k: string, v: unknown) => void): Promise<{ text: string }> {
  const signal = AbortSignal.timeout(timeout);
  let text = "";
  const seen = new Set<string>();
  let scannedAt = 0;
  for await (const chunk of await model.stream(messages, { signal })) {
    text += contentToText(chunk.content);
    // Re-scanning a long reply on every tiny chunk would be wasteful; every ~200 new characters is plenty smooth.
    if (text.length - scannedAt < 200) continue;
    scannedAt = text.length;
    for (const [k, v] of Object.entries(completedFields(text))) {
      if (!seen.has(k)) {
        seen.add(k);
        onField(k, v);
      }
    }
  }
  for (const [k, v] of Object.entries(completedFields(text))) {
    if (!seen.has(k)) {
      seen.add(k);
      onField(k, v);
    }
  }
  return { text };
}

export async function callJson<T>(opts: JsonCall<T>): Promise<{ data: T; meta: LLMMeta }> {
  const timeout = opts.timeoutMs ?? (opts.role === "deep" ? 120_000 : 40_000);
  const failures: string[] = [];

  for (const id of chain(opts.role)) {
    const started = Date.now();
    let userMsg = opts.user;
    let rateLimitWaits = 0;
    let shown = 0; // fields already reported to the caller from this provider (counted as they stream)
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        const model = build(id, { temperature: opts.temperature, maxTokens: opts.maxTokens, json: id === "gemini" });
        const messages = [new SystemMessage(opts.system), new HumanMessage(userMsg)];
        let raw: string;
        if (opts.onField && attempt === 0 && !shown) {
          raw = (
            await streamReply(model, messages, timeout, (k, v) => {
              shown++;
              opts.onField!(k, v);
            })
          ).text;
        } else {
          raw = contentToText((await model.invoke(messages, { signal: AbortSignal.timeout(timeout) })).content);
        }
        const json = extractJson(raw);
        let parsed = opts.schema.safeParse(json);
        if (!parsed.success) {
          // Models sometimes wrap the object ({"plan": {...}}); accept that shape too.
          const inner = unwrapSingleKey(json);
          if (inner !== json) {
            const retry = opts.schema.safeParse(inner);
            if (retry.success) parsed = retry;
          }
        }
        if (parsed.success) {
          return { data: parsed.data, meta: { provider: id, model: modelName(id), ms: Date.now() - started } };
        }
        // Ask once for a repair on the same provider before giving up on it.
        const issues = parsed.error.issues.slice(0, 5).map((i) => `${i.path.join(".")}: ${i.message}`).join("; ");
        console.warn(`[llm] ${id} reply failed validation (attempt ${attempt + 1}): ${issues} | keys: ${Object.keys((json as Record<string, unknown>) ?? {}).slice(0, 12).join(",")} | head: ${raw.replace(/\s+/g, " ").slice(0, 160)}`);
        if (attempt === 0) {
          userMsg = `${opts.user}\n\nYour previous reply failed validation (${issues}). Reply again with ONLY a valid JSON object that matches the schema.`;
          continue;
        }
        failures.push(`${id}: invalid output (${issues})`);
        break;
      } catch (err) {
        // Short rate-limit windows (common on free tiers) are worth waiting out once.
        const wait = rateLimitWaitMs(err);
        if (wait !== null && rateLimitWaits < 2) {
          rateLimitWaits++;
          await new Promise((r) => setTimeout(r, wait));
          attempt--; // a wait does not consume a repair attempt
          continue;
        }
        failures.push(`${id}: ${errorText(err)}`);
        tripProvider(id, err);
        break; // network/auth/timeouts: go straight to the next provider
      }
    }
    // This provider is done for. Anything it showed the user would now be replaced by the next one.
    if (shown) opts.onReset?.();
  }
  throw new Error(`All LLM providers failed. ${failures.join(" | ")}`);
}

/** If a reply is `{"plan": {...}}` (one key holding an object), return the inner object; otherwise the input. */
export function unwrapSingleKey(value: unknown): unknown {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    const entries = Object.entries(value as Record<string, unknown>);
    if (entries.length === 1) {
      const [, inner] = entries[0];
      if (inner && typeof inner === "object" && !Array.isArray(inner)) return inner;
    }
  }
  return value;
}

/** Parses "Please try again in 6.6s" / "in 850ms" from a 429 and returns ms to wait (max 30s), else null. */
export function rateLimitWaitMs(err: unknown): number | null {
  const msg = err instanceof Error ? err.message : String(err);
  if (!/\b429\b|rate.?limit/i.test(msg)) return null;
  const m = msg.match(/try again in\s+(?:(\d+)m)?\s*([\d.]+)\s*(ms|s)\b/i);
  if (!m) return 8_000;
  const base = Number(m[2]) * (m[3].toLowerCase() === "ms" ? 1 : 1000);
  const total = base + (m[1] ? Number(m[1]) * 60_000 : 0) + 500;
  return total <= 30_000 ? total : null;
}

// ── Tool-calling step with token streaming ──────────────────────────────────

/** Plain text completion with provider fallback. */
export async function callText(opts: {
  role: ModelRole;
  system: string;
  user: string;
  maxTokens?: number;
  timeoutMs?: number;
}): Promise<{ text: string; meta: LLMMeta }> {
  const failures: string[] = [];
  for (const id of chain(opts.role)) {
    const started = Date.now();
    for (let tries = 0; tries < 3; tries++) {
      try {
        const res = await build(id, { temperature: 0.3, maxTokens: opts.maxTokens }).invoke(
          [new SystemMessage(opts.system), new HumanMessage(opts.user)],
          { signal: AbortSignal.timeout(opts.timeoutMs ?? 40_000) },
        );
        const text = stripThinking(contentToText(res.content));
        if (!text) throw new Error("Empty response.");
        return { text, meta: { provider: id, model: modelName(id), ms: Date.now() - started } };
      } catch (err) {
        const wait = rateLimitWaitMs(err);
        if (wait !== null && tries < 2) {
          await new Promise((r) => setTimeout(r, wait));
          continue;
        }
        failures.push(`${id}: ${errorText(err)}`);
        tripProvider(id, err);
        break;
      }
    }
  }
  throw new Error(`All LLM providers failed. ${failures.join(" | ")}`);
}

export async function streamWithTools(opts: {
  role: ModelRole;
  messages: BaseMessage[];
  tools: StructuredToolInterface[];
  onToken: (text: string) => void;
  timeoutMs?: number;
}): Promise<{ message: AIMessage; meta: LLMMeta }> {
  const timeout = opts.timeoutMs ?? 60_000;
  const failures: string[] = [];

  for (const id of chain(opts.role)) {
    const started = Date.now();
    let emitted = false;
    for (let tries = 0; tries < 3; tries++) {
      try {
        const base = build(id, { temperature: 0.2 });
        const model = opts.tools.length && base.bindTools ? base.bindTools(opts.tools) : base;
        const stream = await model.stream(opts.messages, { signal: AbortSignal.timeout(timeout) });
        let acc: AIMessageChunk | undefined;
        let inThink = false;
        for await (const chunk of stream) {
          acc = acc ? concat(acc, chunk) : chunk;
          let piece = contentToText(chunk.content);
          if (!piece) continue;
          // Hide <think> blocks from the live token stream.
          if (piece.includes("<think>")) inThink = true;
          if (inThink) {
            if (piece.includes("</think>")) {
              inThink = false;
              piece = piece.split("</think>").pop() ?? "";
            } else continue;
          }
          if (piece) {
            emitted = true;
            opts.onToken(piece);
          }
        }
        if (!acc) throw new Error("Empty response from model.");
        const message = new AIMessage({
          content: stripThinking(contentToText(acc.content)),
          tool_calls: acc.tool_calls ?? [],
        });
        return { message, meta: { provider: id, model: modelName(id), ms: Date.now() - started } };
      } catch (err) {
        const wait = rateLimitWaitMs(err);
        if (wait !== null && tries < 2 && !emitted) {
          await new Promise((r) => setTimeout(r, wait));
          continue;
        }
        failures.push(`${id}: ${errorText(err)}`);
        tripProvider(id, err);
        if (emitted) throw err; // already showed partial text; do not double-answer
        break;
      }
    }
  }
  throw new Error(`All LLM providers failed. ${failures.join(" | ")}`);
}

/** One-shot health probe used by /api/health?probe=1. */
export async function probeProvider(id: ProviderId): Promise<{ ok: boolean; ms: number; error?: string }> {
  const started = Date.now();
  try {
    const model = build(id, { temperature: 0, maxTokens: 400 });
    await model.invoke([new HumanMessage("Reply with the single word: ok")], { signal: AbortSignal.timeout(25_000) });
    return { ok: true, ms: Date.now() - started };
  } catch (err) {
    return { ok: false, ms: Date.now() - started, error: errorText(err) };
  }
}
