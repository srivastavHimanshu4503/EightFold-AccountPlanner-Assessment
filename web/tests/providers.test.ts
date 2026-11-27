import http from "node:http";
import type { AddressInfo } from "node:net";
import { z } from "zod";
import { tool } from "@langchain/core/tools";
import { HumanMessage } from "@langchain/core/messages";
import { afterAll, afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { callJson, callText, plannedProvider, providerState, resetBreaker, streamWithTools } from "@/lib/llm/providers";

// ── Local servers that speak the OpenAI chat-completions protocol ───────────

interface Recorded { url: string; auth: string; body: { model?: string; stream?: boolean; messages?: unknown[]; tools?: unknown[] } }
type Responder = (req: Recorded, n: number) => { status?: number; json?: unknown; sse?: unknown[] };

const servers: http.Server[] = [];
function mock(responder: Responder) {
  const seen: Recorded[] = [];
  const server = http.createServer((req, res) => {
    let raw = "";
    req.on("data", (c) => (raw += c));
    req.on("end", () => {
      const rec: Recorded = { url: req.url ?? "", auth: String(req.headers.authorization ?? ""), body: raw ? JSON.parse(raw) : {} };
      seen.push(rec);
      const out = responder(rec, seen.length);
      if (out.sse) {
        res.writeHead(200, { "content-type": "text/event-stream" });
        for (const chunk of out.sse) res.write(`data: ${JSON.stringify(chunk)}\n\n`);
        res.end("data: [DONE]\n\n");
      } else {
        res.writeHead(out.status ?? 200, { "content-type": "application/json" });
        res.end(JSON.stringify(out.json ?? {}));
      }
    });
  });
  servers.push(server);
  return new Promise<{ url: string; seen: Recorded[] }>((resolve) =>
    server.listen(0, "127.0.0.1", () => resolve({ url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, seen })),
  );
}

const completion = (content: string, extra: Record<string, unknown> = {}) => ({
  id: "x", object: "chat.completion", created: 1, model: "m",
  choices: [{ index: 0, finish_reason: "stop", message: { role: "assistant", content, ...extra } }],
  usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
});
const chunk = (delta: Record<string, unknown>, finish: string | null = null) => ({
  id: "x", object: "chat.completion.chunk", created: 1, model: "m", choices: [{ index: 0, delta, finish_reason: finish }],
});

const schema = z.object({ verdict: z.string(), n: z.coerce.number() });
const ask = (role: "fast" | "deep" = "deep") => callJson({ role, schema, system: "Return JSON.", user: "go" });

beforeEach(() => {
  resetBreaker();
  vi.stubEnv("NVIDIA_API_KEY", "nvapi-test");
  vi.stubEnv("NVIDIA_MODEL", "deepseek-ai/deepseek-v4-flash");
  vi.stubEnv("GROQ_API_KEY", "gsk-test");
  vi.stubEnv("GROQ_MODEL", "openai/gpt-oss-120b");
});
afterEach(() => vi.unstubAllEnvs());
afterAll(() => Promise.all(servers.map((s) => new Promise((r) => s.close(r)))));

describe("provider selection", () => {
  it("routes deep work to DeepSeek on NVIDIA and fast work to Gemini when both are configured", () => {
    vi.stubEnv("GOOGLE_API_KEY", "g-test");
    expect(plannedProvider("deep")).toMatchObject({ provider: "nvidia", model: "deepseek-ai/deepseek-v4-flash" });
    expect(plannedProvider("fast")).toMatchObject({ provider: "gemini" });
  });

  it("skips providers that have no key", () => {
    vi.stubEnv("NVIDIA_API_KEY", "");
    expect(plannedProvider("deep")?.provider).toBe("groq");
    expect(plannedProvider("fast")?.provider).toBe("groq");
  });

  it("honours FAST_ORDER and DEEP_ORDER", () => {
    vi.stubEnv("DEEP_ORDER", "groq,nvidia");
    expect(plannedProvider("deep")?.provider).toBe("groq");
  });

  it("reports nothing planned, and callJson explains why, when no key is set", async () => {
    vi.stubEnv("NVIDIA_API_KEY", "");
    vi.stubEnv("GROQ_API_KEY", "");
    expect(plannedProvider("deep")).toBeNull();
    await expect(ask()).rejects.toThrow(/No LLM provider is configured/);
  });
});

describe("structured output from DeepSeek-style replies", () => {
  it("sends the configured model and bearer token, and parses fenced JSON after a <think> block", async () => {
    const nv = await mock(() => ({ json: completion('<think>I should answer {"verdict": "no"}</think>\nSure:\n```json\n{"verdict": "deepseek-ok", "n": "7",}\n```') }));
    vi.stubEnv("NVIDIA_BASE_URL", nv.url);
    const { data, meta } = await ask();
    expect(data).toEqual({ verdict: "deepseek-ok", n: 7 });
    expect(meta).toMatchObject({ provider: "nvidia", model: "deepseek-ai/deepseek-v4-flash" });
    expect(nv.seen[0].auth).toBe("Bearer nvapi-test");
    expect(nv.seen[0].body.model).toBe("deepseek-ai/deepseek-v4-flash");
  });

  it("accepts a reply wrapped in a single key", async () => {
    const nv = await mock(() => ({ json: completion('{"plan": {"verdict": "wrapped", "n": 1}}') }));
    vi.stubEnv("NVIDIA_BASE_URL", nv.url);
    expect((await ask()).data.verdict).toBe("wrapped");
  });

  it("asks the same provider to repair an invalid reply once, then succeeds", async () => {
    const nv = await mock((_r, n) => ({ json: completion(n === 1 ? '{"verdict": 123}' : '{"verdict": "fixed", "n": 2}') }));
    vi.stubEnv("NVIDIA_BASE_URL", nv.url);
    expect((await ask()).data.verdict).toBe("fixed");
    expect(nv.seen).toHaveLength(2);
    expect(JSON.stringify(nv.seen[1].body.messages)).toMatch(/failed validation/);
  });
});

describe("fallback and the circuit breaker", () => {
  it("falls back to Groq when NVIDIA is down, then stops sending traffic to the dead provider", async () => {
    const nv = await mock(() => ({ status: 503, json: { error: { message: "upstream unavailable" } } }));
    const gq = await mock(() => ({ json: completion('{"verdict": "from-groq", "n": 1}') }));
    vi.stubEnv("NVIDIA_BASE_URL", nv.url);
    vi.stubEnv("GROQ_BASE_URL", gq.url);

    const first = await ask();
    expect(first.meta.provider).toBe("groq");
    expect(first.data.verdict).toBe("from-groq");
    expect(providerState("nvidia").tripped).toBe(true);

    const hitsBefore = nv.seen.length;
    expect((await ask()).meta.provider).toBe("groq");
    expect(nv.seen.length).toBe(hitsBefore); // skipped, no wasted round trip
  });

  it("treats a bad key as long-lived failure and recovers after the breaker is reset", async () => {
    const nv = await mock(() => ({ status: 401, json: { error: { message: "401 invalid api key" } } }));
    const gq = await mock(() => ({ json: completion('{"verdict": "ok", "n": 1}') }));
    vi.stubEnv("NVIDIA_BASE_URL", nv.url);
    vi.stubEnv("GROQ_BASE_URL", gq.url);
    await ask();
    expect(providerState("nvidia").tripped).toBe(true);
    resetBreaker();
    expect(providerState("nvidia").tripped).toBe(false);
  });

  it("waits out a short rate limit and retries the same provider", async () => {
    const nv = await mock((_r, n) =>
      n === 1
        ? { status: 429, json: { error: { message: "Rate limit reached. Please try again in 100ms." } } }
        : { json: completion('{"verdict": "after-wait", "n": 1}') },
    );
    vi.stubEnv("NVIDIA_BASE_URL", nv.url);
    const t = Date.now();
    const { data, meta } = await ask();
    expect(data.verdict).toBe("after-wait");
    expect(meta.provider).toBe("nvidia");
    expect(nv.seen).toHaveLength(2);
    expect(Date.now() - t).toBeGreaterThanOrEqual(500);
  });

  it("reports every provider's failure when all of them fail", async () => {
    const nv = await mock(() => ({ status: 500, json: { error: { message: "boom-nvidia" } } }));
    const gq = await mock(() => ({ status: 500, json: { error: { message: "boom-groq" } } }));
    vi.stubEnv("NVIDIA_BASE_URL", nv.url);
    vi.stubEnv("GROQ_BASE_URL", gq.url);
    const err = await ask().catch((e: Error) => e);
    expect((err as Error).message).toMatch(/All LLM providers failed/);
    expect((err as Error).message).toMatch(/nvidia/);
    expect((err as Error).message).toMatch(/groq/);
  });

  it("callText also falls back", async () => {
    const nv = await mock(() => ({ status: 503, json: {} }));
    const gq = await mock(() => ({ json: completion("plain answer") }));
    vi.stubEnv("NVIDIA_BASE_URL", nv.url);
    vi.stubEnv("GROQ_BASE_URL", gq.url);
    expect((await callText({ role: "deep", system: "s", user: "u" })).text).toBe("plain answer");
  });
});

describe("streaming a structured reply field by field", () => {
  const plan = { company_overview: "Acme builds payment software for enterprises.", competitors: [{ name: "Rival" }], pain_points: ["One", "Two"], confidence: { company_overview: { level: "HIGH" } } };
  const planSchema = z.object({ company_overview: z.string(), competitors: z.array(z.object({ name: z.string() })), pain_points: z.array(z.string()), confidence: z.record(z.string(), z.any()) });
  /** Like a real server: answers a stream:true request with SSE and anything else with plain JSON. */
  const either = (reply: string) => (r: Recorded) => (r.body.stream ? { sse: [...chunked(reply), chunk({}, "stop")] } : { json: completion(reply) });
  /** Splits a reply into small SSE chunks (about 40 characters each) so fields complete at different times. */
  const chunked = (text: string) => Array.from({ length: Math.ceil(text.length / 40) }, (_, i) => chunk({ ...(i === 0 ? { role: "assistant" } : {}), content: text.slice(i * 40, i * 40 + 40) }));

  it("reports each field once, in order, before the reply has finished, and returns the same data", async () => {
    const reply = "<think>planning</think>```json\n" + JSON.stringify(plan, null, 2) + "\n```";
    const nv = await mock(() => ({ sse: [...chunked(reply), chunk({}, "stop")] }));
    vi.stubEnv("NVIDIA_BASE_URL", nv.url);
    const fields: string[] = [];
    const seenAt: number[] = [];
    let chunksSeen = 0;
    const result = await callJson({ role: "deep", schema: planSchema, system: "s", user: "u", onField: (k) => { fields.push(k); seenAt.push(chunksSeen++); } });
    expect(fields).toEqual(["company_overview", "competitors", "pain_points", "confidence"]);
    expect(result.data).toEqual(plan);
    expect(result.meta.provider).toBe("nvidia");
    expect(nv.seen[0].body.stream).toBe(true);
    expect(nv.seen).toHaveLength(1); // one streamed request, no second call
  });

  it("gives the same result with and without streaming", async () => {
    const reply = JSON.stringify(plan);
    const a = await mock(() => ({ json: completion(reply) }));
    const b = await mock(() => ({ sse: [...chunked(reply), chunk({}, "stop")] }));
    vi.stubEnv("NVIDIA_BASE_URL", a.url);
    const plain = await callJson({ role: "deep", schema: planSchema, system: "s", user: "u" });
    vi.stubEnv("NVIDIA_BASE_URL", b.url);
    const streamed = await callJson({ role: "deep", schema: planSchema, system: "s", user: "u", onField: () => undefined });
    expect(streamed.data).toEqual(plain.data);
    expect(a.seen[0].body.stream).toBeFalsy();
  });

  it("falls back and tells the caller to discard what it showed when a provider drops mid-stream", async () => {
    // NVIDIA sends the first field then the connection dies.
    const dying = http.createServer((_req, res) => {
      res.writeHead(200, { "content-type": "text/event-stream" });
      // Enough text (>200 chars, which is how often the reader re-scans) that "company_overview" is complete and reported,
      // then a second field that is cut off mid-way when the connection dies.
      const finished = `{"company_overview": "${"A fully written overview from the first provider. ".repeat(6)}", `;
      res.write(`data: ${JSON.stringify(chunk({ role: "assistant", content: finished }))}\n\n`);
      res.write(`data: ${JSON.stringify(chunk({ content: `"competitors": [{"name": "Half-wri` }))}\n\n`);      setTimeout(() => res.destroy(), 60);
    });
    servers.push(dying);
    await new Promise<void>((r) => dying.listen(0, "127.0.0.1", r));
    const gq = await mock(either(JSON.stringify(plan)));
    vi.stubEnv("NVIDIA_BASE_URL", `http://127.0.0.1:${(dying.address() as AddressInfo).port}`);
    vi.stubEnv("GROQ_BASE_URL", gq.url);

    const events: string[] = [];
    const result = await callJson({
      role: "deep", schema: planSchema, system: "s", user: "u",
      onField: (k) => events.push(`field:${k}`),
      onReset: () => events.push("reset"),
    });
    expect(result.meta.provider).toBe("groq");
    expect(result.data).toEqual(plan);
    expect(events).toContain("field:company_overview");
    expect(events.indexOf("reset"), `events were ${JSON.stringify(events)}`).toBeGreaterThan(events.indexOf("field:company_overview")); // reset comes after what it discards
    expect(events.filter((e) => e === "reset")).toHaveLength(1);
  });

  it("does not signal a reset when a provider fails before showing anything", async () => {
    const nv = await mock(() => ({ status: 503, json: { error: { message: "down" } } }));
    const gq = await mock(either(JSON.stringify(plan)));
    vi.stubEnv("NVIDIA_BASE_URL", nv.url);
    vi.stubEnv("GROQ_BASE_URL", gq.url);
    const events: string[] = [];
    await callJson({ role: "deep", schema: planSchema, system: "s", user: "u", onField: (k) => events.push(k), onReset: () => events.push("reset") });
    expect(events).not.toContain("reset");
  });

  it("repairs an invalid streamed reply without re-showing fields", async () => {
    const bad = JSON.stringify({ ...plan, pain_points: "should be a list but we coerce nothing here", competitors: "nope" });
    const nv = await mock((_r, n) => (n === 1 ? { sse: [...chunked(bad), chunk({}, "stop")] } : { json: completion(JSON.stringify(plan)) }));
    vi.stubEnv("NVIDIA_BASE_URL", nv.url);
    const fields: string[] = [];
    const result = await callJson({ role: "deep", schema: planSchema, system: "s", user: "u", onField: (k) => fields.push(k) });
    expect(result.data).toEqual(plan);
    expect(nv.seen).toHaveLength(2);
    expect(nv.seen[1].body.stream).toBeFalsy(); // the repair is a plain call
    expect(fields.filter((k) => k === "company_overview")).toHaveLength(1); // not reported twice
  });
});

describe("streaming with tools", () => {
  const search = tool(async ({ query }) => `results for ${query}`, {
    name: "web_search",
    description: "Search",
    schema: z.object({ query: z.string() }),
  });

  it("streams visible tokens, hides <think> text, and sends the tool schema", async () => {
    const nv = await mock(() => ({
      sse: [
        chunk({ role: "assistant", content: "<think>private reasoning" }),
        chunk({ content: " continues</think>Hel" }),
        chunk({ content: "lo wor" }),
        chunk({ content: "ld" }, "stop"),
      ],
    }));
    vi.stubEnv("NVIDIA_BASE_URL", nv.url);
    const tokens: string[] = [];
    const { message, meta } = await streamWithTools({ role: "deep", messages: [new HumanMessage("hi")], tools: [search], onToken: (t) => tokens.push(t) });
    expect(tokens.join("")).toBe("Hello world");
    expect(message.content).toBe("Hello world");
    expect(meta.provider).toBe("nvidia");
    expect(nv.seen[0].body.stream).toBe(true);
    expect(JSON.stringify(nv.seen[0].body.tools)).toContain("web_search");
  });

  it("reassembles a tool call that arrives in fragments", async () => {
    const nv = await mock(() => ({
      sse: [
        chunk({ role: "assistant", tool_calls: [{ index: 0, id: "call_1", type: "function", function: { name: "web_search", arguments: '{"que' } }] }),
        chunk({ tool_calls: [{ index: 0, function: { arguments: 'ry": "stripe cfo"}' } }] }),
        chunk({}, "tool_calls"),
      ],
    }));
    vi.stubEnv("NVIDIA_BASE_URL", nv.url);
    const { message } = await streamWithTools({ role: "deep", messages: [new HumanMessage("who is the cfo")], tools: [search], onToken: () => undefined });
    expect(message.tool_calls).toHaveLength(1);
    expect(message.tool_calls![0]).toMatchObject({ name: "web_search", args: { query: "stripe cfo" } });
  });

  it("does not double-answer: once text has been shown it will not silently switch provider", async () => {
    // Streams a few tokens, then the connection drops mid-reply.
    const server = http.createServer((_req, res) => {
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.write(`data: ${JSON.stringify(chunk({ role: "assistant", content: "partial " }))}\n\n`);
      setTimeout(() => res.destroy(), 50);
    });
    servers.push(server);
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    const gq = await mock(() => ({ sse: [chunk({ role: "assistant", content: "SECOND ANSWER" }, "stop")] }));
    vi.stubEnv("NVIDIA_BASE_URL", `http://127.0.0.1:${(server.address() as AddressInfo).port}`);
    vi.stubEnv("GROQ_BASE_URL", gq.url);
    const tokens: string[] = [];
    await expect(streamWithTools({ role: "deep", messages: [new HumanMessage("x")], tools: [], onToken: (t) => tokens.push(t) })).rejects.toThrow();
    expect(tokens.join("")).not.toContain("SECOND");
    expect(gq.seen).toHaveLength(0);
  });
});
