import { z } from "zod";
import { requireAccess } from "@/lib/access";
import { getGraph } from "@/lib/agent/graph";
import { RESET_INPUT } from "@/lib/agent/state";
import { env } from "@/lib/env";
import { isUserFacing } from "@/lib/agent/errors";
import { clientIp, json, rateLimit, sameOrigin } from "@/lib/http";
import { resolveOwner, withOwnerCookie } from "@/lib/identity";
import type { AgentEvent } from "@/lib/schemas";

export const runtime = "nodejs";
export const maxDuration = 300;

const Body = z.object({
  sessionId: z.string().regex(/^[A-Za-z0-9_-]{8,64}$/),
  message: z.string().trim().min(1).max(2000),
});

export async function POST(req: Request) {
  const denied = requireAccess(req);
  if (denied) return denied;
  if (!sameOrigin(req)) return json({ error: "Cross-site request blocked." }, 403);
  const parsed = Body.safeParse(await req.json().catch(() => null));
  if (!parsed.success) return json({ error: "Invalid request." }, 400);

  const limit = rateLimit(`chat:${clientIp(req)}`, env.rateLimitPerMinute);
  if (!limit.ok) {
    return json({ error: `Too many requests. Try again in ${limit.retryAfter}s.` }, 429, { "Retry-After": String(limit.retryAfter) });
  }

  const { sessionId, message } = parsed.data;
  const owner = resolveOwner(req);
  const encoder = new TextEncoder();

  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      let closed = false;
      const send = (ev: AgentEvent) => {
        if (closed) return;
        try {
          controller.enqueue(encoder.encode(`event: ${ev.type}\ndata: ${JSON.stringify(ev)}\n\n`));
        } catch {
          closed = true;
        }
      };
      // Keep proxies from closing an idle connection during long LLM calls.
      const heartbeat = setInterval(() => {
        if (!closed) {
          try {
            controller.enqueue(encoder.encode(": keep-alive\n\n"));
          } catch {
            closed = true;
          }
        }
      }, 15_000);

      try {
        const graphStream = await (await getGraph()).stream(
          { ...RESET_INPUT, userInput: message },
          {
            // The thread id is namespaced by owner, so another visitor who guesses this session id
            // gets a different, empty conversation instead of this one\u0027s memory.
            configurable: { thread_id: `${owner.id}:${sessionId}`, owner_id: owner.id, session_id: sessionId },
            streamMode: "custom",
            signal: req.signal,
            // Shows up in LangSmith when LANGSMITH_TRACING=true (it is a no-op otherwise). Metadata is kept
            // free of anything that identifies the visitor, and the request text is only in the trace itself.
            runName: "account-planner",
            tags: ["account-planner", "web"],
            metadata: { app: "account-planner-web", message_chars: message.length },
          },
        );
        for await (const ev of graphStream as AsyncIterable<AgentEvent>) send(ev);
      } catch (err) {
        if (!req.signal.aborted) {
          const text = err instanceof Error ? err.message : "Unexpected error.";
          console.error("[chat] run failed:", text);
          send({ type: "error", message: isUserFacing(err) ? err.message : friendlyError(text) });
        }
      } finally {
        send({ type: "done" });
        clearInterval(heartbeat);
        closed = true;
        try {
          controller.close();
        } catch {
          /* already closed by client abort */
        }
      }
    },
    cancel() {
      /* client disconnected; req.signal aborts the graph run */
    },
  });

  return withOwnerCookie(
    new Response(stream, {
      headers: {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
        Connection: "keep-alive",
        "X-Accel-Buffering": "no",
      },
    }),
    owner,
  );
}

/** Never leak keys or raw provider payloads to the browser. */
function friendlyError(raw: string): string {
  if (/No LLM provider is configured/i.test(raw)) return raw;
  if (/429|rate.?limit|quota/i.test(raw)) return "The AI provider is rate limiting requests. Wait a few seconds and try again, or add another provider key.";
  if (/All LLM providers failed/i.test(raw)) return "All configured AI providers failed. Check the keys in web/.env.local (see /api/health).";
  return "Something went wrong while researching. Please try again.";
}
