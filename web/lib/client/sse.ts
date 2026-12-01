import type { AgentEvent } from "@/lib/schemas";

/** POSTs a chat message and yields the server-sent events as they arrive. */
export async function* streamChat(
  sessionId: string,
  message: string,
  signal: AbortSignal,
): AsyncGenerator<AgentEvent> {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sessionId, message }),
    signal,
  });
  if (res.status === 401) {
    // The session expired, or the visitor never signed in. The body says which sign-in the server wants.
    const body = (await res.json().catch(() => ({}))) as { accountRequired?: boolean };
    window.location.replace(`${body.accountRequired ? "/signin" : "/login"}?next=${encodeURIComponent(window.location.pathname)}`);
    yield { type: "error", message: "Your session expired. Redirecting to sign in..." };
    return;
  }  if (!res.ok || !res.body) {
    let msg = `Request failed (${res.status}).`;
    try {
      const body = (await res.json()) as { error?: string };
      if (body.error) msg = body.error;
    } catch {
      /* not JSON */
    }
    yield { type: "error", message: msg };
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buffer.indexOf("\n\n")) !== -1) {
      const frame = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      const data = frame
        .split("\n")
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).trimStart())
        .join("\n");
      if (!data) continue; // comment / keep-alive frame
      try {
        yield JSON.parse(data) as AgentEvent;
      } catch {
        /* ignore a malformed frame rather than killing the stream */
      }
    }
  }
}
