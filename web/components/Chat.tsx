"use client";

import { useEffect, useRef } from "react";
import { Bot, Mic, TriangleAlert } from "lucide-react";
import { Markdown } from "./Markdown";
import { RunTraceView } from "./RunTraceView";
import { cn } from "./ui";
import type { ChatMessage } from "./types";

export function Chat({ messages, running }: { messages: ChatMessage[]; running: boolean }) {
  const end = useRef<HTMLDivElement>(null);
  const last = messages.at(-1);
  const signal = `${messages.length}:${last?.role === "assistant" ? last.text.length + (last.run?.nodes.length ?? 0) : 0}`;

  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [signal]);

  return (
    <div role="log" aria-live="polite" aria-label="Conversation" className="flex flex-col gap-5 px-4 py-5">
      {messages.map((m, i) =>
        m.role === "user" ? (
          <div key={m.id} className="fade-up flex justify-end">
            <div className="max-w-[88%] rounded-2xl rounded-br-md bg-primary px-3.5 py-2 text-sm text-primary-foreground [overflow-wrap:anywhere]">
              {m.voice && <Mic className="mr-1.5 inline size-3.5 -translate-y-px opacity-80" aria-label="voice message" />}
              {m.text}
            </div>
          </div>
        ) : (
          <div key={m.id} className="fade-up flex gap-3">
            <div className="grid size-7 shrink-0 place-items-center rounded-full bg-accent text-accent-foreground" aria-hidden>
              <Bot className="size-4" />
            </div>
            <div className="min-w-0 flex-1 space-y-2.5">
              {m.run && <RunTraceView run={m.run} live={running && i === messages.length - 1} />}
              {m.text ? (
                <div className={cn(m.error && "flex gap-2 rounded-lg border border-danger/40 bg-danger/10 px-3 py-2 text-danger")}>
                  {m.error && <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />}
                  <Markdown>{m.text}</Markdown>
                </div>
              ) : null}
              {m.streaming && !m.text && !m.run?.nodes.length ? <p className="text-sm text-muted-foreground">Thinking…</p> : null}
            </div>
          </div>
        ),
      )}
      <div ref={end} />
    </div>
  );
}
