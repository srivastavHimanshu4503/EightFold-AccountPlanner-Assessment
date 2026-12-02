"use client";

import { useEffect, useRef } from "react";
import { Mic, TriangleAlert } from "lucide-react";
import { Markdown } from "./Markdown";
import { RunTraceView, type StepsMode } from "./RunTraceView";
import { cn } from "./ui";
import type { ChatMessage } from "./types";

export function Chat({ messages, running, stepsMode }: { messages: ChatMessage[]; running: boolean; stepsMode: StepsMode }) {
  const end = useRef<HTMLDivElement>(null);
  const last = messages.at(-1);
  const signal = `${messages.length}:${last?.role === "assistant" ? last.text.length + (last.run?.nodes.length ?? 0) : 0}`;

  useEffect(() => {
    end.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [signal]);

  return (
    <div role="log" aria-live="polite" aria-label="Conversation" className="flex flex-col gap-5">
      {messages.map((m, i) =>
        m.role === "user" ? (
          <div key={m.id} className="fade-up rounded-lg bg-muted p-3 text-sm leading-relaxed text-ink-2 [overflow-wrap:anywhere]">
            {m.voice && <Mic className="mr-1.5 inline size-3.5 -translate-y-px text-muted-foreground" aria-label="voice message" />}
            {m.text}
          </div>
        ) : (
          <div key={m.id} className="fade-up min-w-0 space-y-2.5">
            {m.run && <RunTraceView run={m.run} live={running && i === messages.length - 1} mode={stepsMode} />}
            {m.text ? (
              <div className={cn("text-ink-2", m.error && "flex gap-2 rounded-lg border border-danger/30 bg-[#FEF2F2] px-3 py-2 text-danger")}>
                {m.error && <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden />}
                <Markdown>{m.text}</Markdown>
              </div>
            ) : null}
            {m.streaming && !m.text && !m.run?.nodes.length ? <p className="text-sm text-muted-foreground">Thinking…</p> : null}
          </div>
        ),
      )}
      <div ref={end} />
    </div>
  );
}
