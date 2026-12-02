"use client";

import { Check, X } from "lucide-react";
import { cn } from "./ui";
import { NODE_LABEL, PROVIDER_LABEL, type RunTrace } from "./types";

const fmt = (ms?: number) => (ms === undefined ? "" : ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);

/** "auto": shown while the run is live, hidden afterwards. "open" and "closed" are forced from the thread header. */
export type StepsMode = "auto" | "open" | "closed";

export function runSummary(run: RunTrace): { steps: number; seconds?: string; providers: string[] } {
  const steps = run.nodes.filter((n) => n.status !== "running").length;
  const providers = [...new Set(run.nodes.map((n) => n.provider).filter(Boolean))] as string[];
  return { steps, seconds: run.endedAt ? ((run.endedAt - run.startedAt) / 1000).toFixed(1) : undefined, providers: providers.map((p) => PROVIDER_LABEL[p] ?? p) };
}

/** The vertical timeline of one run. Its only toggle is the chevron in the Agent Thread header. */
export function RunTraceView({ run, live, mode = "auto" }: { run: RunTrace; live: boolean; mode?: StepsMode }) {
  const expanded = mode === "open" ? true : mode === "closed" ? false : live;

  if (!expanded) {
    // Keep a sign of life while a run is going, even with the steps hidden.
    return live ? (
      <p className="flex items-center gap-2 text-sm text-muted-foreground" role="status">
        <span className="pulse-dot size-2 rounded-full bg-primary" aria-hidden /> Working…
      </p>
    ) : null;
  }

  return (
    <ol className="text-sm" aria-label="Run steps">
      {run.nodes.map((n, i) => (
        <li key={n.key} className="relative pb-3.5 pl-7 last:pb-0">
          {(i < run.nodes.length - 1 || run.logs.length > 0) && <span aria-hidden className="absolute bottom-0 left-[7.5px] top-5 w-px bg-border" />}
          <span className="absolute left-0 top-0.5 grid size-4 place-items-center">
            {n.status === "running" ? (
              <span className="pulse-dot size-2.5 rounded-full bg-primary" aria-label="running" />
            ) : n.status === "done" ? (
              <span className="grid size-4 place-items-center rounded-full bg-[#334155]" aria-label="done">
                <Check className="size-2.5 text-white" strokeWidth={3} aria-hidden />
              </span>
            ) : (
              <span className="grid size-4 place-items-center rounded-full bg-danger" aria-label="failed">
                <X className="size-2.5 text-white" strokeWidth={3} aria-hidden />
              </span>
            )}
          </span>
          <div className="flex flex-wrap items-baseline gap-x-2">
            <span className={cn("font-medium", n.status === "running" ? "text-primary" : "text-foreground")}>{NODE_LABEL[n.id]}</span>
            <span className="text-xs tabular-nums text-muted-foreground">{[n.provider ? (PROVIDER_LABEL[n.provider] ?? n.provider) : null, fmt(n.ms) || null].filter(Boolean).join(" · ")}</span>
          </div>
          {n.detail && <p className={cn("text-[13px] leading-snug [overflow-wrap:anywhere]", n.status === "error" ? "text-danger" : "text-ink-2")}>{n.detail}</p>}
        </li>
      ))}
      {run.logs.slice(-4).map((l, i) => (
        <li key={`l${i}`} className="relative pl-7 text-xs leading-snug text-muted-foreground [overflow-wrap:anywhere]">
          {l.text}
        </li>
      ))}
    </ol>
  );
}