"use client";

import { useState } from "react";
import { AlertCircle, Check, ChevronDown, Workflow } from "lucide-react";
import { Badge, cn, Spinner } from "./ui";
import { NODE_LABEL, PROVIDER_LABEL, type RunTrace } from "./types";

const fmt = (ms?: number) => (ms === undefined ? "" : ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);

export function RunTraceView({ run, live }: { run: RunTrace; live: boolean }) {
  const [open, setOpen] = useState<boolean | null>(null);
  const expanded = open ?? live; // follow the live state until the user toggles it
  const done = run.nodes.filter((n) => n.status === "done").length;
  const failed = run.nodes.some((n) => n.status === "error");
  const providers = [...new Set(run.nodes.map((n) => n.provider).filter(Boolean))] as string[];
  const total = run.endedAt ? run.endedAt - run.startedAt : undefined;

  return (
    <div className="rounded-lg border bg-muted/40 text-sm">
      <button
        type="button"
        onClick={() => setOpen(!expanded)}
        aria-expanded={expanded}
        className="flex w-full items-center gap-2 px-3 py-2 text-left"
      >
        <Workflow className="size-4 shrink-0 text-primary" aria-hidden />
        <span className="font-medium">{live ? "Agent is working" : failed ? "Agent run failed" : "Agent run"}</span>
        <span className="text-xs text-muted-foreground">
          {done} step{done === 1 ? "" : "s"}
          {total ? ` · ${fmt(total)}` : ""}
          {providers.length ? ` · ${providers.map((p) => PROVIDER_LABEL[p] ?? p).join(" + ")}` : ""}
        </span>
        {live ? <Spinner className="ml-auto text-primary" /> : <ChevronDown className={cn("ml-auto size-4 text-muted-foreground transition-transform", expanded && "rotate-180")} aria-hidden />}
      </button>

      {expanded && (
        <ol className="space-y-1 border-t px-3 py-2">
          {run.nodes.map((n) => (
            <li key={n.key} className="flex items-start gap-2 py-0.5">
              <span className="mt-0.5 grid size-4 shrink-0 place-items-center">
                {n.status === "running" ? (
                  <span className="pulse-dot size-2 rounded-full bg-primary" aria-label="running" />
                ) : n.status === "done" ? (
                  <Check className="size-3.5 text-success" aria-label="done" />
                ) : (
                  <AlertCircle className="size-3.5 text-danger" aria-label="failed" />
                )}
              </span>
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
                  <span className={cn("font-medium", n.status === "running" && "text-primary")}>{NODE_LABEL[n.id]}</span>
                  {n.provider && (
                    <Badge tone="primary" title={n.model}>
                      {PROVIDER_LABEL[n.provider] ?? n.provider}
                    </Badge>
                  )}
                  {n.ms !== undefined && <span className="text-xs tabular-nums text-muted-foreground">{fmt(n.ms)}</span>}
                </div>
                {n.detail && <p className={cn("text-xs", n.status === "error" ? "text-danger" : "text-muted-foreground")}>{n.detail}</p>}
              </div>
            </li>
          ))}
          {run.logs.slice(-4).map((l, i) => (
            <li key={`l${i}`} className="pl-6 text-xs text-muted-foreground">
              {l.text}
            </li>
          ))}
        </ol>
      )}
    </div>
  );
}
