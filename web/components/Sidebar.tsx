"use client";

import { CalendarClock, History, Plus, Trash2 } from "lucide-react";
import { Button, cn } from "./ui";

export interface PlanRow {
  id: string;
  threadId: string;
  company: string;
  goal: string;
  version: number;
  updatedAt: string;
  /** Present when the plan is re-researched on a schedule. */
  watch?: { everyHours: number; lastRunAt?: string; lastStatus?: "ok" | "failed"; lastChanges?: number };
}

const EVERY: Record<number, string> = { 24: "daily", 168: "weekly", 720: "monthly" };

function ago(iso: string): string {
  const s = Math.max(1, Math.round((Date.now() - new Date(iso).getTime()) / 1000));
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return `${Math.floor(s / 86400)} d ago`;
}

export function Sidebar({
  plans,
  activeId,
  onOpen,
  onDelete,
  onNew,
  disabled,
}: {
  plans: PlanRow[];
  activeId?: string;
  onOpen: (p: PlanRow) => void;
  onDelete: (p: PlanRow) => void;
  onNew: () => void;
  disabled: boolean;
}) {
  return (
    <nav aria-label="Saved plans" className="flex h-full flex-col gap-3 p-3">
      <Button variant="primary" onClick={onNew} disabled={disabled} className="w-full">
        <Plus className="size-4" /> New research
      </Button>
      <div className="flex items-center gap-2 px-1 pt-1 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
        <History className="size-3.5" aria-hidden /> Saved plans
      </div>
      <ul className="-mx-1 flex-1 space-y-0.5 overflow-y-auto px-1">
        {plans.length === 0 && <li className="px-2 py-3 text-sm text-muted-foreground">Plans you generate are saved here.</li>}
        {plans.map((p) => (
          <li key={p.id} className="group relative">
            <button
              type="button"
              onClick={() => onOpen(p)}
              disabled={disabled}
              aria-current={p.id === activeId ? "true" : undefined}
              className={cn(
                "w-full rounded-lg px-2.5 py-2 pr-9 text-left transition-colors hover:bg-muted disabled:opacity-60",
                p.id === activeId && "bg-accent text-accent-foreground hover:bg-accent",
              )}
            >
              <span className="block truncate text-sm font-medium">{p.company}</span>
              <span className="block truncate text-xs text-muted-foreground">{p.goal}</span>
              <span className="block text-[11px] text-muted-foreground">
                v{p.version} · {ago(p.updatedAt)}
              </span>
              {p.watch && (
                <span className="mt-0.5 flex items-center gap-1 text-[11px] text-muted-foreground">
                  <CalendarClock className="size-3 shrink-0" aria-hidden />
                  <span className="truncate">
                    Re-researched {EVERY[p.watch.everyHours] ?? `every ${p.watch.everyHours} h`}
                    {p.watch.lastStatus === "failed" ? " · last check failed" : p.watch.lastChanges ? ` · ${p.watch.lastChanges} new` : ""}
                  </span>
                </span>
              )}
            </button>
            <button
              type="button"
              onClick={() => onDelete(p)}
              disabled={disabled}
              aria-label={`Delete plan for ${p.company}`}
              className="absolute right-1.5 top-2 rounded-md p-1.5 text-muted-foreground opacity-0 transition-opacity hover:bg-danger/10 hover:text-danger focus-visible:opacity-100 group-hover:opacity-100"
            >
              <Trash2 className="size-3.5" />
            </button>
          </li>
        ))}
      </ul>
    </nav>
  );
}
