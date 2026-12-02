"use client";

import { LogOut, Plus, Trash2 } from "lucide-react";
import type { Me } from "@/lib/client/auth";
import { AccountMenu } from "./AccountMenu";
import { SystemStatus } from "./SystemStatus";
import { cn } from "./ui";
import type { Health } from "./types";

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

/** The product mark: two flat squares. No gradient, no glow. */
export function Mark({ className }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={cn("size-6 shrink-0", className)} aria-hidden>
      <rect x="2" y="9" width="13" height="13" rx="3" fill="#475569" />
      <rect x="9" y="2" width="13" height="13" rx="3" fill="#2563EB" />
    </svg>
  );
}

export function Sidebar({
  plans,
  activeId,
  onOpen,
  onDelete,
  onNew,
  disabled,
  health,
  me,
}: {
  plans: PlanRow[];
  activeId?: string;
  onOpen: (p: PlanRow) => void;
  onDelete: (p: PlanRow) => void;
  onNew: () => void;
  disabled: boolean;
  health: Health | null;
  me: Me | null;
}) {
  return (
    <nav aria-label="Saved plans" className="flex h-full flex-col justify-between bg-sidebar p-4 text-sidebar-text">
      <div className="flex min-h-0 flex-1 flex-col gap-4">
        <div className="flex items-center gap-2.5 px-1 pt-1">
          <Mark />
          <span className="text-[15px] font-semibold tracking-[-0.01em] text-white">Account Planner</span>
        </div>

        <button
          type="button"
          onClick={onNew}
          disabled={disabled}
          className="flex h-9 w-full items-center justify-center gap-1.5 rounded-lg bg-primary text-sm font-medium text-white transition-colors hover:bg-cobalt-hover disabled:cursor-not-allowed disabled:opacity-50"
        >
          <Plus className="size-4" aria-hidden /> New research
        </button>

        <h2 className="px-1 pt-1 text-[11px] font-medium uppercase tracking-wider text-sidebar-muted">Saved plans</h2>
        <ul className="-mx-1 min-h-0 flex-1 space-y-0.5 overflow-y-auto px-1">
          {plans.length === 0 && <li className="px-2 py-2 text-[13px] leading-snug text-sidebar-muted">Plans you generate are saved here.</li>}
          {plans.map((p) => {
            const meta = [`v${p.version}`, ago(p.updatedAt), p.watch ? (EVERY[p.watch.everyHours] ?? `every ${p.watch.everyHours} h`) : null].filter(Boolean).join(" · ");
            return (
              <li key={p.id} className="group relative">
                <button
                  type="button"
                  onClick={() => onOpen(p)}
                  disabled={disabled}
                  aria-current={p.id === activeId ? "true" : undefined}
                  title={p.goal}
                  className={cn(
                    "w-full rounded-lg px-2.5 py-2 pr-9 text-left transition-colors hover:bg-sidebar-active/60 disabled:opacity-60",
                    p.id === activeId ? "bg-sidebar-active text-white" : "text-sidebar-text",
                  )}
                >
                  <span className="block truncate text-[13.5px] font-medium">{p.company}</span>
                  <span className="block truncate text-[11px] text-sidebar-muted">
                    {meta}
                    {p.watch?.lastStatus === "failed" && <span className="text-[#FBBF24]"> · check failed</span>}
                    {p.watch?.lastStatus !== "failed" && p.watch?.lastChanges ? <span className="text-sidebar-text"> · {p.watch.lastChanges} new</span> : null}
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => onDelete(p)}
                  disabled={disabled}
                  aria-label={`Delete plan for ${p.company}`}
                  className="absolute right-1.5 top-2 rounded-md p-1.5 text-sidebar-muted opacity-0 transition-opacity hover:bg-sidebar-active hover:text-[#FCA5A5] focus-visible:opacity-100 group-hover:opacity-100"
                >
                  <Trash2 className="size-3.5" />
                </button>
              </li>
            );
          })}
        </ul>
      </div>

      <div className="mt-3 flex items-center gap-1 border-t border-sidebar-active pt-3">
        <AccountMenu me={me} />
        <SystemStatus health={health} />
        {health?.access?.required && (
          <button
            type="button"
            onClick={() => {
              void fetch("/api/logout", { method: "POST" }).finally(() => window.location.replace("/login"));
            }}
            title="Sign out"
            aria-label="Sign out"
            className="grid size-9 place-items-center rounded-lg text-sidebar-muted transition-colors hover:bg-sidebar-active hover:text-sidebar-text"
          >
            <LogOut className="size-4.5" aria-hidden />
          </button>
        )}
      </div>
    </nav>
  );
}
