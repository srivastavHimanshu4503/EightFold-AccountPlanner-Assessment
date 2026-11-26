"use client";

import { useState } from "react";
import { LogOut, Menu, Moon, Sun, Workflow } from "lucide-react";
import { Button, cn } from "./ui";
import { PROVIDER_LABEL } from "./types";

export interface Health {
  access?: { required: boolean };
  providers: { id: string; role: string; configured: boolean; model: string; tripped: boolean; lastError?: string }[];
  routing: { fast: { provider: string; model: string } | null; deep: { provider: string; model: string } | null };
}

function StatusChips({ health }: { health: Health | null }) {
  if (!health) return null;
  return (
    <ul className="hidden items-center gap-1.5 md:flex" aria-label="AI providers">
      {health.providers.map((p) => {
        const state = !p.configured ? "off" : p.tripped ? "down" : "ok";
        return (
          <li
            key={p.id}
            title={`${PROVIDER_LABEL[p.id] ?? p.id} (${p.model}) · ${p.role}${p.configured ? "" : " · not configured, add a key in web/.env.local"}${p.tripped && p.lastError ? ` · ${p.lastError.slice(0, 80)}` : ""}`}
            className="flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs"
          >
            <span className={cn("size-2 rounded-full", state === "ok" && "bg-success", state === "down" && "bg-warning", state === "off" && "bg-muted-foreground/40")} aria-hidden />
            <span className={cn(state === "off" && "text-muted-foreground")}>{PROVIDER_LABEL[p.id] ?? p.id}</span>
            <span className="sr-only">{state === "ok" ? "available" : state === "down" ? "temporarily failing" : "not configured"}</span>
          </li>
        );
      })}
    </ul>
  );
}

export function Header({ health, onMenu }: { health: Health | null; onMenu: () => void }) {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  const toggle = () => {
    const next = !dark;
    document.documentElement.classList.toggle("dark", next);
    try {
      localStorage.setItem("ap.theme", next ? "dark" : "light");
    } catch {
      /* private mode */
    }
    setDark(next);
  };
  return (
    <header className="flex h-14 shrink-0 items-center gap-3 border-b bg-card/70 px-3 backdrop-blur sm:px-4">
      <Button variant="ghost" size="icon" onClick={onMenu} className="xl:hidden" aria-label="Open saved plans">
        <Menu className="size-5" />
      </Button>
      <div className="flex items-center gap-2.5">
        <div className="grid size-8 place-items-center rounded-lg bg-primary text-primary-foreground" aria-hidden>
          <Workflow className="size-4.5" />
        </div>
        <div className="leading-tight">
          <h1 className="text-sm font-semibold">Account Planner</h1>
          <p className="hidden text-[11px] text-muted-foreground sm:block">LangGraph research agent</p>
        </div>
      </div>
      <div className="ml-auto flex items-center gap-2">
        <StatusChips health={health} />
        {health?.access?.required && (
          <Button
            variant="ghost"
            size="sm"
            onClick={() => {
              void fetch("/api/logout", { method: "POST" }).finally(() => window.location.replace("/login"));
            }}
            aria-label="Sign out"
          >
            <LogOut className="size-4" aria-hidden />
            <span className="hidden sm:inline">Sign out</span>
          </Button>
        )}
        <Button variant="ghost" size="icon" onClick={toggle} aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}>
          {dark ? <Sun className="size-4.5" /> : <Moon className="size-4.5" />}
        </Button>
      </div>
    </header>
  );
}
