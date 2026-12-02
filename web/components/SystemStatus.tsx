"use client";

import { Settings } from "lucide-react";
import { Popover } from "./Popover";
import { Dot } from "./ProviderMenu";
import type { Health } from "./types";

const SEARCH_LABEL: Record<string, string> = { exa: "Exa", brave: "Brave", serpapi: "SerpAPI", duckduckgo: "DuckDuckGo" };

/** Read-only status of everything that is configured outside the browser, so a missing key is easy to spot. */
export function SystemStatus({ health }: { health: Health | null }) {
  return (
    <Popover
      up
      align="start"
      title="System status"
      panelClassName="w-72"
      icon={<Settings className="size-4.5" aria-hidden />}
      triggerClassName="grid size-9 place-items-center rounded-lg text-sidebar-muted transition-colors hover:bg-sidebar-active hover:text-sidebar-text"
    >
      {() => (
        <div className="space-y-3 p-2">
          <p className="text-xs font-semibold text-[#475569]">System status</p>
          {!health ? (
            <p className="text-xs text-muted-foreground">Checking…</p>
          ) : (
            <dl className="space-y-3 text-sm">
              <div>
                <dt className="text-xs text-muted-foreground">Web search (tried in this order)</dt>
                <dd>
                  <ul className="mt-1 space-y-1">
                    {(health.search?.order ?? []).map((id) => {
                      const s = health.search?.providers[id];
                      const state = id === "duckduckgo" ? "ok" : !s?.configured ? "off" : s.tripped ? "down" : "ok";
                      return (
                        <li key={id} className="flex items-center gap-2">
                          <Dot state={state} />
                          <span>{SEARCH_LABEL[id] ?? id}</span>
                          <span className="ml-auto text-xs text-muted-foreground">{id === "duckduckgo" ? "no key needed" : state === "off" ? "no key" : state === "down" ? "failing" : "ready"}</span>
                        </li>
                      );
                    })}
                  </ul>
                </dd>
              </div>
              <div className="flex items-center justify-between gap-3">
                <dt className="text-muted-foreground">Storage</dt>
                <dd className="flex items-center gap-2">
                  <Dot state={health.storage?.reachable === false ? "down" : "ok"} />
                  {health.storage?.backend === "postgres" ? "Postgres" : "SQLite (this server)"}
                </dd>
              </div>
              <div className="flex items-center justify-between gap-3">
                <dt className="text-muted-foreground">Scheduled re-research</dt>
                <dd>{health.schedule?.available ? "On" : "Off (set CRON_SECRET)"}</dd>
              </div>
              <div className="flex items-center justify-between gap-3">
                <dt className="text-muted-foreground">Password gate</dt>
                <dd>{health.access?.required ? "On" : "Off"}</dd>
              </div>
            </dl>
          )}
        </div>
      )}
    </Popover>
  );
}
