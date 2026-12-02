"use client";

import type { AccountPlan } from "@/lib/schemas";
import { Popover } from "./Popover";
import { cn } from "./ui";
import { PROVIDER_LABEL, type Health } from "./types";

type State = "ok" | "down" | "off";
const STATE_TEXT: Record<State, string> = { ok: "Available", down: "Temporarily failing", off: "Not configured" };

export function Dot({ state, className }: { state: State; className?: string }) {
  return <span className={cn("size-2 shrink-0 rounded-full", state === "ok" && "bg-success", state === "down" && "bg-warning", state === "off" && "bg-[#CBD5E1]", className)} aria-hidden />;
}

/**
 * Which model provider is in play. Routing between providers is automatic (fast tasks and deep writing use
 * different ones, with fallback), so this reports status rather than pretending to switch.
 */
export function ProviderMenu({ health, plan }: { health: Health | null; plan: AccountPlan | null }) {
  const writer = plan?.models?.deep?.split("/")[0];
  const active = writer ?? health?.routing.deep?.provider ?? health?.providers.find((p) => p.configured)?.id;
  const label = active ? (PROVIDER_LABEL[active] ?? active) : "Models";
  const activeState: State = health?.providers.find((p) => p.id === active) ? stateOf(health.providers.find((p) => p.id === active)!) : "off";

  return (
    <Popover
      label={label}
      leading={<Dot state={health ? activeState : "off"} />}
      title="AI providers"
      panelClassName="w-80"
    >
      {() => (
        <div className="space-y-1 p-1">
          <p className="px-2 pb-1 pt-1.5 text-xs font-semibold text-[#475569]">AI providers</p>
          <ul>
            {(health?.providers ?? []).map((p) => {
              const s = stateOf(p);
              return (
                <li key={p.id} className="flex items-start gap-2.5 rounded-md px-2 py-2">
                  <Dot state={s} className="mt-1.5" />
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-x-2">
                      <span className="text-sm font-medium">{PROVIDER_LABEL[p.id] ?? p.id}</span>
                      {writer === p.id && <span className="rounded-full bg-accent px-2 py-0.5 text-xs font-medium text-accent-foreground">Wrote this plan</span>}
                    </div>
                    <p className="text-xs text-muted-foreground">
                      {STATE_TEXT[s]} · {p.role}
                    </p>
                    <p className="truncate font-mono text-[11px] text-muted-foreground" title={p.model}>
                      {p.model}
                    </p>
                    {s === "down" && p.lastError && <p className="text-xs text-warning [overflow-wrap:anywhere]">{p.lastError.slice(0, 100)}</p>}
                  </div>
                </li>
              );
            })}
            {!health && <li className="px-2 py-2 text-xs text-muted-foreground">Checking providers…</li>}
          </ul>
          <p className="border-t px-2 pb-1.5 pt-2.5 text-xs leading-relaxed text-muted-foreground">
            Routing is automatic and falls back to the next provider on failure.
            {health?.routing.fast && health.routing.deep && (
              <>
                {" "}
                Right now: fast tasks use {PROVIDER_LABEL[health.routing.fast.provider] ?? health.routing.fast.provider}, deep writing uses {PROVIDER_LABEL[health.routing.deep.provider] ?? health.routing.deep.provider}.
              </>
            )}
          </p>
        </div>
      )}
    </Popover>
  );
}

function stateOf(p: { configured: boolean; tripped: boolean }): State {
  return !p.configured ? "off" : p.tripped ? "down" : "ok";
}
