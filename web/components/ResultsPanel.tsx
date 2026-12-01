"use client";

import { useEffect, useState } from "react";
import type { AccountPlan, ChartBundle, Comparison } from "@/lib/schemas";
import { ChartsView } from "./Charts";
import { ChangesView, type ChangesResponse } from "./ChangesView";
import { CompareView } from "./CompareView";
import { OutreachView } from "./OutreachView";
import { PlanView } from "./PlanView";
import { WatchControl } from "./WatchControl";
import { Card, cn } from "./ui";
import { PROVIDER_LABEL } from "./types";

export type Tab = "plan" | "outreach" | "charts" | "compare" | "changes";

function Empty() {
  return (
    <div className="grid h-full place-items-center p-8">
      <div className="max-w-lg space-y-3 text-center">
        <h2 className="text-lg font-bold tracking-[-0.01em]">Your account plan appears here</h2>
        <p className="text-sm leading-relaxed text-ink-2">
          Ask the agent to research a company and state your sales goal. It searches the web, pulls market data, writes the plan, checks its own work, and builds charts.
        </p>
        <ul className="space-y-1 text-sm text-muted-foreground">
          <li>Nine plan sections, each with a confidence rating and sources</li>
          <li>Outreach: fit, who to contact, discovery questions, a first email and a call opener</li>
          <li>Price, revenue, competitor and source charts</li>
          <li>Export to PDF, slides, Markdown, CSV or JSON</li>
        </ul>
      </div>
    </div>
  );
}

/** The right-hand canvas: underline tabs over whatever the agent produced. */
export function ResultsPanel({
  plan,
  draft,
  charts,
  comparison,
  tab,
  onTab,
  busy,
  onRefresh,
  onWatchChange,
  hasProfile = null,
}: {
  plan: AccountPlan | null;
  draft: AccountPlan | null;
  charts: ChartBundle | null;
  comparison: Comparison | null;
  tab: Tab;
  onTab: (t: Tab) => void;
  busy: boolean;
  onRefresh: (text: string) => void;
  /** Called after the re-research schedule of the open plan changed, so the plan list can be reloaded. */
  onWatchChange?: () => void;
  /** Whether this visitor has described what they sell (null while unknown). */
  hasProfile?: boolean | null;
}) {
  // What changed since the previous version. Results are stored with the plan they belong to, so a stale
  // answer is never shown for another plan and no state has to be reset when the plan changes.
  const planId = plan?.id;
  const planVersion = plan?.version;
  const changeKey = planId ? `${planId}:${planVersion}` : null;
  const [loaded, setLoaded] = useState<{ key: string; data: ChangesResponse | null } | null>(null);
  useEffect(() => {
    if (!planId || !changeKey) return;
    const ctrl = new AbortController();
    fetch(`/api/plans/${planId}/changes`, { signal: ctrl.signal })
      .then((r) => (r.ok ? (r.json() as Promise<ChangesResponse>) : null))
      .then((data) => setLoaded({ key: changeKey, data }))
      .catch(() => {
        if (!ctrl.signal.aborted) setLoaded({ key: changeKey, data: null });
      });
    return () => ctrl.abort();
  }, [planId, changeKey]);
  const changes = loaded && loaded.key === changeKey && loaded.data?.previous && loaded.data.diff ? loaded.data : null;

  // A plan being written live is shown on its own until the finished plan arrives: no tabs, and no refresh buttons,
  // because neither can work on something that is not saved yet.
  if (draft && !plan) {
    return (
      <Card className="flex h-full min-h-0 flex-col overflow-hidden">
        <div className="flex h-12 shrink-0 items-center border-b px-4 sm:px-6">
          <span className="text-[13px] font-medium text-muted-foreground">Analysis Canvas</span>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto p-4 sm:p-6" aria-busy="true">
          <p className="mb-4 text-sm text-ink-2">Goal: {draft.goal}</p>
          <PlanView plan={draft} busy readOnly onRefresh={onRefresh} />
        </div>
      </Card>
    );
  }

  if (!plan && !comparison) {
    return (
      <Card className="flex h-full min-h-0 flex-col overflow-hidden">
        <div className="flex h-12 shrink-0 items-center border-b px-4 sm:px-6">
          <span className="text-[13px] font-medium text-muted-foreground">Analysis Canvas</span>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto">
          <Empty />
        </div>
      </Card>
    );
  }

  const tabs: { id: Tab; label: string; show: boolean; count?: number }[] = [
    { id: "plan", label: "Plan", show: !!plan },
    { id: "outreach", label: "Outreach", show: !!plan },
    { id: "charts", label: "Charts", show: !!charts },
    { id: "changes", label: "Changes", show: !!changes, count: changes?.diff?.evidence },
    { id: "compare", label: "Compare", show: !!comparison },
  ];
  const visible = tabs.filter((t) => t.show);
  const active = visible.some((t) => t.id === tab) ? tab : (visible[0]?.id ?? "plan");

  return (
    <Card className="flex h-full min-h-0 flex-col overflow-hidden">
      <div className="flex h-12 shrink-0 items-center justify-between gap-4 border-b px-4 sm:px-6">
        <span className="hidden text-[13px] font-medium text-muted-foreground sm:inline">Analysis Canvas</span>
        <div role="tablist" aria-label="Results" className="-mb-px flex h-full min-w-0 gap-5 overflow-x-auto sm:ml-auto">
          {visible.map((t) => (
            <button
              key={t.id}
              role="tab"
              type="button"
              id={`tab-${t.id}`}
              aria-selected={active === t.id}
              aria-controls={`panel-${t.id}`}
              onClick={() => onTab(t.id)}
              className={cn(
                "flex h-full shrink-0 items-center gap-1.5 border-b-2 text-sm font-medium transition-colors",
                active === t.id ? "border-primary text-primary" : "border-transparent text-muted-foreground hover:text-foreground",
              )}
            >
              {t.label}
              {t.count ? (
                <span className="rounded-full bg-accent px-1.5 text-xs font-semibold tabular-nums text-accent-foreground" title="New sources and changed figures">
                  {t.count}
                </span>
              ) : null}
            </button>
          ))}
        </div>
      </div>

      <div role="tabpanel" id={`panel-${active}`} aria-labelledby={`tab-${active}`} className="@container min-h-0 flex-1 overflow-y-auto p-4 sm:p-6">
        {active === "plan" && plan && (
          <div className="space-y-5">
            <div className="space-y-1.5 border-b pb-4">
              <p className="text-sm text-ink-2">
                <span className="text-muted-foreground">Goal:</span> {plan.goal}
              </p>
              {Object.keys(plan.models ?? {}).length > 0 && (
                <p className="text-xs text-muted-foreground">
                  {Object.entries(plan.models).map(([role, m], i) => (
                    <span key={role}>
                      {i > 0 && " · "}
                      {role === "deep" ? "Written by" : "Routed by"} {PROVIDER_LABEL[m.split("/")[0]] ?? m}
                    </span>
                  ))}
                </p>
              )}
              <WatchControl planId={plan.id} planVersion={plan.version} disabled={busy} onChanged={onWatchChange} />
            </div>
            <PlanView plan={plan} busy={busy} onRefresh={onRefresh} />
          </div>
        )}
        {active === "outreach" && plan && <OutreachView plan={plan} busy={busy} onRefresh={onRefresh} hasProfile={hasProfile} />}
        {active === "charts" && charts && <ChartsView charts={charts} />}
        {active === "changes" && changes && <ChangesView data={changes} />}
        {active === "compare" && comparison && <CompareView data={comparison} />}
      </div>
    </Card>
  );
}
