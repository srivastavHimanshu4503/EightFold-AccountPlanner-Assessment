"use client";

import { useEffect, useState } from "react";
import { BarChart3, Braces, FileDown, FileText, GitCompare, History, LayoutList, Presentation, Sparkles, Table2 } from "lucide-react";
import type { AccountPlan, ChartBundle, Comparison } from "@/lib/schemas";
import { ChartsView } from "./Charts";
import { ChangesView, type ChangesResponse } from "./ChangesView";
import { CompareView } from "./CompareView";
import { PlanView } from "./PlanView";
import { WatchControl } from "./WatchControl";
import { Badge, Button, Spinner, cn } from "./ui";
import { PROVIDER_LABEL } from "./types";

export type Tab = "plan" | "charts" | "compare" | "changes";

const EXPORTS = [
  { format: "pdf", label: "PDF", icon: FileDown, mime: "application/pdf" },
  { format: "pptx", label: "Slides", icon: Presentation, mime: "application/vnd.openxmlformats-officedocument.presentationml.presentation" },
  { format: "md", label: "Markdown", icon: FileText, mime: "text/markdown" },
  { format: "csv", label: "CSV", icon: Table2, mime: "text/csv", hint: "One row per account, for spreadsheets and CRM import" },
  { format: "json", label: "JSON", icon: Braces, mime: "application/json", hint: "Full plan and chart data, for scripts and integrations" },
] as const;

function Empty() {
  return (
    <div className="grid h-full place-items-center p-8">
      <div className="max-w-md space-y-4 text-center">
        <div className="mx-auto grid size-12 place-items-center rounded-2xl bg-accent text-accent-foreground">
          <Sparkles className="size-6" aria-hidden />
        </div>
        <h2 className="text-lg font-semibold">Your account plan appears here</h2>
        <p className="text-sm text-muted-foreground">
          Ask the agent to research a company and state your sales goal. It searches the web, pulls verified market data, writes the plan, checks its own work, and builds charts.
        </p>
        <ul className="mx-auto grid max-w-xs gap-1.5 text-left text-sm text-muted-foreground">
          <li>• Nine plan sections with confidence ratings</li>
          <li>• Price, revenue, competitor and source charts</li>
          <li>• Export to PDF, PowerPoint or Markdown</li>
        </ul>
      </div>
    </div>
  );
}

export function ResultsPanel({
  plan,
  draft,
  draftStage = "writing",
  charts,
  comparison,
  tab,
  onTab,
  busy,
  onRefresh,
  onWatchChange,
}: {
  plan: AccountPlan | null;
  draft: AccountPlan | null;
  draftStage?: "writing" | "reviewing";
  charts: ChartBundle | null;
  comparison: Comparison | null;
  tab: Tab;
  onTab: (t: Tab) => void;
  busy: boolean;
  onRefresh: (text: string) => void;
  /** Called after the re-research schedule of the open plan changed, so the plan list can be reloaded. */
  onWatchChange?: () => void;
}) {
  const [exporting, setExporting] = useState<string | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);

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

  // A plan being written live is shown on its own until the finished plan arrives: no tabs, exports or refresh buttons,
  // because none of those can work on something that is not saved yet.
  if (draft && !plan) {
    return (
      <div className="flex h-full min-h-0 flex-col">
        <header className="border-b bg-card/60 px-5 py-4">
          <div className="flex items-center gap-2">
            <h2 className="truncate text-lg font-semibold">{draft.company}</h2>
            <Badge tone="primary">
              <Spinner className="size-3" /> {draftStage === "writing" ? "Writing the plan" : "Reviewing and building charts"}
            </Badge>
          </div>
          <p className="truncate text-sm text-muted-foreground">Goal: {draft.goal}</p>
        </header>
        <div className="min-h-0 flex-1 overflow-y-auto p-5" aria-busy="true">
          <PlanView plan={draft} busy readOnly onRefresh={onRefresh} />
        </div>
      </div>
    );
  }

  if (!plan && !comparison) return <Empty />;

  const tabs: { id: Tab; label: string; icon: typeof LayoutList; show: boolean; count?: number }[] = [
    { id: "plan", label: "Plan", icon: LayoutList, show: !!plan },
    { id: "charts", label: "Charts", icon: BarChart3, show: !!charts },
    { id: "changes", label: "Changes", icon: History, show: !!changes, count: changes?.diff?.evidence },
    { id: "compare", label: "Compare", icon: GitCompare, show: !!comparison },
  ];
  const visible = tabs.filter((t) => t.show);
  const active = visible.some((t) => t.id === tab) ? tab : (visible[0]?.id ?? "plan");

  const download = async (format: string) => {
    if (!plan) return;
    setExporting(format);
    setExportError(null);
    try {
      const res = await fetch(`/api/export/${plan.id}?format=${format}`);
      if (!res.ok) {
        const body = (await res.json().catch(() => ({}))) as { error?: string };
        throw new Error(body.error ?? `Export failed (${res.status}).`);
      }
      const url = URL.createObjectURL(await res.blob());
      const a = document.createElement("a");
      a.href = url;
      a.download = `${plan.company.replace(/[^A-Za-z0-9._-]+/g, "_")}_Account_Plan.${format}`;
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10_000);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : "Export failed.");
    } finally {
      setExporting(null);
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-col">
      <header className="space-y-3 border-b bg-card/60 px-5 pb-0 pt-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h2 className="truncate text-lg font-semibold">{plan?.company ?? "Comparison"}</h2>
              {plan?.ticker && <Badge tone="primary">{plan.ticker}</Badge>}
              {plan && <Badge>v{plan.version}</Badge>}
            </div>
            {plan && <p className="truncate text-sm text-muted-foreground">Goal: {plan.goal}</p>}
            {plan && Object.keys(plan.models ?? {}).length > 0 && (
              <p className="mt-1 text-[11px] text-muted-foreground">
                {Object.entries(plan.models).map(([role, m], i) => (
                  <span key={role}>
                    {i > 0 && " · "}
                    {role === "deep" ? "Written by" : "Routed by"} {PROVIDER_LABEL[m.split("/")[0]] ?? m}
                  </span>
                ))}
              </p>
            )}
          </div>
          {plan && (
            <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Export">
              {EXPORTS.map((x) => {
                const { format, label, icon: Icon } = x;
                const hint = "hint" in x ? x.hint : undefined;
                return (
                <Button key={format} size="sm" variant={format === "pdf" ? "primary" : "secondary"} loading={exporting === format} disabled={!!exporting || busy} onClick={() => download(format)} title={hint} aria-label={hint ? `${label}: ${hint}` : label}>
                  {exporting === format ? null : <Icon className="size-4" aria-hidden />}
                  {label}
                </Button>
                );
              })}
            </div>
          )}
        </div>
        {plan && <WatchControl planId={plan.id} planVersion={plan.version} disabled={busy} onChanged={onWatchChange} />}
        {exportError && (
          <p role="alert" className="rounded-md bg-danger/10 px-3 py-1.5 text-xs text-danger">
            {exportError}
          </p>
        )}
        <div role="tablist" aria-label="Results" className="-mb-px flex gap-1">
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
                "flex items-center gap-1.5 border-b-2 px-3 py-2 text-sm font-medium transition-colors",
                active === t.id ? "border-primary text-foreground" : "border-transparent text-muted-foreground hover:text-foreground",
              )}
            >
              <t.icon className="size-4" aria-hidden />
              {t.label}
              {t.count ? <Badge tone="primary" title="New sources and changed figures">{t.count}</Badge> : null}
            </button>
          ))}
        </div>
      </header>

      <div role="tabpanel" id={`panel-${active}`} aria-labelledby={`tab-${active}`} className="min-h-0 flex-1 overflow-y-auto p-5">
        {active === "plan" && plan && <PlanView plan={plan} busy={busy} onRefresh={onRefresh} />}
        {active === "charts" && charts && <ChartsView charts={charts} />}
        {active === "changes" && changes && <ChangesView data={changes} />}
        {active === "compare" && comparison && <CompareView data={comparison} />}
      </div>
    </div>
  );
}
