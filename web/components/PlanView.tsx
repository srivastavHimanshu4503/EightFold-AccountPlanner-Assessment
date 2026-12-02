"use client";

import { useState } from "react";
import { AlertTriangle, ExternalLink, RefreshCw } from "lucide-react";
import { SECTION_TITLES, type AccountPlan, type SectionKey, type Source } from "@/lib/schemas";
import { explainConfidence } from "@/lib/confidence";
import { CitedText } from "./CitedText";
import { ConfidenceDetail } from "./ConfidenceDetail";
import { Badge, Panel, cn, levelTone } from "./ui";

const WIDE: SectionKey[] = ["company_overview", "value_proposition", "action_plan"];
const REFRESHABLE: SectionKey[] = ["financial_snapshot", "competitors", "pain_points", "key_executives", "strategic_priorities"];
const ORDER: SectionKey[] = [
  "company_overview",
  "financial_snapshot",
  "market_revenue",
  "competitors",
  "key_executives",
  "strategic_priorities",
  "pain_points",
  "value_proposition",
  "action_plan",
];

export function Citations({ ids, sources }: { ids: number[]; sources: Source[] }) {
  const items = ids.map((id) => sources.find((s) => s.id === id)).filter((s): s is Source => !!s);
  if (!items.length) return null;
  return (
    <div className="mt-3 flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
      <span>Sources</span>
      {items.map((s) => (
        <a
          key={s.id}
          href={s.url}
          target="_blank"
          rel="noreferrer noopener"
          title={`${s.title} (${s.domain})`}
          className="rounded border px-1.5 py-0.5 font-medium tabular-nums hover:bg-muted hover:text-foreground"
        >
          {s.id}
        </a>
      ))}
    </div>
  );
}

function Body({ k, plan }: { k: SectionKey; plan: AccountPlan }) {
  if (k === "competitors") {
    return (
      <ul className="space-y-2.5">
        {(plan.competitors ?? []).map((c) => (
          <li key={c.name}>
            <span className="font-medium text-foreground">{c.name}</span>
            <span className="text-ink-2"> · <CitedText text={c.differentiation} sources={plan.sources} /></span>
          </li>
        ))}
      </ul>
    );
  }
  if (k === "key_executives") {
    return (
      <ul className="space-y-2.5">
        {(plan.key_executives ?? []).map((e) => (
          <li key={e.name}>
            <span className="font-medium text-foreground">{e.name}</span>
            <span className="text-muted-foreground">, {e.title}</span>
            {e.relevance ? <p className="text-ink-2"><CitedText text={e.relevance} sources={plan.sources} /></p> : null}
          </li>
        ))}
      </ul>
    );
  }
  const v = plan[k];
  if (Array.isArray(v)) {
    return (
      <ul className="list-disc space-y-1.5 pl-5 marker:text-[#94A3B8]">
        {(v as string[]).map((t, i) => (
          <li key={i} className="[overflow-wrap:anywhere]">
            <CitedText text={t} sources={plan.sources} />
          </li>
        ))}
      </ul>
    );
  }
  const lines = String(v ?? "").split("\n").filter(Boolean);
  return (
    <div className="space-y-2 [overflow-wrap:anywhere]">
      {lines.map((l, i) => (
        <p key={i} className={cn(i === 0 && k === "financial_snapshot" && plan.isPublic && "rounded-md bg-muted px-3 py-2 text-[13px] font-medium tabular-nums text-foreground")}>
          <CitedText text={l} sources={plan.sources} />
        </p>
      ))}
    </div>
  );
}

export function PlanView({ plan, busy, onRefresh, readOnly = false }: { plan: AccountPlan; busy: boolean; onRefresh?: (title: string) => void; readOnly?: boolean }) {
  // Sections whose "why this confidence" panel is open.
  const [open, setOpen] = useState<ReadonlySet<SectionKey>>(new Set());
  const toggle = (k: SectionKey) =>
    setOpen((prev) => {
      const next = new Set(prev);
      if (!next.delete(k)) next.add(k);
      return next;
    });

  return (
    <div className="space-y-5">
      {(plan.warnings ?? []).length > 0 && (
        <div className="space-y-1.5">
          {plan.warnings!.map((w, i) => (
            <div key={i} className="flex gap-2 rounded-lg border border-warning/30 bg-[#FFFBEB] px-3 py-2 text-[13px] leading-snug text-[#78350F]">
              <AlertTriangle className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />
              <span>
                <CitedText text={w} sources={plan.sources} />
              </span>
            </div>
          ))}
        </div>
      )}

      <div className="grid gap-x-8 gap-y-6" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 340px), 1fr))" }}>
        {ORDER.map((k) => {
          const value = plan[k];
          if (!value || (Array.isArray(value) && !value.length)) return null;
          const conf = plan.confidence?.[k];
          const why = !readOnly && conf ? explainConfidence(plan, k) : null;
          const panelId = `why-${k}`;
          return (
            <Panel key={k} className={cn("fade-up min-w-0", WIDE.includes(k) && "col-span-full")}>
              <header className="mb-3 flex min-h-7 items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-foreground">{SECTION_TITLES[k]}</h3>
                <div className="flex items-center gap-1">
                  {conf && why && (
                    <button
                      type="button"
                      onClick={() => toggle(k)}
                      aria-expanded={open.has(k)}
                      aria-controls={open.has(k) ? panelId : undefined}
                      aria-label={`Confidence ${conf.level}. ${open.has(k) ? "Hide" : "Show"} why`}
                      title="Why this confidence?"
                      className="rounded-full"
                    >
                      <Badge tone={levelTone(conf.level)} className="cursor-pointer hover:brightness-95">
                        {conf.level}
                        {why.caution && <AlertTriangle className="size-3" aria-hidden />}
                      </Badge>
                    </button>
                  )}
                  {conf && !why && (
                    <Badge tone={levelTone(conf.level)} title={conf.rationale}>
                      {conf.level}
                    </Badge>
                  )}
                  {!readOnly && onRefresh && REFRESHABLE.includes(k) && (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => onRefresh(`Update ${SECTION_TITLES[k].toLowerCase()}`)}
                      aria-label={`Refresh ${SECTION_TITLES[k]}`}
                      title={`Refresh ${SECTION_TITLES[k]}`}
                      className="grid size-7 place-items-center rounded-md text-muted-foreground transition-colors hover:bg-muted hover:text-foreground disabled:opacity-50"
                    >
                      <RefreshCw className="size-3.5" />
                    </button>
                  )}
                </div>
              </header>
              {why && open.has(k) && <ConfidenceDetail id={panelId} explanation={why} allSources={plan.sources} />}
              <div className="text-sm leading-[1.6] text-ink-2">
                <Body k={k} plan={plan} />
              </div>
              <Citations ids={plan.citations?.[k] ?? []} sources={plan.sources} />
            </Panel>
          );
        })}
      </div>

      {!readOnly && (
        <Panel>
          <h3 className="mb-3 text-sm font-semibold">All sources</h3>
          <ol className="grid gap-x-6 gap-y-1.5 text-sm" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 320px), 1fr))" }}>
            {plan.sources.map((s) => (
              <li key={s.id} className="flex min-w-0 items-baseline gap-2">
                <span className="w-5 shrink-0 text-right text-xs tabular-nums text-muted-foreground">{s.id}</span>
                {/^https?:\/\//i.test(s.url) ? (
                  <a href={s.url} target="_blank" rel="noreferrer noopener" className="inline-flex min-w-0 items-center gap-1 text-primary hover:underline">
                    <span className="truncate">{s.title}</span>
                    <ExternalLink className="size-3 shrink-0" aria-hidden />
                  </a>
                ) : (
                  <span className="truncate">{s.title}</span>
                )}
                <Badge className="ml-auto shrink-0">{s.kind}</Badge>
              </li>
            ))}
          </ol>
        </Panel>
      )}
    </div>
  );
}
