"use client";

import { useState } from "react";
import {
  AlertTriangle,
  Building2,
  ExternalLink,
  Lightbulb,
  RefreshCw,
  Rocket,
  Swords,
  Target,
  TrendingUp,
  Users,
  Wallet,
  type LucideIcon,
} from "lucide-react";
import { SECTION_TITLES, type AccountPlan, type SectionKey, type Source } from "@/lib/schemas";
import { explainConfidence } from "@/lib/confidence";
import { CitedText } from "./CitedText";
import { ConfidenceDetail } from "./ConfidenceDetail";
import { Badge, Card, cn, levelTone } from "./ui";
import { Button } from "./ui";

const ICONS: Record<SectionKey, LucideIcon> = {
  company_overview: Building2,
  financial_snapshot: Wallet,
  market_revenue: TrendingUp,
  competitors: Swords,
  key_executives: Users,
  strategic_priorities: Target,
  pain_points: AlertTriangle,
  value_proposition: Lightbulb,
  action_plan: Rocket,
};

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

function Citations({ ids, sources }: { ids: number[]; sources: Source[] }) {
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
            <span className="font-medium">{c.name}</span>
            <span className="text-muted-foreground"> · <CitedText text={c.differentiation} sources={plan.sources} /></span>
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
            <span className="font-medium">{e.name}</span>
            <span className="text-muted-foreground">, {e.title}</span>
            {e.relevance ? <p className="text-muted-foreground"><CitedText text={e.relevance} sources={plan.sources} /></p> : null}
          </li>
        ))}
      </ul>
    );
  }
  const v = plan[k];
  if (Array.isArray(v)) {
    return (
      <ul className="list-disc space-y-1.5 pl-5 marker:text-primary">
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
        <p key={i} className={cn(i === 0 && k === "financial_snapshot" && plan.isPublic && "rounded-md bg-muted px-2.5 py-1.5 text-[13px] font-medium tabular-nums")}>
          <CitedText text={l} sources={plan.sources} />
        </p>
      ))}
    </div>
  );
}

export function PlanView({ plan, busy, onRefresh, readOnly = false }: { plan: AccountPlan; busy: boolean; onRefresh: (title: string) => void; readOnly?: boolean }) {
  // Sections whose "why this confidence" panel is open.
  const [open, setOpen] = useState<ReadonlySet<SectionKey>>(new Set());
  const toggle = (k: SectionKey) =>
    setOpen((prev) => {
      const next = new Set(prev);
      if (!next.delete(k)) next.add(k);
      return next;
    });

  return (
    <div className="space-y-4">
      {(plan.warnings ?? []).length > 0 && (
        <div className="space-y-1.5">
          {plan.warnings!.map((w, i) => (
            <div key={i} className="flex gap-2 rounded-lg border border-warning/40 bg-warning/10 px-3 py-2 text-xs">
              <AlertTriangle className="mt-0.5 size-4 shrink-0 text-warning" aria-hidden />
              <span><CitedText text={w} sources={plan.sources} /></span>
            </div>
          ))}
        </div>
      )}

      <div className="grid gap-4" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 340px), 1fr))" }}>
        {ORDER.map((k) => {
          const value = plan[k];
          if (!value || (Array.isArray(value) && !value.length)) return null;
          const Icon = ICONS[k];
          const conf = plan.confidence?.[k];
          const why = !readOnly && conf ? explainConfidence(plan, k) : null;
          const panelId = `why-${k}`;
          return (
            <Card key={k} className={cn("fade-up p-4", WIDE.includes(k) && "col-span-full")}>
              <header className="mb-3 flex items-center justify-between gap-2">
                <h3 className="flex items-center gap-2 text-sm font-semibold">
                  <Icon className="size-4 text-primary" aria-hidden />
                  {SECTION_TITLES[k]}
                </h3>
                <div className="flex items-center gap-1">
                  {conf && why && (
                    <button
                      type="button"
                      onClick={() => toggle(k)}
                      aria-expanded={open.has(k)}
                      aria-controls={open.has(k) ? panelId : undefined}
                      aria-label={`Confidence ${conf.level}. ${open.has(k) ? "Hide" : "Show"} why`}
                      title="Why this confidence?"
                      className="rounded-full focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-primary"
                    >
                      <Badge tone={levelTone(conf.level)} className={cn("cursor-pointer hover:bg-muted", why.caution && "ring-1 ring-warning/60")}>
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
                  {!readOnly && REFRESHABLE.includes(k) && (
                    <Button
                      variant="ghost"
                      size="icon"
                      className="size-7"
                      disabled={busy}
                      onClick={() => onRefresh(`Update ${SECTION_TITLES[k].toLowerCase()}`)}
                      aria-label={`Refresh ${SECTION_TITLES[k]}`}
                      title={`Refresh ${SECTION_TITLES[k]}`}
                    >
                      <RefreshCw className="size-3.5" />
                    </Button>
                  )}
                </div>
              </header>
              {why && open.has(k) && <ConfidenceDetail id={panelId} explanation={why} allSources={plan.sources} />}
              <div className="text-sm leading-relaxed">
                <Body k={k} plan={plan} />
              </div>
              <Citations ids={plan.citations?.[k] ?? []} sources={plan.sources} />
            </Card>
          );
        })}
      </div>

      {!readOnly && (
      <Card className="p-4">
        <h3 className="mb-3 text-sm font-semibold">All sources</h3>
        <ol className="grid gap-x-6 gap-y-1.5 text-sm" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 320px), 1fr))" }}>
          {plan.sources.map((s) => (
            <li key={s.id} className="flex items-baseline gap-2">
              <span className="w-5 shrink-0 text-right text-xs tabular-nums text-muted-foreground">{s.id}</span>
              <a href={s.url} target="_blank" rel="noreferrer noopener" className="inline-flex min-w-0 items-center gap-1 text-primary hover:underline">
                <span className="truncate">{s.title}</span>
                <ExternalLink className="size-3 shrink-0" aria-hidden />
              </a>
              <Badge className="ml-auto shrink-0">{s.kind}</Badge>
            </li>
          ))}
        </ol>
      </Card>
      )}
    </div>
  );
}
