"use client";

import type { ReactNode } from "react";
import { ArrowRight, ExternalLink, Minus, Plus } from "lucide-react";
import type { ItemDelta, PlanDiff, UpdatedItem } from "@/lib/diff";
import { Badge, Card, levelTone } from "./ui";

export interface ChangesResponse {
  previous: { kind: "version" | "company"; version: number; savedAt: string; company: string } | null;
  diff?: PlanDiff;
}

const day = (iso: string) => {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "" : d.toLocaleDateString(undefined, { dateStyle: "medium" });
};

/** Only http(s) links are rendered as links. */
const safeHref = (u: string) => (/^https?:\/\//i.test(u) ? u : undefined);

function Group({ kind, children }: { kind: "added" | "removed" | "updated"; children: ReactNode }) {
  const meta = {
    added: { label: "Added", icon: Plus, tone: "text-success" },
    removed: { label: "Removed", icon: Minus, tone: "text-danger" },
    updated: { label: "Changed", icon: ArrowRight, tone: "text-warning" },
  }[kind];
  return (
    <div className="space-y-1">
      <h5 className={`flex items-center gap-1 text-[11px] font-semibold uppercase tracking-wide ${meta.tone}`}>
        <meta.icon className="size-3" aria-hidden /> {meta.label}
      </h5>
      <ul className="space-y-1.5 text-sm">{children}</ul>
    </div>
  );
}

function Updated({ u }: { u: UpdatedItem }) {
  return (
    <li className="space-y-0.5 rounded-md bg-muted/50 px-2.5 py-1.5">
      {u.label && <div className="text-xs font-semibold">{u.label}</div>}
      <div className="text-muted-foreground line-through decoration-danger/50">
        <span className="sr-only">Before: </span>
        {u.before}
      </div>
      <div>
        <span className="sr-only">After: </span>
        {u.after}
      </div>
    </li>
  );
}

function Delta({ d }: { d: ItemDelta }) {
  return (
    <div className="space-y-3">
      {d.added.length > 0 && (
        <Group kind="added">
          {d.added.map((t, i) => (
            <li key={`a${i}`} className="border-l-2 border-success/60 pl-2.5">{t}</li>
          ))}
        </Group>
      )}
      {d.removed.length > 0 && (
        <Group kind="removed">
          {d.removed.map((t, i) => (
            <li key={`r${i}`} className="border-l-2 border-danger/60 pl-2.5 text-muted-foreground">{t}</li>
          ))}
        </Group>
      )}
      {d.updated.length > 0 && (
        <Group kind="updated">
          {d.updated.map((u, i) => (
            <Updated key={`u${i}`} u={u} />
          ))}
        </Group>
      )}
    </div>
  );
}

const hasItems = (d: ItemDelta) => d.added.length + d.removed.length + d.updated.length > 0;

function Section({ title, badge, children }: { title: string; badge?: ReactNode; children: ReactNode }) {
  return (
    <Card className="space-y-3 p-4">
      <div className="flex flex-wrap items-center gap-2">
        <h4 className="text-sm font-semibold">{title}</h4>
        {badge}
      </div>
      {children}
    </Card>
  );
}

export function ChangesView({ data }: { data: ChangesResponse }) {
  const { previous, diff } = data;
  if (!previous || !diff) return null;

  const against =
    previous.kind === "version"
      ? `Compared with version ${previous.version} of this plan`
      : `Compared with your earlier plan for ${previous.company} (version ${previous.version})`;

  return (
    <div className="space-y-4">
      <Card className="space-y-1 p-4">
        <h3 className="text-base font-semibold">What changed</h3>
        <p className="text-sm text-muted-foreground">
          {against}
          {day(previous.savedAt) && `, saved ${day(previous.savedAt)}`}.
        </p>
        {diff.total === 0 ? (
          <p className="text-sm">No material changes. Any differences were rewording only.</p>
        ) : (
          <>
            <p className="text-sm">
              <strong className="font-semibold">
                {diff.evidence} new {diff.evidence === 1 ? "source or changed figure" : "sources or changed figures"}
              </strong>
              {diff.total > diff.evidence && (
                <span className="text-muted-foreground">, plus {diff.total - diff.evidence} differences in the written plan.</span>
              )}
            </p>
            {diff.total > diff.evidence && (
              <p className="text-xs text-muted-foreground">
                Sources and verified figures show what changed in the world. The wording differences below also include the model phrasing the same facts differently, so read them with that in mind.
              </p>
            )}
          </>
        )}
      </Card>

      {diff.goal && (
        <Section title="Goal">
          <Updated u={{ before: diff.goal.before, after: diff.goal.after }} />
        </Section>
      )}

      {diff.numbers.length > 0 && (
        <Section title="Verified numbers">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[420px] text-sm">
              <thead>
                <tr className="border-b text-left text-xs uppercase tracking-wide text-muted-foreground">
                  <th className="py-1.5 pr-3 font-semibold">Measure</th>
                  <th className="py-1.5 pr-3 font-semibold">Before</th>
                  <th className="py-1.5 font-semibold">Now</th>
                </tr>
              </thead>
              <tbody>
                {diff.numbers.map((n) => (
                  <tr key={n.label} className="border-b last:border-0">
                    <th scope="row" className="py-1.5 pr-3 text-left font-medium">{n.label}</th>
                    <td className="py-1.5 pr-3 text-muted-foreground">{n.before ?? "\u2014"}</td>
                    <td className="py-1.5">{n.after ?? "\u2014"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Section>
      )}

      {diff.sections.map((s) => (
        <Section
          key={s.key}
          title={s.title}
          badge={
            s.confidence && (
              <span className="inline-flex items-center gap-1 text-xs text-muted-foreground">
                Confidence
                <Badge tone={levelTone(s.confidence.before)}>{s.confidence.before}</Badge>
                <ArrowRight className="size-3" aria-label="changed to" />
                <Badge tone={levelTone(s.confidence.after)}>{s.confidence.after}</Badge>
              </span>
            )
          }
        >
          {hasItems(s) && <Delta d={s} />}
        </Section>
      ))}

      {diff.scores.length > 0 && (
        <Section title={`Scores for the company (0-10)`}>
          <ul className="grid gap-1.5 text-sm" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 220px), 1fr))" }}>
            {diff.scores.map((s) => (
              <li key={s.label} className="flex items-center justify-between rounded-md bg-muted/50 px-2.5 py-1.5">
                <span>{s.label}</span>
                <span className="inline-flex items-center gap-1 font-medium">
                  <span className="text-muted-foreground">{s.before}</span>
                  <ArrowRight className="size-3" aria-label="changed to" />
                  {s.after}
                </span>
              </li>
            ))}
          </ul>
        </Section>
      )}

      {hasItems(diff.warnings) && (
        <Section title="Warnings">
          <Delta d={diff.warnings} />
        </Section>
      )}

      {(diff.sources.added.length > 0 || diff.sources.removed.length > 0) && (
        <Section title="Sources">
          {(["added", "removed"] as const).map((k) =>
            diff.sources[k].length ? (
              <Group key={k} kind={k}>
                {diff.sources[k].map((s) => (
                  <li key={s.url} className={k === "added" ? "border-l-2 border-success/60 pl-2.5" : "border-l-2 border-danger/60 pl-2.5 text-muted-foreground"}>
                    {safeHref(s.url) ? (
                      <a href={safeHref(s.url)} target="_blank" rel="noreferrer noopener" className="inline-flex max-w-full items-center gap-1 hover:underline">
                        <span className="truncate">{s.title || s.domain}</span>
                        <ExternalLink className="size-3 shrink-0" aria-hidden />
                      </a>
                    ) : (
                      s.title || s.domain
                    )}
                    <span className="ml-1.5 text-xs text-muted-foreground">{s.domain}</span>
                  </li>
                ))}
              </Group>
            ) : null,
          )}
        </Section>
      )}
    </div>
  );
}
