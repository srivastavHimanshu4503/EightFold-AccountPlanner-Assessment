"use client";

import type { ReactNode } from "react";
import { statsLine, type Brief } from "@/lib/brief";
import { CitedText } from "./CitedText";
import { fitTone, fitWord } from "./fit";
import { Badge, cn, levelTone } from "./ui";

/**
 * The one-page meeting brief, shown in the workspace and on the public share page. It takes a plain Brief (see
 * lib/brief.ts), so a server page can pass it straight in. Print styles keep it to one sheet.
 */

function Block({ title, children, className }: { title: string; children: ReactNode; className?: string }) {
  return (
    <section className={cn("break-inside-avoid space-y-1.5", className)}>
      <h3 className="text-[13px] font-semibold text-foreground">{title}</h3>
      <div className="text-[13.5px] leading-[1.55] text-ink-2 print:text-[11px] print:leading-[1.45]">{children}</div>
    </section>
  );
}

function List({ items, sources, ordered = false }: { items: string[]; sources: Brief["sources"]; ordered?: boolean }) {
  const Tag = ordered ? "ol" : "ul";
  return (
    <Tag className={cn("space-y-1 pl-5", ordered ? "list-decimal marker:tabular-nums marker:text-muted-foreground" : "list-disc marker:text-[#94A3B8]")}>
      {items.map((t, i) => (
        <li key={i} className="[overflow-wrap:anywhere]">
          <CitedText text={t} sources={sources} />
        </li>
      ))}
    </Tag>
  );
}

const date = (iso: string) => new Date(iso).toLocaleDateString("en-US", { dateStyle: "medium", timeZone: "UTC" });

export function BriefView({ brief, missingOutreach }: { brief: Brief; missingOutreach?: ReactNode }) {
  const s = brief.sources;
  const hasOutreach = !!(brief.contacts.length || brief.questions.length || brief.opener || brief.objections.length);
  const stats = statsLine(brief.stats);

  return (
    <article className="brief mx-auto max-w-4xl space-y-5 rounded-xl border bg-card p-5 sm:p-7 print:max-w-none print:space-y-3 print:rounded-none print:border-0 print:p-0">
      <header className="space-y-1 border-b pb-4 print:pb-2">
        <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
          <h2 className="text-xl font-bold tracking-[-0.02em] text-foreground [overflow-wrap:anywhere]">
            {brief.company}
            {brief.ticker && <span className="ml-2 font-mono text-sm font-medium text-muted-foreground">{brief.ticker}</span>}
          </h2>
          <p className="text-xs tabular-nums text-muted-foreground">
            Meeting brief · v{brief.version} · {date(brief.updatedAt)}
          </p>
        </div>
        <p className="text-sm text-ink-2 [overflow-wrap:anywhere]">
          <span className="text-muted-foreground">Goal:</span> {brief.goal}
          {brief.tailoredTo && (
            <>
              <span className="text-muted-foreground"> · For </span>
              {brief.tailoredTo}
            </>
          )}
        </p>
      </header>

      {brief.caution && (
        <p className="rounded-lg border border-warning/30 bg-[#FFFBEB] px-3 py-2 text-[13px] leading-snug text-[#78350F] print:py-1 print:text-[10.5px]">
          <CitedText text={brief.caution.text} sources={s} />
          {brief.caution.total > 1 && <span> (and {brief.caution.total - 1} more in the full plan)</span>}
        </p>
      )}

      <div className="grid gap-x-8 gap-y-5 md:grid-cols-2 print:grid-cols-2 print:gap-x-6 print:gap-y-3">
        <div className="space-y-5 print:space-y-3">
          <Block title="Company">
            <p className="[overflow-wrap:anywhere]">
              <CitedText text={brief.overview} sources={s} />
            </p>
            {brief.numbers && (
              <p className={cn("mt-2 [overflow-wrap:anywhere]", brief.numbers.verified && "rounded-md bg-muted px-2.5 py-1.5 text-[13px] font-medium tabular-nums text-foreground print:text-[10.5px]")}>
                <CitedText text={brief.numbers.text} sources={s} />
                {brief.numbers.verified && <span className="ml-1 font-normal text-muted-foreground">(verified market data)</span>}
              </p>
            )}
          </Block>

          {brief.fit && (
            <Block title="Fit">
              <div className="flex items-baseline gap-3">
                {brief.fit.score !== undefined && (
                  <p className="shrink-0 whitespace-nowrap">
                    <span className={cn("text-2xl font-bold tabular-nums tracking-[-0.02em] print:text-lg", fitTone(brief.fit.score))}>{brief.fit.score}</span>
                    <span className="text-muted-foreground">/10</span>
                    <span className="ml-1.5 font-medium text-foreground">{fitWord(brief.fit.score)}</span>
                  </p>
                )}
                {brief.fit.level && (
                  <Badge tone={levelTone(brief.fit.level)} className="print:hidden">
                    {brief.fit.level}
                  </Badge>
                )}
              </div>
              <p className="mt-1 [overflow-wrap:anywhere]">
                <CitedText text={brief.fit.reason} sources={s} />
              </p>
            </Block>
          )}

          {brief.priorities.length > 0 && (
            <Block title="Their priorities">
              <List items={brief.priorities} sources={s} />
            </Block>
          )}
          {brief.painPoints.length > 0 && (
            <Block title="Their pain points">
              <List items={brief.painPoints} sources={s} />
            </Block>
          )}
        </div>

        <div className="space-y-5 print:space-y-3">
          {!hasOutreach && missingOutreach}
          {brief.contacts.length > 0 && (
            <Block title="Who to contact">
              <List items={brief.contacts} sources={s} />
            </Block>
          )}
          {brief.questions.length > 0 && (
            <Block title="Questions to ask">
              <List items={brief.questions} sources={s} ordered />
            </Block>
          )}
          {brief.opener && (
            <Block title="Call opener">
              <p className="[overflow-wrap:anywhere]">
                <CitedText text={brief.opener} sources={s} />
              </p>
            </Block>
          )}
          {brief.objections.length > 0 && (
            <Block title="Likely objections">
              <List items={brief.objections} sources={s} />
            </Block>
          )}
        </div>
      </div>

      {(s.length > 0 || stats) && (
        <footer className="space-y-2 border-t pt-4 text-xs text-muted-foreground print:pt-2 print:text-[9px]">
          {s.length > 0 && (
            <ol className="grid gap-x-6 gap-y-1 sm:grid-cols-2 print:grid-cols-2">
              {s.map((src) => (
                <li key={src.id} className="flex min-w-0 gap-1.5">
                  <span className="w-5 shrink-0 text-right tabular-nums">{src.id}</span>
                  {/^https?:\/\//i.test(src.url) ? (
                    <a href={src.url} target="_blank" rel="noreferrer noopener" className="truncate text-primary hover:underline print:text-muted-foreground">
                      {src.title}
                    </a>
                  ) : (
                    <span className="truncate">{src.title}</span>
                  )}
                  <span className="shrink-0">{src.domain}</span>
                </li>
              ))}
            </ol>
          )}
          {stats && <p className="tabular-nums">{stats}.</p>}
        </footer>
      )}
    </article>
  );
}
