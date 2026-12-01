"use client";

import { useState } from "react";
import Link from "next/link";
import { Check, Copy, RefreshCw } from "lucide-react";
import { OUTREACH_KEYS, SECTION_TITLES, type AccountPlan, type SectionKey } from "@/lib/schemas";
import { CitedText } from "./CitedText";
import { Citations } from "./PlanView";
import { Badge, Button, Panel, cn, levelTone } from "./ui";

/** The message the "Write outreach" buttons send. The router recognises it without a model call. */
export const WRITE_OUTREACH_MESSAGE = "Write the outreach for this plan";

/** Text to paste into an email or a dialer: citation markers belong in the plan, not in what the buyer reads. */
export const forSending = (s: string) =>
  s
    .replace(/\s?\[\d{1,3}\]/g, "")
    .replace(/[ \t]+\n/g, "\n")
    .trim();

/** "VP of Risk - owns losses - lead with X" -> ["VP of Risk", "owns losses - lead with X"]. */
const splitLead = (s: string): [string, string] => {
  const m = /^([^\n]{2,90}?)\s+[-\u2013\u2014:]\s+([\s\S]+)$/.exec(s);
  return m ? [m[1], m[2]] : [s, ""];
};

export const fitWord = (score: number) => (score >= 7 ? "Strong fit" : score >= 4 ? "Possible fit" : "Weak fit");

function CopyButton({ text, label }: { text: string; label: string }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(forSending(text));
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      /* clipboard blocked (insecure origin or permissions): the text is still selectable */
    }
  };
  return (
    <Button size="sm" variant="secondary" onClick={() => void copy()} aria-label={`Copy ${label}`}>
      {copied ? <Check className="size-3.5" aria-hidden /> : <Copy className="size-3.5" aria-hidden />}
      <span aria-live="polite">{copied ? "Copied" : "Copy"}</span>
    </Button>
  );
}

function Section({ k, plan, actions, children }: { k: SectionKey; plan: AccountPlan; actions?: React.ReactNode; children: React.ReactNode }) {
  const conf = plan.confidence?.[k];
  return (
    <Panel className="min-w-0">
      <header className="mb-3 flex min-h-7 items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-foreground">{SECTION_TITLES[k]}</h3>
        <div className="flex items-center gap-2">
          {conf && (
            <Badge tone={levelTone(conf.level)} title={conf.rationale}>
              {conf.level}
            </Badge>
          )}
          {actions}
        </div>
      </header>
      <div className="text-sm leading-[1.6] text-ink-2">{children}</div>
      <Citations ids={plan.citations?.[k] ?? []} sources={plan.sources} />
    </Panel>
  );
}

function LeadList({ items, plan }: { items: string[]; plan: AccountPlan }) {
  return (
    <ul className="space-y-2.5">
      {items.map((item, i) => {
        const [lead, rest] = splitLead(item);
        return (
          <li key={i} className="[overflow-wrap:anywhere]">
            <span className="font-medium text-foreground">
              <CitedText text={lead} sources={plan.sources} />
            </span>
            {rest && (
              <p>
                <CitedText text={rest} sources={plan.sources} />
              </p>
            )}
          </li>
        );
      })}
    </ul>
  );
}

export function OutreachView({ plan, busy, onRefresh, hasProfile }: { plan: AccountPlan; busy: boolean; onRefresh: (text: string) => void; hasProfile: boolean | null }) {
  const written = OUTREACH_KEYS.some((k) => {
    const v = plan[k];
    return Array.isArray(v) ? v.length > 0 : !!v;
  });
  const write = () => onRefresh(WRITE_OUTREACH_MESSAGE);

  const forWhom = plan.tailoredTo ? (
    <>
      Written for <span className="font-medium text-foreground">{plan.tailoredTo}</span>.{" "}
      <Link href="/profile" className="text-primary hover:underline">
        Edit what you sell
      </Link>
    </>
  ) : (
    <>
      Written for the goal you typed, not for a product.{" "}
      <Link href="/profile" className="text-primary hover:underline">
        {hasProfile ? "Your product is set: rewrite to use it" : "Describe what you sell"}
      </Link>{" "}
      for outreach that fits it.
    </>
  );

  if (!written) {
    return (
      <Panel className="max-w-2xl space-y-3">
        <h3 className="text-sm font-semibold">No outreach yet</h3>
        <p className="text-sm leading-relaxed text-ink-2">
          This plan was made before outreach existed. Write it now: who to contact, questions for the first call, a first email, a call opener and answers to likely objections, each tied to a fact in the research.
        </p>
        {!hasProfile && (
          <p className="text-sm text-ink-2">
            <Link href="/profile" className="text-primary hover:underline">
              Describe what you sell
            </Link>{" "}
            first and it will be written for your product.
          </p>
        )}
        <Button variant="primary" onClick={write} disabled={busy} loading={busy}>
          Write outreach
        </Button>
      </Panel>
    );
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <p className="max-w-prose text-sm text-ink-2">{forWhom}</p>
        <Button size="sm" variant="secondary" onClick={write} disabled={busy} aria-label="Rewrite the outreach">
          <RefreshCw className="size-3.5" aria-hidden /> Rewrite
        </Button>
      </div>

      {plan.fit_assessment && (
        <Section k="fit_assessment" plan={plan}>
          <div className="flex flex-wrap items-baseline gap-x-4 gap-y-2">
            {plan.fit_score !== undefined && (
              <p className="shrink-0">
                <span className={cn("text-2xl font-bold tabular-nums tracking-[-0.02em]", plan.fit_score >= 7 ? "text-primary" : plan.fit_score >= 4 ? "text-foreground" : "text-danger")}>
                  {plan.fit_score}
                </span>
                <span className="text-sm text-muted-foreground">/10</span>
                <span className="ml-2 text-sm font-medium text-foreground">{fitWord(plan.fit_score)}</span>
              </p>
            )}
            <p className="min-w-0 flex-1 basis-80 [overflow-wrap:anywhere]">
              <CitedText text={plan.fit_assessment} sources={plan.sources} />
            </p>
          </div>
        </Section>
      )}

      <div className="grid gap-x-8 gap-y-5" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 340px), 1fr))" }}>
        {!!plan.contacts?.length && (
          <Section k="contacts" plan={plan}>
            <LeadList items={plan.contacts} plan={plan} />
          </Section>
        )}
        {!!plan.discovery_questions?.length && (
          <Section k="discovery_questions" plan={plan} actions={<CopyButton text={plan.discovery_questions.map((q, i) => `${i + 1}. ${q}`).join("\n")} label="discovery questions" />}>
            <ol className="list-decimal space-y-1.5 pl-5 marker:tabular-nums marker:text-muted-foreground">
              {plan.discovery_questions.map((q, i) => (
                <li key={i} className="[overflow-wrap:anywhere]">
                  <CitedText text={q} sources={plan.sources} />
                </li>
              ))}
            </ol>
          </Section>
        )}
      </div>

      {plan.outreach_email && (
        <Section k="outreach_email" plan={plan} actions={<CopyButton text={plan.outreach_email} label="first email" />}>
          <div className="max-w-[68ch] space-y-2 rounded-lg border bg-background px-4 py-3 [overflow-wrap:anywhere]">
            {plan.outreach_email.split(/\n+/).map((line, i) =>
              i === 0 && /^subject:/i.test(line) ? (
                <p key={i} className="border-b pb-2 font-medium text-foreground">
                  <CitedText text={line} sources={plan.sources} />
                </p>
              ) : (
                <p key={i}>
                  <CitedText text={line} sources={plan.sources} />
                </p>
              ),
            )}
          </div>
          <p className="mt-2 text-xs text-muted-foreground">Copy removes the source numbers. Check the facts against the sources before you send it.</p>
        </Section>
      )}

      <div className="grid gap-x-8 gap-y-5" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(min(100%, 340px), 1fr))" }}>
        {plan.call_opener && (
          <Section k="call_opener" plan={plan} actions={<CopyButton text={plan.call_opener} label="call opener" />}>
            <p className="[overflow-wrap:anywhere]">
              <CitedText text={plan.call_opener} sources={plan.sources} />
            </p>
          </Section>
        )}
        {!!plan.objections?.length && (
          <Section k="objections" plan={plan}>
            <LeadList items={plan.objections} plan={plan} />
          </Section>
        )}
      </div>
    </div>
  );
}
