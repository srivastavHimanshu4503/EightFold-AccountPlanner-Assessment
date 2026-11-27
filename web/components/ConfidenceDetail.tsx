"use client";

import { AlertTriangle, ExternalLink } from "lucide-react";
import { describeEvidence, type ConfidenceExplanation } from "@/lib/confidence";
import type { Source } from "@/lib/schemas";
import { CitedText } from "./CitedText";
import { Badge } from "./ui";

/** Why a section has the confidence level it has: the model's reasoning plus the evidence behind it. */
export function ConfidenceDetail({ id, explanation: e, allSources }: { id: string; explanation: ConfidenceExplanation; allSources: Source[] }) {
  return (
    <div id={id} role="region" aria-label="Why this confidence" className="mb-3 space-y-2 rounded-lg border bg-muted/40 px-3 py-2.5 text-xs">
      {e.rationale ? (
        <p className="leading-relaxed [overflow-wrap:anywhere]">
          <CitedText text={e.rationale} sources={allSources} />
        </p>
      ) : (
        <p className="text-muted-foreground">The model gave no reason for this rating.</p>
      )}

      <p className="text-muted-foreground">{e.verified ? "Verified market data from Yahoo Finance. " : ""}{describeEvidence(e)}</p>

      {e.sources.length > 0 && (
        <ul className="space-y-1">
          {e.sources.map((s) => (
            <li key={s.id} className="flex items-baseline gap-2">
              <span className="w-4 shrink-0 text-right tabular-nums text-muted-foreground">{s.id}</span>
              {/^https?:\/\//i.test(s.url) ? (
                <a href={s.url} target="_blank" rel="noreferrer noopener" className="inline-flex min-w-0 items-center gap-1 text-primary hover:underline">
                  <span className="truncate">{s.title || s.domain}</span>
                  <ExternalLink className="size-3 shrink-0" aria-hidden />
                </a>
              ) : (
                <span className="truncate">{s.title || s.domain}</span>
              )}
              <span className="shrink-0 text-muted-foreground">{s.domain}</span>
              <Badge className="ml-auto shrink-0">{s.kind}</Badge>
            </li>
          ))}
        </ul>
      )}

      {e.caution && (
        <p className="flex gap-1.5 rounded-md border border-warning/40 bg-warning/10 px-2 py-1.5">
          <AlertTriangle className="mt-0.5 size-3.5 shrink-0 text-warning" aria-hidden />
          <span>{e.caution}</span>
        </p>
      )}
    </div>
  );
}
