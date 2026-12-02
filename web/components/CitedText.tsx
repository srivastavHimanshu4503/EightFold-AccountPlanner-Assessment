"use client";

import { Fragment } from "react";
import { splitCitations } from "@/lib/agent/citations";
import type { Source } from "@/lib/schemas";

/** Renders text, turning each `[n]` marker into a small link to the source it cites. */
export function CitedText({ text, sources }: { text: string; sources: Source[] }) {
  const byId = new Map(sources.map((s) => [s.id, s]));
  return (
    <>
      {splitCitations(text).map((part, i) => {
        if ("text" in part) return <Fragment key={i}>{part.text}</Fragment>;
        const src = byId.get(part.id);
        // A marker with no matching source (should not happen after server-side cleaning) is shown as plain text.
        if (!src) return <Fragment key={i}>[{part.id}]</Fragment>;
        return (
          <a
            key={i}
            href={src.url}
            target="_blank"
            rel="noreferrer noopener"
            title={`${src.title} (${src.domain})`}
            aria-label={`Source ${src.id}: ${src.title}`}
            className="mx-px inline-block -translate-y-px rounded bg-accent min-w-4 px-1 text-center align-baseline text-[11px] font-semibold leading-4 text-accent-foreground no-underline hover:bg-primary hover:text-primary-foreground"
          >
            {src.id}
          </a>
        );
      })}
    </>
  );
}
