"use client";

import type { AccountPlan } from "@/lib/schemas";
import { ExportMenu } from "./ExportMenu";
import { ProviderMenu } from "./ProviderMenu";
import { Spinner } from "./ui";
import type { Health } from "./types";

const pill = "inline-flex shrink-0 items-center gap-1.5 rounded-full bg-muted px-2.5 py-1 text-xs font-medium text-[#475569]";

/** The workspace header: which account is open on the left, the two consolidated menus on the right. */
export function TopBar({
  plan,
  draft,
  draftStage,
  health,
  busy,
}: {
  plan: AccountPlan | null;
  draft: AccountPlan | null;
  draftStage: "writing" | "reviewing";
  health: Health | null;
  busy: boolean;
}) {
  const live = draft && !plan ? draft : null;
  return (
    <header className="flex min-h-14 shrink-0 flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b bg-card px-4 py-2 sm:px-6">
      <div className="flex min-w-0 items-center gap-3">
        <h1 className="truncate text-xl font-bold tracking-[-0.02em] text-foreground">
          {plan ? (
            <>
              {plan.company} <span aria-hidden>·</span> v{plan.version}
              <span className="sr-only">, version {plan.version}</span>
            </>
          ) : live ? (
            live.company
          ) : (
            "New research"
          )}
        </h1>
        {plan && (
          <>
            <span className={pill}>
              {plan.sources.length} {plan.sources.length === 1 ? "source" : "sources"}
            </span>
            {plan.ticker && <span className={`${pill} font-mono`}>{plan.ticker}</span>}
          </>
        )}
        {live && (
          <span className={`${pill} bg-accent text-accent-foreground`}>
            <Spinner className="size-3" /> {draftStage === "writing" ? "Writing the plan" : "Reviewing and building charts"}
          </span>
        )}
      </div>
      <div className="flex items-center gap-2">
        <ProviderMenu health={health} plan={plan} />
        <ExportMenu plan={plan} busy={busy} />
      </div>
    </header>
  );
}
