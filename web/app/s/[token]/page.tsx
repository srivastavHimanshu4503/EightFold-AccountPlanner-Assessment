import { cache } from "react";
import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { BriefView } from "@/components/BriefView";
import { PlanView } from "@/components/PlanView";
import { buildBrief } from "@/lib/brief";
import { planStore } from "@/lib/db";
import { env } from "@/lib/env";
import { isShareToken } from "@/lib/share";

/**
 * The public, read-only page a share link opens. No account and no app chrome: the brief, then the full plan.
 * Unknown, ended and expired links all answer the same 404, so a link cannot be probed. Headers that keep the token
 * out of caches, search engines and Referer are set in next.config.ts.
 */
export const dynamic = "force-dynamic";

const open = cache(async (token: string) => {
  if (!env.allowSharing || !isShareToken(token)) return null;
  return (await planStore()).openShare(token);
});

export async function generateMetadata({ params }: PageProps<"/s/[token]">): Promise<Metadata> {
  const found = await open((await params).token);
  return {
    title: found ? `${found.plan.company}: meeting brief` : "Link not available",
    robots: { index: false, follow: false },
    referrer: "no-referrer",
  };
}

export default async function SharedPlanPage({ params }: PageProps<"/s/[token]">) {
  const { token } = await params;
  const found = await open(token);
  if (!found) notFound();
  const { plan } = found;

  return (
    <main className="min-h-dvh bg-background px-4 py-6 sm:px-8 sm:py-10 print:bg-white print:p-0">
      <div className="mx-auto max-w-4xl space-y-6 print:max-w-none">
        <div className="flex flex-wrap items-center justify-between gap-3 text-sm print:hidden">
          <p className="text-muted-foreground">
            A read-only account plan shared from Account Planner. The link stops working on{" "}
            {new Date(found.share.expiresAt).toLocaleDateString("en-US", { dateStyle: "medium", timeZone: "UTC" })}.
          </p>
          <a href={`/s/${token}/pdf`} className="inline-flex h-8 items-center rounded-lg border bg-card px-3 text-sm font-medium hover:bg-muted">
            Download PDF
          </a>
        </div>

        <BriefView brief={buildBrief(plan)} />

        <section aria-label="Full plan" className="space-y-4 print:hidden">
          <h2 className="text-lg font-bold tracking-[-0.01em]">Full plan</h2>
          <PlanView plan={plan} busy readOnly />
        </section>
      </div>
    </main>
  );
}
