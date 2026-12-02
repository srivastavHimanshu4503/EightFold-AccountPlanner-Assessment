"use client";

import { useState } from "react";
import { Loader2 } from "lucide-react";
import type { AccountPlan } from "@/lib/schemas";
import { Popover } from "./Popover";

const EXPORTS = [
  { format: "brief", label: "Meeting brief", hint: "One page: fit, who to contact, what to ask" },
  { format: "pdf", label: "PDF", hint: "Formatted report" },
  { format: "pptx", label: "Slides", hint: "PowerPoint deck" },
  { format: "md", label: "Markdown", hint: "Plain text with headings" },
  { format: "csv", label: "CSV", hint: "One row per account, for spreadsheets and CRM import" },
  { format: "json", label: "JSON", hint: "Full plan and chart data, for scripts" },
] as const;

/** One menu for every export format. Exports the saved plan, so it is off until there is one. */
export function ExportMenu({ plan, busy }: { plan: AccountPlan | null; busy: boolean }) {
  const [exporting, setExporting] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const download = async (format: string) => {
    if (!plan) return;
    setExporting(format);
    setError(null);
    try {
      const res = await fetch(`/api/export/${plan.id}?format=${format}`);
      if (!res.ok) {
        const body = (await res.json().catch(() => ({}))) as { error?: string };
        throw new Error(body.error ?? `Export failed (${res.status}).`);
      }
      const url = URL.createObjectURL(await res.blob());
      const a = document.createElement("a");
      a.href = url;
      a.download = `${plan.company.replace(/[^A-Za-z0-9._-]+/g, "_")}_${format === "brief" ? "Meeting_Brief.pdf" : `Account_Plan.${format}`}`;
      document.body.append(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10_000);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Export failed.");
    } finally {
      setExporting(null);
    }
  };

  const disabled = !plan || busy || !!exporting;

  return (
    <div className="relative">
      <Popover
        menu
        disabled={disabled}
        title={plan ? "Export this plan" : "Research a company to export its plan"}
        label={
          exporting ? (
            <>
              <Loader2 className="size-4 animate-spin" aria-hidden /> Exporting
            </>
          ) : (
            "Export"
          )
        }
        panelClassName="w-64"
      >
        {({ close }) =>
          EXPORTS.map((x) => (
            <button
              key={x.format}
              type="button"
              role="menuitem"
              onClick={() => {
                close();
                void download(x.format);
              }}
              className="flex w-full flex-col rounded-md px-3 py-2 text-left hover:bg-muted focus-visible:bg-muted focus-visible:outline-none"
            >
              <span className="text-sm font-medium">{x.label}</span>
              <span className="text-xs text-muted-foreground">{x.hint}</span>
            </button>
          ))
        }
      </Popover>
      {error && (
        <div role="alert" className="absolute right-0 top-full z-40 mt-2 flex w-72 items-start gap-2 rounded-lg border border-danger/30 bg-[#FEF2F2] p-2.5 text-xs text-danger shadow-pop">
          <span className="min-w-0 flex-1 [overflow-wrap:anywhere]">{error}</span>
          <button type="button" onClick={() => setError(null)} aria-label="Dismiss" className="shrink-0 font-medium underline">
            Dismiss
          </button>
        </div>
      )}
    </div>
  );
}
