"use client";

import { useEffect, useId, useState } from "react";
import { CalendarClock } from "lucide-react";
import type { Watch } from "@/lib/store/types";
import { Spinner } from "./ui";

interface WatchInfo {
  watch: Watch | null;
  /** False when the server has no scheduler configured, so nothing would ever run a refresh. */
  available: boolean;
  intervals: number[];
  max: number;
}

const LABEL: Record<number, string> = { 24: "Daily", 168: "Weekly", 720: "Monthly" };

const when = (iso?: string) => {
  const d = iso ? new Date(iso) : null;
  return d && !Number.isNaN(d.getTime()) ? d.toLocaleDateString(undefined, { dateStyle: "medium" }) : "";
};

/** Lets the owner put a plan on a re-research schedule. Renders nothing when the server cannot run one. */
export function WatchControl({ planId, planVersion, disabled, onChanged }: { planId: string; planVersion: number; disabled?: boolean; onChanged?: () => void }) {
  // Stored with the plan it belongs to (and its version, since a refresh changes the status), so a stale
  // answer is never shown for another plan and no state has to be reset when the plan changes.
  const key = `${planId}:${planVersion}`;
  const [loaded, setLoaded] = useState<{ key: string; info: WatchInfo | null } | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<{ key: string; text: string } | null>(null);
  const selectId = useId();

  useEffect(() => {
    const ctrl = new AbortController();
    fetch(`/api/plans/${planId}/watch`, { signal: ctrl.signal, cache: "no-store" })
      .then((r) => (r.ok ? (r.json() as Promise<WatchInfo>) : null))
      .then((info) => setLoaded({ key, info }))
      .catch(() => {
        if (!ctrl.signal.aborted) setLoaded({ key, info: null });
      });
    return () => ctrl.abort();
  }, [planId, key]);

  const info = loaded && loaded.key === key ? loaded.info : null;
  if (!info || !info.available) return null;

  const change = async (value: string) => {
    setSaving(true);
    setError(null);
    try {
      const res = await fetch(`/api/plans/${planId}/watch`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ everyHours: value ? Number(value) : null }),
      });
      const body = (await res.json().catch(() => ({}))) as Partial<WatchInfo> & { error?: string };
      if (!res.ok) throw new Error(body.error ?? `Could not save (${res.status}).`);
      setLoaded({ key, info: { ...info, watch: body.watch ?? null } });
      onChanged?.(); // the sidebar shows the schedule too
    } catch (err) {
      setError({ key, text: err instanceof Error ? err.message : "Could not save." });
    } finally {
      setSaving(false);
    }
  };

  const w = info.watch;
  const status = !w
    ? null
    : w.lastStatus === "failed"
      ? `Last check ${when(w.lastRunAt)} failed${w.lastError ? `: ${w.lastError}` : "."} Next try ${when(w.nextRunAt)}.`
      : w.lastRunAt
        ? `Last checked ${when(w.lastRunAt)}: ${w.lastChanges ? `${w.lastChanges} new ${w.lastChanges === 1 ? "source or figure" : "sources or figures"} (see the Changes tab)` : "no new sources or figures"}. Next check ${when(w.nextRunAt)}.`
        : `First check ${when(w.nextRunAt)}.`;

  return (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-1 pb-2 text-xs text-muted-foreground">
      <CalendarClock className="size-3.5 shrink-0" aria-hidden />
      <label htmlFor={selectId}>Re-research</label>
      <select
        id={selectId}
        value={w ? String(w.everyHours) : ""}
        disabled={disabled || saving}
        onChange={(e) => void change(e.target.value)}
        className="h-7 rounded-md border bg-card px-1.5 text-xs text-foreground disabled:opacity-60"
      >
        <option value="">Off</option>
        {info.intervals.map((h) => (
          <option key={h} value={h}>
            {LABEL[h] ?? `Every ${h} h`}
          </option>
        ))}
      </select>
      {saving && <Spinner className="size-3" />}
      {status && <span className="min-w-0 [overflow-wrap:anywhere]">{status}</span>}
      {error?.key === key && (
        <span role="alert" className="text-danger">
          {error.text}
        </span>
      )}
    </div>
  );
}
