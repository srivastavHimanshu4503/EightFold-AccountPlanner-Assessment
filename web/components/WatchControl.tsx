"use client";

import { useEffect, useId, useState } from "react";
import { CalendarClock } from "lucide-react";
import type { Watch } from "@/lib/store/types";
import { Spinner, cn } from "./ui";

interface WatchInfo {
  watch: Watch | null;
  /** False when the server has no scheduler configured, so nothing would ever run a refresh. */
  available: boolean;
  intervals: number[];
  max: number;
  /** "Email me" needs email set up on the server and a signed-in account (a guest has no address). */
  alerts?: { available: boolean; signedIn: boolean; to?: string };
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
  const notifyId = useId();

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

  const save = async (change: { everyHours?: number | null; notify?: boolean }) => {
    setSaving(true);
    setError(null);
    // The checkbox ticks at once; if the server refuses, the catch below puts it back.
    if (change.notify !== undefined && info.watch) setLoaded({ key, info: { ...info, watch: { ...info.watch, notify: change.notify } } });
    try {
      const res = await fetch(`/api/plans/${planId}/watch`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(change),
      });
      const body = (await res.json().catch(() => ({}))) as Partial<WatchInfo> & { error?: string };
      if (!res.ok) throw new Error(body.error ?? `Could not save (${res.status}).`);
      setLoaded({ key, info: { ...info, watch: body.watch ?? null } });
      onChanged?.(); // the sidebar shows the schedule too
    } catch (err) {
      setLoaded({ key, info }); // undo the optimistic change
      setError({ key, text: err instanceof Error ? err.message : "Could not save." });
    } finally {
      setSaving(false);
    }
  };

  const change = (value: string) => save({ everyHours: value ? Number(value) : null });
  const w = info.watch;
  const alerts = info.alerts;
  const status = !w
    ? null
    : w.lastStatus === "failed"
      ? `Last check ${when(w.lastRunAt)} failed${w.lastError ? `: ${w.lastError}` : "."} Next try ${when(w.nextRunAt)}.`
      : w.lastRunAt
        ? `Last checked ${when(w.lastRunAt)}: ${w.lastChanges ? `${w.lastChanges} new ${w.lastChanges === 1 ? "source or figure" : "sources or figures"} (see the Changes tab)` : "no new sources or figures"}. Next check ${when(w.nextRunAt)}.`
        : `First check ${when(w.nextRunAt)}.`;
  const alertStatus = !w?.notify
    ? null
    : w.lastNotifyError
      ? `Last alert not sent: ${w.lastNotifyError}`
      : w.lastNotifiedAt
        ? `Last alert sent ${when(w.lastNotifiedAt)}.`
        : alerts?.to
          ? `Emails ${alerts.to} when a check finds something new.`
          : null;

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
      {w && alerts?.available && alerts.signedIn && (
        <span className="flex basis-full flex-wrap items-center gap-x-2 gap-y-1 pl-5">
          <input
            id={notifyId}
            type="checkbox"
            checked={w.notify}
            disabled={disabled || saving}
            onChange={(e) => void save({ notify: e.target.checked })}
            className="size-3.5 accent-[var(--primary)] disabled:opacity-60"
          />
          <label htmlFor={notifyId} className="text-foreground">
            Email me
          </label>
          {alertStatus && <span className={cn("min-w-0 [overflow-wrap:anywhere]", w.lastNotifyError && "text-danger")}>{alertStatus}</span>}
        </span>
      )}
      {w && alerts?.available && !alerts.signedIn && (
        <span className="basis-full pl-5">
          <a href="/signin" className="text-primary hover:underline">
            Sign in
          </a>{" "}
          to get an email when a check finds something new.
        </span>
      )}
      {error?.key === key && (
        <span role="alert" className="text-danger">
          {error.text}
        </span>
      )}
    </div>
  );
}
