/** Pieces of the watch (scheduled re-research) logic that both stores share. */
import { SCHEDULE_SLACK_HOURS, type Watch } from "./types";

export interface WatchRow {
  plan_id: string;
  every_hours: number;
  next_run_at: string;
  last_run_at: string | null;
  last_status: string | null;
  last_error: string | null;
  last_changes: number | null;
  notify_email: number;
  last_notified_at: string | null;
  last_notify_error: string | null;
}

export function toWatch(r: WatchRow): Watch {
  return {
    planId: r.plan_id,
    everyHours: r.every_hours,
    nextRunAt: r.next_run_at,
    ...(r.last_run_at ? { lastRunAt: r.last_run_at } : {}),
    ...(r.last_status === "ok" || r.last_status === "failed" ? { lastStatus: r.last_status } : {}),
    ...(r.last_error ? { lastError: r.last_error } : {}),
    ...(r.last_changes !== null && r.last_changes !== undefined ? { lastChanges: r.last_changes } : {}),
    notify: Number(r.notify_email) === 1,
    ...(r.last_notified_at ? { lastNotifiedAt: r.last_notified_at } : {}),
    ...(r.last_notify_error ? { lastNotifyError: r.last_notify_error } : {}),
  };
}

export const addHours = (from: Date, hours: number) => new Date(from.getTime() + hours * 3_600_000).toISOString();

/** When a plan on an `everyHours` schedule is next due, counted from `from` (see SCHEDULE_SLACK_HOURS). */
export const nextRunAt = (from: Date, everyHours: number) => addHours(from, everyHours - SCHEDULE_SLACK_HOURS);

/** Error text is stored for display, so keep it short and single-line. */
export const shortError = (e: string | undefined) => (e ? e.replace(/\s+/g, " ").trim().slice(0, 300) : null);
