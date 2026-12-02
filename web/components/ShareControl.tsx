"use client";

import { useEffect, useState } from "react";
import { Check, Copy, Link2 } from "lucide-react";
import { postJson } from "@/lib/client/auth";
import { Button } from "./ui";

interface ShareInfo {
  path: string;
  createdAt: string;
  expiresAt: string;
}

const day = (iso: string) => new Date(iso).toLocaleDateString(undefined, { dateStyle: "medium" });

/** Make, copy, replace or end the read-only link to one plan. Hidden when the server has sharing turned off. */
export function ShareControl({ planId, disabled }: { planId: string; disabled?: boolean }) {
  const [state, setState] = useState<{ planId: string; share: ShareInfo | null; enabled: boolean } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    const ctrl = new AbortController();
    fetch(`/api/plans/${planId}/share`, { signal: ctrl.signal, cache: "no-store" })
      .then((r) => (r.ok ? (r.json() as Promise<{ share: ShareInfo | null; enabled: boolean }>) : null))
      .then((d) => d && setState({ planId, share: d.share, enabled: d.enabled }))
      .catch(() => undefined);
    return () => ctrl.abort();
  }, [planId]);

  const current = state?.planId === planId ? state : null;
  if (!current || !current.enabled) return null;
  const url = current.share ? `${window.location.origin}${current.share.path}` : "";

  const make = async () => {
    setBusy(true);
    setError(null);
    const res = await postJson<{ share: ShareInfo }>(`/api/plans/${planId}/share`, {});
    setBusy(false);
    if (!res.ok) return setError(res.data.error ?? "Could not make a link.");
    setState({ planId, share: res.data.share, enabled: true });
  };
  const stop = async () => {
    setBusy(true);
    setError(null);
    const res = await postJson(`/api/plans/${planId}/share`, {}, "DELETE");
    setBusy(false);
    if (!res.ok) return setError(res.data.error ?? "Could not end the link.");
    setState({ planId, share: null, enabled: true });
  };
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(url);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      /* clipboard blocked: the link is selectable in the box */
    }
  };

  return (
    <div className="space-y-2">
      {!current.share ? (
        <div className="flex flex-wrap items-center gap-3">
          <Button size="sm" variant="secondary" onClick={() => void make()} loading={busy} disabled={disabled}>
            <Link2 className="size-3.5" aria-hidden /> Make a share link
          </Button>
          <p className="text-xs text-muted-foreground">A read-only page for your manager or team. No account needed to open it.</p>
        </div>
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-2">
            <label htmlFor={`share-${planId}`} className="sr-only">
              Share link
            </label>
            <input
              id={`share-${planId}`}
              readOnly
              value={url}
              onFocus={(e) => e.currentTarget.select()}
              className="h-8 min-w-0 flex-1 basis-64 rounded-lg border bg-background px-2.5 font-mono text-xs text-foreground outline-none focus:border-primary"
            />
            <Button size="sm" variant="secondary" onClick={() => void copy()} aria-label="Copy share link">
              {copied ? <Check className="size-3.5" aria-hidden /> : <Copy className="size-3.5" aria-hidden />}
              <span aria-live="polite">{copied ? "Copied" : "Copy"}</span>
            </Button>
            <Button size="sm" variant="secondary" onClick={() => void make()} disabled={busy || disabled} title="The old link stops working">
              New link
            </Button>
            <Button size="sm" variant="danger" onClick={() => void stop()} disabled={busy}>
              Stop sharing
            </Button>
          </div>
          <p className="text-xs leading-snug text-muted-foreground">
            Anyone with this link can read this plan, including who to contact and the call opener, until {day(current.share.expiresAt)}. It always shows the latest version.
          </p>
        </>
      )}
      {error && (
        <p role="alert" className="text-xs text-danger">
          {error}
        </p>
      )}
    </div>
  );
}
