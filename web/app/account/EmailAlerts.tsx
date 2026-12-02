"use client";

import { useEffect, useState } from "react";
import { Button, Card } from "@/components/ui";
import { postJson } from "@/lib/client/auth";

interface Status {
  configured: boolean;
  problem?: string;
  to: string;
  linksTo: string | null;
}

/** Whether alerts can be emailed to this account, and a button to check the mail settings with a real message. */
export function EmailAlerts() {
  const [status, setStatus] = useState<Status | null>(null);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ ok: boolean; text: string } | null>(null);

  useEffect(() => {
    fetch("/api/account/email", { cache: "no-store" })
      .then((r) => (r.ok ? (r.json() as Promise<Status>) : null))
      .then(setStatus)
      .catch(() => setStatus(null));
  }, []);

  if (!status) return null;

  const send = async () => {
    setBusy(true);
    setResult(null);
    const res = await postJson<{ to: string }>("/api/account/email", {});
    setBusy(false);
    setResult(res.ok ? { ok: true, text: `Sent to ${res.data.to}. If it is not in your inbox within a few minutes, check spam.` } : { ok: false, text: res.data.error ?? "Could not send." });
  };

  return (
    <Card className="space-y-3 p-5">
      <div className="space-y-1">
        <h2 className="text-sm font-semibold">Email alerts</h2>
        <p className="text-xs leading-relaxed text-muted-foreground">
          Turn on <span className="font-medium text-foreground">Email me</span> next to Re-research on a plan, and you get one email when a scheduled check finds new sources or changed figures.
        </p>
      </div>
      {status.configured ? (
        <>
          <p className="text-sm text-ink-2 [overflow-wrap:anywhere]">
            Alerts go to <span className="font-medium text-foreground">{status.to}</span>.
            {!status.linksTo && " APP_URL is not set on the server, so the emails cannot link to the plan."}
          </p>
          <Button size="sm" variant="secondary" onClick={() => void send()} loading={busy}>
            Send a test email
          </Button>
        </>
      ) : (
        <p className="text-sm text-ink-2">Email is not set up on this server yet. {status.problem}</p>
      )}
      {result && (
        <p role={result.ok ? "status" : "alert"} className={result.ok ? "text-sm text-ink-2" : "text-sm text-danger [overflow-wrap:anywhere]"}>
          {result.text}
        </p>
      )}
    </Card>
  );
}
