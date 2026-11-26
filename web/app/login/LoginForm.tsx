"use client";

import { useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Lock, Workflow } from "lucide-react";
import { Button, Card } from "@/components/ui";

/** Only same-site relative paths are allowed, so a crafted ?next= cannot bounce users to another site. */
function safeNext(raw: string | null): string {
  if (!raw || !raw.startsWith("/") || raw.startsWith("//") || raw.startsWith("/\\") || raw.startsWith("/login")) return "/";
  return raw;
}

export function LoginForm() {
  const params = useSearchParams();
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  // If the gate is off or the visitor is already signed in, skip the form.
  useEffect(() => {
    void fetch("/api/login", { cache: "no-store" })
      .then((r) => r.json())
      .then((s: { required: boolean; authenticated: boolean }) => {
        if (!s.required || s.authenticated) window.location.replace(safeNext(params.get("next")));
      })
      .catch(() => undefined);
  }, [params]);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!password || busy) return;
    setBusy(true);
    setError(null);
    try {
      const res = await fetch("/api/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ password }),
      });
      if (res.ok) {
        window.location.replace(safeNext(params.get("next")));
        return;
      }
      const body = (await res.json().catch(() => ({}))) as { error?: string };
      setError(body.error ?? "Could not sign in.");
      setPassword("");
    } catch {
      setError("Could not reach the server. Check your connection and try again.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <Card className="w-full max-w-sm space-y-5 p-6">
      <div className="flex items-center gap-3">
        <div className="grid size-10 place-items-center rounded-xl bg-primary text-primary-foreground" aria-hidden>
          <Workflow className="size-5" />
        </div>
        <div>
          <h1 className="text-base font-semibold">Account Planner</h1>
          <p className="text-xs text-muted-foreground">This workspace is password protected.</p>
        </div>
      </div>

      <form onSubmit={submit} className="space-y-3" noValidate>
        <div className="space-y-1.5">
          <label htmlFor="pw" className="text-sm font-medium">
            Password
          </label>
          <div className="relative">
            <Lock className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" aria-hidden />
            <input
              id="pw"
              type="password"
              autoComplete="current-password"
              autoFocus
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              aria-invalid={!!error}
              aria-describedby={error ? "pw-error" : undefined}
              maxLength={200}
              className="h-10 w-full rounded-lg border bg-background pl-9 pr-3 text-sm outline-none focus-visible:ring-2 focus-visible:ring-primary/50"
            />
          </div>
          {error && (
            <p id="pw-error" role="alert" className="text-xs text-danger">
              {error}
            </p>
          )}
        </div>
        <Button type="submit" variant="primary" className="w-full" loading={busy} disabled={!password}>
          Sign in
        </Button>
      </form>
    </Card>
  );
}
