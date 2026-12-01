"use client";

import { useEffect, useState } from "react";
import { useSearchParams } from "next/navigation";
import { Field } from "@/components/Field";
import { Mark } from "@/components/Sidebar";
import { Button, Card, cn } from "@/components/ui";
import { fetchMe, postJson, safeNext, type Me } from "@/lib/client/auth";

type Mode = "signin" | "signup";

export function SignInForm() {
  const params = useSearchParams();
  const [mode, setMode] = useState<Mode>(params.get("mode") === "signup" ? "signup" : "signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [info, setInfo] = useState<Me | null>(null);

  // Already signed in: nothing to do here.
  useEffect(() => {
    void fetchMe().then((me) => {
      setInfo(me);
      if (me?.user) window.location.replace(safeNext(params.get("next")));
    });
  }, [params]);

  const signup = mode === "signup";
  const closed = info !== null && !info.registrationOpen;

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (busy) return;
    setBusy(true);
    setError(null);
    const res = await postJson(signup ? "/api/auth/register" : "/api/auth/login", { email, password });
    if (res.ok) {
      window.location.replace(safeNext(params.get("next")));
      return;
    }
    setError(res.data.error ?? "Could not sign in.");
    setPassword("");
    setBusy(false);
  };

  return (
    <Card className="w-full max-w-sm space-y-5 p-6">
      <div className="flex items-center gap-3">
        <Mark className="size-8" />
        <div>
          <h1 className="text-base font-bold tracking-[-0.01em]">{signup ? "Create your account" : "Sign in"}</h1>
          <p className="text-xs text-muted-foreground">Account Planner</p>
        </div>
      </div>

      <div role="tablist" aria-label="Sign in or create an account" className="flex gap-5 border-b">
        {(
          [
            ["signin", "Sign in"],
            ["signup", "Create account"],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            role="tab"
            aria-selected={mode === id}
            onClick={() => {
              setMode(id);
              setError(null);
            }}
            className={cn("-mb-px border-b-2 pb-2 text-sm font-medium transition-colors", mode === id ? "border-primary text-primary" : "border-transparent text-muted-foreground hover:text-foreground")}
          >
            {label}
          </button>
        ))}
      </div>

      <form onSubmit={submit} className="space-y-3.5" noValidate>
        <Field label="Email" type="email" autoComplete="username" autoFocus required value={email} onChange={(e) => setEmail(e.target.value)} maxLength={254} />
        <Field
          label="Password"
          type="password"
          autoComplete={signup ? "new-password" : "current-password"}
          required
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          maxLength={128}
          hint={signup ? "At least 10 characters. A few random words work well." : undefined}
          error={error}
        />
        {signup && closed && <p className="text-xs text-muted-foreground">Sign-up is closed on this server. Only addresses the administrator has set up can create an account here.</p>}
        <Button type="submit" variant="primary" className="w-full" loading={busy} disabled={!email || !password}>
          {signup ? "Create account" : "Sign in"}
        </Button>
      </form>

      {info && !info.requireAccount && (
        <p className="text-center text-xs text-muted-foreground">
          <a href={safeNext(params.get("next"))} className="text-primary hover:underline">
            Continue as a guest
          </a>
          . Guest plans stay in this browser, and signing up keeps them.
        </p>
      )}
    </Card>
  );
}
