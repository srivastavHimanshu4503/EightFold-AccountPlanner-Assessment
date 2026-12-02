"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import { Field } from "@/components/Field";
import { Badge, Button, Card } from "@/components/ui";
import { fetchMe, postJson, signOut, type Me } from "@/lib/client/auth";
import { EmailAlerts } from "./EmailAlerts";

export function AccountPanel() {
  const [me, setMe] = useState<Me | null | undefined>(undefined);
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [again, setAgain] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState(false);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    void fetchMe().then(setMe);
  }, []);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (busy) return;
    setDone(false);
    if (next !== again) return setError("The new passwords do not match.");
    setBusy(true);
    setError(null);
    const res = await postJson("/api/auth/password", { currentPassword: current, newPassword: next });
    setBusy(false);
    if (!res.ok) return setError(res.data.error ?? "Could not change the password.");
    setCurrent("");
    setNext("");
    setAgain("");
    setDone(true);
  };

  return (
    <div className="mx-auto w-full max-w-lg space-y-6">
      <Link href="/" className="inline-flex items-center gap-1.5 text-sm text-primary hover:underline">
        <ArrowLeft className="size-4" aria-hidden /> Back to Account Planner
      </Link>

      <h1 className="text-xl font-bold tracking-[-0.02em]">Account</h1>

      {me === undefined ? (
        <p className="text-sm text-muted-foreground">Loading…</p>
      ) : !me?.user ? (
        <Card className="space-y-3 p-5">
          <p className="text-sm text-ink-2">You are using Account Planner as a guest, so there is no account to manage.</p>
          <Link href="/signin" className="text-sm font-medium text-primary hover:underline">
            Sign in or create an account
          </Link>
        </Card>
      ) : (
        <>
          <Card className="space-y-2 p-5">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-sm font-medium [overflow-wrap:anywhere]">{me.user.email}</span>
              <Badge tone={me.user.role === "admin" ? "primary" : "neutral"}>{me.user.role === "admin" ? "Administrator" : "Member"}</Badge>
            </div>
            <p className="text-xs text-muted-foreground">Joined {new Date(me.user.createdAt).toLocaleDateString(undefined, { dateStyle: "medium" })}</p>
            <div className="flex flex-wrap gap-3 pt-2">
              {me.user.role === "admin" && (
                <Link href="/admin/users" className="text-sm font-medium text-primary hover:underline">
                  Manage users
                </Link>
              )}
              <button type="button" onClick={() => void signOut(me.requireAccount)} className="text-sm font-medium text-primary hover:underline">
                Sign out
              </button>
            </div>
          </Card>

          <EmailAlerts />

          <Card className="p-5">
            <h2 className="text-sm font-semibold">Change password</h2>
            <p className="mt-1 text-xs text-muted-foreground">You stay signed in here. Every other device is signed out.</p>
            <form onSubmit={submit} className="mt-4 space-y-3.5" noValidate>
              <Field label="Current password" type="password" autoComplete="current-password" required value={current} onChange={(e) => setCurrent(e.target.value)} maxLength={128} />
              <Field label="New password" type="password" autoComplete="new-password" required value={next} onChange={(e) => setNext(e.target.value)} maxLength={128} hint="At least 10 characters." />
              <Field label="New password again" type="password" autoComplete="new-password" required value={again} onChange={(e) => setAgain(e.target.value)} maxLength={128} error={error} />
              {done && (
                <p role="status" className="text-sm text-edge">
                  Password changed. Other devices have been signed out.
                </p>
              )}
              <Button type="submit" variant="primary" loading={busy} disabled={!current || !next || !again}>
                Change password
              </Button>
            </form>
          </Card>
        </>
      )}
    </div>
  );
}
