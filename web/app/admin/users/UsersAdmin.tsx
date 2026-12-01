"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import { Field } from "@/components/Field";
import { Badge, Button, Card } from "@/components/ui";
import { fetchMe, postJson, type Me } from "@/lib/client/auth";

interface Row {
  id: string;
  email: string;
  role: "admin" | "member";
  disabled: boolean;
  createdAt: string;
  lastLoginAt?: string;
}

type Load = { state: "loading" } | { state: "signin" } | { state: "forbidden" } | { state: "error"; message: string } | { state: "ok"; users: Row[] };

/** Fetches the list. Returns the state to show instead of setting it, so effects and handlers can both use it. */
async function loadUsers(): Promise<Load> {
  const res = await fetch("/api/admin/users", { cache: "no-store" }).catch(() => null);
  if (!res) return { state: "error", message: "Could not reach the server." };
  if (res.status === 401) return { state: "signin" };
  if (res.status === 403) return { state: "forbidden" };
  if (!res.ok) return { state: "error", message: `The server answered ${res.status}.` };
  return { state: "ok", users: ((await res.json()) as { users: Row[] }).users };
}

const when = (iso?: string) => (iso ? new Date(iso).toLocaleDateString(undefined, { dateStyle: "medium" }) : "never");

export function UsersAdmin() {
  const [me, setMe] = useState<Me | null>(null);
  const [load, setLoad] = useState<Load>({ state: "loading" });
  const [notice, setNotice] = useState<string | null>(null);
  const [form, setForm] = useState({ email: "", password: "", role: "member" as "admin" | "member" });
  const [formError, setFormError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [reset, setReset] = useState<{ user: Row; password: string; error: string | null; busy: boolean } | null>(null);

  const refresh = async () => setLoad(await loadUsers());

  useEffect(() => {
    void fetchMe().then(setMe);
    void loadUsers().then(setLoad);
  }, []);

  const change = async (u: Row, patch: { role?: "admin" | "member"; disabled?: boolean }) => {
    setNotice(null);
    const res = await postJson(`/api/admin/users/${u.id}`, patch, "PATCH");
    if (!res.ok) setNotice(res.data.error ?? "Could not save that change.");
    await refresh();
  };

  const submitReset = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!reset || reset.busy) return;
    setReset({ ...reset, busy: true, error: null });
    const res = await postJson(`/api/admin/users/${reset.user.id}`, { newPassword: reset.password }, "PATCH");
    if (!res.ok) return setReset({ ...reset, busy: false, error: res.data.error ?? "Could not reset the password." });
    setNotice(`Password reset for ${reset.user.email}. They are signed out everywhere. Give them the new password; they can change it after signing in.`);
    setReset(null);
    await refresh();
  };

  const create = async (e: React.FormEvent) => {
    e.preventDefault();
    if (busy) return;
    setBusy(true);
    setFormError(null);
    const res = await postJson("/api/admin/users", form);
    setBusy(false);
    if (!res.ok) return setFormError(res.data.error ?? "Could not create the account.");
    setForm({ email: "", password: "", role: "member" });
    setNotice(`Account created for ${form.email}. Give them the password you chose; they can change it after signing in.`);
    await refresh();
  };

  return (
    <div className="mx-auto w-full max-w-4xl space-y-6">
      <Link href="/" className="inline-flex items-center gap-1.5 text-sm text-primary hover:underline">
        <ArrowLeft className="size-4" aria-hidden /> Back to Account Planner
      </Link>
      <h1 className="text-xl font-bold tracking-[-0.02em]">Users</h1>

      {load.state === "loading" && <p className="text-sm text-muted-foreground">Loadingâ€¦</p>}
      {load.state === "signin" && (
        <Card className="space-y-2 p-5 text-sm">
          <p>Sign in with an administrator account to manage users.</p>
          <Link href="/signin?next=/admin/users" className="font-medium text-primary hover:underline">
            Sign in
          </Link>
        </Card>
      )}
      {load.state === "forbidden" && <Card className="p-5 text-sm">Only administrators can manage users. You are signed in as {me?.user?.email ?? "a member"}.</Card>}
      {load.state === "error" && (
        <p role="alert" className="text-sm text-danger">
          {load.message}
        </p>
      )}

      {load.state === "ok" && (
        <>
          {notice && (
            <p role="status" className="rounded-lg bg-accent px-3 py-2 text-sm text-accent-foreground [overflow-wrap:anywhere]">
              {notice}
            </p>
          )}

          <Card className="overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full min-w-[760px] text-[13.5px]">
                <thead>
                  <tr className="border-b bg-muted text-left text-xs font-semibold text-[#475569]">
                    <th scope="col" className="min-w-[14rem] px-4 py-2.5">Email</th>
                    <th scope="col" className="px-4 py-2.5">Role</th>
                    <th scope="col" className="px-4 py-2.5">Status</th>
                    <th scope="col" className="px-4 py-2.5">Last sign-in</th>
                    <th scope="col" className="px-4 py-2.5 text-right">Actions</th>
                  </tr>
                </thead>
                <tbody>
                  {load.users.map((u) => {
                    const self = me?.user?.id === u.id;
                    return (
                      <tr key={u.id} className="border-b last:border-0">
                        <th scope="row" className="px-4 py-3 text-left font-medium [overflow-wrap:anywhere]">
                          {u.email}
                          {self && <span className="ml-2 text-xs font-normal text-muted-foreground">(you)</span>}
                        </th>
                        <td className="px-4 py-3">
                          <Badge tone={u.role === "admin" ? "primary" : "neutral"}>{u.role === "admin" ? "Administrator" : "Member"}</Badge>
                        </td>
                        <td className="px-4 py-3">{u.disabled ? <Badge tone="danger">Disabled</Badge> : <span className="text-ink-2">Active</span>}</td>
                        <td className="whitespace-nowrap px-4 py-3 tabular-nums text-ink-2">{when(u.lastLoginAt)}</td>
                        <td className="px-4 py-3">
                          <div className="flex justify-end gap-2">
                            {!self && (
                              <Button size="sm" variant="secondary" onClick={() => setReset({ user: u, password: "", error: null, busy: false })} aria-label={`Reset password: ${u.email}`}>
                                Reset password
                              </Button>
                            )}
                            <Button size="sm" variant="secondary" onClick={() => void change(u, { role: u.role === "admin" ? "member" : "admin" })} aria-label={`${u.role === "admin" ? "Make member" : "Make administrator"}: ${u.email}`}>
                              {u.role === "admin" ? "Make member" : "Make admin"}
                            </Button>
                            <Button size="sm" variant={u.disabled ? "secondary" : "danger"} onClick={() => void change(u, { disabled: !u.disabled })} aria-label={`${u.disabled ? "Enable" : "Disable"}: ${u.email}`}>
                              {u.disabled ? "Enable" : "Disable"}
                            </Button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </Card>

          {reset && (
            <Card className="p-5" role="region" aria-label={`Reset password for ${reset.user.email}`}>
              <h2 className="text-sm font-semibold [overflow-wrap:anywhere]">Reset password for {reset.user.email}</h2>
              <p className="mt-1 text-xs text-muted-foreground">
                Choose a new password and pass it on. This signs them out everywhere and lifts any lockout. There is no email service here to send it.
              </p>
              <form onSubmit={submitReset} className="mt-4 flex flex-wrap items-start gap-3" noValidate>
                <Field
                  className="min-w-[16rem] flex-1"
                  label="New password"
                  type="text"
                  autoComplete="off"
                  required
                  autoFocus
                  value={reset.password}
                  onChange={(e) => setReset({ ...reset, password: e.target.value })}
                  maxLength={128}
                  hint="At least 10 characters."
                  error={reset.error}
                />
                <div className="flex gap-2 pt-[1.65rem]">
                  <Button type="submit" variant="primary" loading={reset.busy} disabled={!reset.password}>
                    Set password
                  </Button>
                  <Button type="button" variant="secondary" onClick={() => setReset(null)}>
                    Cancel
                  </Button>
                </div>
              </form>
            </Card>
          )}

          <Card className="p-5">
            <h2 className="text-sm font-semibold">Add a user</h2>
            <p className="mt-1 text-xs text-muted-foreground">Choose a first password and pass it on. There is no email service here to send an invitation.</p>
            <form onSubmit={create} className="mt-4 grid gap-3.5 sm:grid-cols-2" noValidate>
              <Field label="Email" type="email" autoComplete="off" required value={form.email} onChange={(e) => setForm({ ...form, email: e.target.value })} maxLength={254} />
              <Field label="First password" type="text" autoComplete="off" required value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} maxLength={128} hint="At least 10 characters." error={formError} />
              <div className="space-y-1.5">
                <label htmlFor="new-role" className="text-sm font-medium">Role</label>
                <select id="new-role" value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value as "admin" | "member" })} className="h-10 w-full rounded-lg border bg-card px-3 text-sm">
                  <option value="member">Member</option>
                  <option value="admin">Administrator</option>
                </select>
              </div>
              <div className="flex items-end">
                <Button type="submit" variant="primary" loading={busy} disabled={!form.email || !form.password}>
                  Add user
                </Button>
              </div>
            </form>
          </Card>
        </>
      )}
    </div>
  );
}
