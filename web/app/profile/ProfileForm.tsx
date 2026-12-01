"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowLeft } from "lucide-react";
import { Field, TextAreaField } from "@/components/Field";
import { Button, Card } from "@/components/ui";
import { postJson } from "@/lib/client/auth";
import type { SellerProfile } from "@/lib/profile";

/** The form keeps lists as text, one item per line, because that is how people type them. */
interface Draft {
  company: string;
  product: string;
  idealCustomer: string;
  problems: string;
  differentiators: string;
  competitors: string;
  proof: string;
}

const EMPTY: Draft = { company: "", product: "", idealCustomer: "", problems: "", differentiators: "", competitors: "", proof: "" };
const lines = (s: string) => s.split(/\r?\n/).map((x) => x.trim()).filter(Boolean);
const toDraft = (p: SellerProfile): Draft => ({
  company: p.company,
  product: p.product,
  idealCustomer: p.idealCustomer,
  problems: p.problems.join("\n"),
  differentiators: p.differentiators.join("\n"),
  competitors: p.competitors.join("\n"),
  proof: p.proof.join("\n"),
});

/** Which form field a server error refers to ("problems.2" is the problems box). */
const fieldOf = (path: string | undefined) => (path ?? "").split(".")[0] as keyof Draft | "";

export function ProfileForm() {
  const [draft, setDraft] = useState<Draft>(EMPTY);
  const [saved, setSaved] = useState<Draft | null>(null);
  const [state, setState] = useState<"loading" | "ready" | "error">("loading");
  const [error, setError] = useState<{ field: keyof Draft | ""; message: string } | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    fetch("/api/profile", { cache: "no-store" })
      .then((r) => (r.ok ? (r.json() as Promise<{ profile: SellerProfile | null }>) : Promise.reject(new Error(String(r.status)))))
      .then(({ profile }) => {
        const d = profile ? toDraft(profile) : EMPTY;
        setDraft(d);
        setSaved(profile ? d : null);
        setState("ready");
      })
      .catch(() => setState("error"));
  }, []);

  const set = (k: keyof Draft) => (e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => {
    setDraft((d) => ({ ...d, [k]: e.target.value }));
    setNotice(null);
    if (error?.field === k) setError(null);
  };
  const dirty = JSON.stringify(draft) !== JSON.stringify(saved ?? EMPTY);

  const save = async (e: React.FormEvent) => {
    e.preventDefault();
    if (busy) return;
    if (draft.product.trim().length < 10) return setError({ field: "product", message: "Describe what you sell in at least 10 characters." });
    setBusy(true);
    setError(null);
    const body = {
      company: draft.company,
      product: draft.product,
      idealCustomer: draft.idealCustomer,
      problems: lines(draft.problems),
      differentiators: lines(draft.differentiators),
      competitors: lines(draft.competitors),
      proof: lines(draft.proof),
    };
    const res = await postJson<{ profile: SellerProfile; field?: string }>("/api/profile", body, "PUT");
    setBusy(false);
    if (!res.ok) return setError({ field: fieldOf(res.data.field), message: res.data.error ?? "Could not save your product." });
    const d = toDraft(res.data.profile);
    setDraft(d);
    setSaved(d);
    setNotice("Saved. New plans, and outreach you rewrite, are written for this product.");
  };

  const remove = async () => {
    if (busy) return;
    setBusy(true);
    const res = await postJson("/api/profile", {}, "DELETE");
    setBusy(false);
    if (!res.ok) return setError({ field: "", message: res.data.error ?? "Could not remove your product." });
    setDraft(EMPTY);
    setSaved(null);
    setNotice("Removed. New plans are written for the goal you type, without a product.");
  };

  const err = (k: keyof Draft) => (error?.field === k ? error.message : null);

  return (
    <div className="mx-auto w-full max-w-2xl space-y-6">
      <Link href="/" className="inline-flex items-center gap-1.5 text-sm text-primary hover:underline">
        <ArrowLeft className="size-4" aria-hidden /> Back to Account Planner
      </Link>

      <div className="space-y-1.5">
        <h1 className="text-xl font-bold tracking-[-0.02em]">What you sell</h1>
        <p className="max-w-prose text-sm leading-relaxed text-ink-2">
          Every plan is written against this: how your product fits the account, who to contact, what to ask, and a first email. Only you can see it.
        </p>
      </div>

      {state === "loading" && <p className="text-sm text-muted-foreground">Loading…</p>}
      {state === "error" && (
        <p role="alert" className="text-sm text-danger">
          Could not load your product. Reload the page to try again.
        </p>
      )}

      {state === "ready" && (
        <form onSubmit={save} noValidate className="space-y-6">
          <Card className="space-y-4 p-5">
            <h2 className="text-sm font-semibold">Your product</h2>
            <Field label="Your company" value={draft.company} onChange={set("company")} maxLength={120} autoComplete="organization" error={err("company")} />
            <TextAreaField
              label="What you sell"
              required
              rows={3}
              value={draft.product}
              onChange={set("product")}
              maxLength={600}
              placeholder="e.g. A fraud detection API that scores every online payment in real time."
              hint="One or two sentences, in your own words. This is the only required field."
              error={err("product")}
            />
            <Field label="Who you sell to" value={draft.idealCustomer} onChange={set("idealCustomer")} maxLength={300} placeholder="e.g. Online marketplaces with more than $100M in sales" error={err("idealCustomer")} />
          </Card>

          <Card className="space-y-4 p-5">
            <div className="space-y-1">
              <h2 className="text-sm font-semibold">Why customers buy</h2>
              <p className="text-xs text-muted-foreground">One per line. Leave any of these empty.</p>
            </div>
            <div className="grid gap-4 sm:grid-cols-2">
              <TextAreaField label="Problems it solves" rows={4} value={draft.problems} onChange={set("problems")} placeholder={"e.g. Chargebacks\nManual fraud reviews"} hint="Up to 6." error={err("problems")} />
              <TextAreaField label="What sets it apart" rows={4} value={draft.differentiators} onChange={set("differentiators")} placeholder="e.g. Scores in under 100 ms" hint="Up to 6." error={err("differentiators")} />
              <TextAreaField
                label="Competitors you meet"
                rows={4}
                value={draft.competitors}
                onChange={set("competitors")}
                placeholder={"e.g. Riskified\nForter"}
                hint="Up to 8. The research checks whether the account already uses one."
                error={err("competitors")}
              />
              <TextAreaField
                label="Customer results you can cite"
                rows={4}
                value={draft.proof}
                onChange={set("proof")}
                placeholder="e.g. Cut chargebacks 40% at a travel marketplace"
                hint="Up to 4. Outreach quotes these exactly as written and never invents others."
                error={err("proof")}
              />
            </div>
          </Card>

          {error && !error.field && (
            <p role="alert" className="text-sm text-danger">
              {error.message}
            </p>
          )}
          {notice && (
            <p role="status" className="rounded-lg bg-accent px-3 py-2 text-sm text-accent-foreground">
              {notice}
            </p>
          )}

          <div className="flex flex-wrap items-center gap-3">
            <Button type="submit" variant="primary" loading={busy} disabled={!dirty}>
              Save
            </Button>
            {saved && (
              <Button type="button" variant="secondary" onClick={() => void remove()} disabled={busy}>
                Remove
              </Button>
            )}
          </div>
        </form>
      )}
    </div>
  );
}
