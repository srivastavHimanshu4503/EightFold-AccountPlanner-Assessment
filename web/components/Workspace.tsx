"use client";

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { ChevronDown, Menu, X } from "lucide-react";
import type { AccountPlan, ChartBundle, Comparison } from "@/lib/schemas";
import Link from "next/link";
import { fetchMe, type Me } from "@/lib/client/auth";
import type { SellerProfile } from "@/lib/profile";
import { profileLabel } from "@/lib/profile-text";
import { streamChat } from "@/lib/client/sse";
import { Chat } from "./Chat";
import { Composer } from "./Composer";
import { ResultsPanel, type Tab } from "./ResultsPanel";
import { runSummary, type StepsMode } from "./RunTraceView";
import { Mark, Sidebar, type PlanRow } from "./Sidebar";
import { TopBar } from "./TopBar";
import { Card, cn } from "./ui";
import type { ChatMessage, Health, RunTrace } from "./types";

// ── Persistence (browser only) ──────────────────────────────────────────────

const K_SESSION = "ap.session";
const msgKey = (id: string) => `ap.msgs.${id}`;

const newSessionId = () => crypto.randomUUID();

function loadSession(): { sessionId: string; messages: ChatMessage[]; planId?: string } {
  try {
    const sessionId = localStorage.getItem(K_SESSION) || newSessionId();
    const saved = JSON.parse(localStorage.getItem(msgKey(sessionId)) ?? "null") as { messages: ChatMessage[]; planId?: string } | null;
    return { sessionId, messages: (saved?.messages ?? []).map((m) => (m.role === "assistant" ? { ...m, streaming: false } : m)), planId: saved?.planId };
  } catch {
    return { sessionId: newSessionId(), messages: [] };
  }
}

const subscribe = () => () => undefined;
const useMounted = () => useSyncExternalStore(subscribe, () => true, () => false);

/** A placeholder plan the live fields are poured into. It has no real id, so it can never be exported or saved. */
function blankDraft(company: string, goal: string): AccountPlan {
  return { id: "", version: 0, company, goal, ticker: null, isPublic: false, sources: [], updatedAt: "", models: {} };
}

const STARTERS = [
  { title: "Research a company", text: "Research Microsoft. I'm selling an AI-powered cybersecurity platform to their enterprise customers" },
  { title: "Compare two accounts", text: "Compare Adobe vs Salesforce" },
  { title: "Research a private company", text: "Research Stripe, I'm pitching our fraud detection API" },
];
// ── Component ───────────────────────────────────────────────────────────────

export function Workspace() {
  // localStorage only exists in the browser, so render the client tree after hydration.
  return useMounted() ? <Inner /> : <div className="h-dvh bg-background" aria-busy="true" />;
}

function Inner() {
  const [init] = useState(loadSession);
  const [sessionId, setSessionId] = useState(init.sessionId);
  const [messages, setMessages] = useState<ChatMessage[]>(init.messages);
  const [plan, setPlan] = useState<AccountPlan | null>(null);
  const [charts, setCharts] = useState<ChartBundle | null>(null);
  /** The plan as it is being written. Cleared whenever the run ends or the finished plan arrives. */
  const [draft, setDraft] = useState<AccountPlan | null>(null);
  /** "writing" while the model is still producing sections; "reviewing" once it has finished and the checks run. */
  const [draftStage, setDraftStage] = useState<"writing" | "reviewing">("writing");
  const [comparison, setComparison] = useState<Comparison | null>(null);
  const [tab, setTab] = useState<Tab>("plan");
  const [mobileView, setMobileView] = useState<"chat" | "results">("chat");
  const [running, setRunning] = useState(false);
  const [drawer, setDrawer] = useState(false);
  const [stepsMode, setStepsMode] = useState<StepsMode>("auto");
  const [plans, setPlans] = useState<PlanRow[]>([]);
  const [health, setHealth] = useState<Health | null>(null);
  const [me, setMe] = useState<Me | null>(null);
  /** What this visitor sells, as a label; null when not set, undefined while loading. */
  const [seller, setSeller] = useState<string | null | undefined>(undefined);
  const abort = useRef<AbortController | null>(null);

  // Persist the conversation for this session.
  useEffect(() => {
    try {
      localStorage.setItem(K_SESSION, sessionId);
      const slim = messages.slice(-60).map((m) => (m.role === "assistant" && m.run ? { ...m, run: { ...m.run, logs: [] } } : m));
      localStorage.setItem(msgKey(sessionId), JSON.stringify({ messages: slim, planId: plan?.id ?? init.planId }));
    } catch {
      /* storage full or disabled */
    }
  }, [messages, sessionId, plan?.id, init.planId]);

  const refreshPlans = useCallback(async () => {
    try {
      const res = await fetch("/api/plans", { cache: "no-store" });
      if (res.ok) setPlans(((await res.json()) as { plans: PlanRow[] }).plans);
    } catch {
      /* offline */
    }
  }, []);

  const loadPlan = useCallback(async (id: string) => {
    const res = await fetch(`/api/plans/${id}`, { cache: "no-store" });
    if (!res.ok) return false;
    const data = (await res.json()) as { plan: AccountPlan; charts: ChartBundle };
    setPlan(data.plan);
    setCharts(data.charts);
    setTab("plan");
    return true;
  }, []);

  // Initial data: saved plans, provider status, and the plan this session last produced.
  useEffect(() => {
    void fetch("/api/plans", { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : { plans: [] }))
      .then((d: { plans: PlanRow[] }) => setPlans(d.plans))
      .catch(() => undefined);
    void fetchMe().then(setMe);
    fetch("/api/profile", { cache: "no-store" })
      .then((r) => (r.ok ? (r.json() as Promise<{ profile: SellerProfile | null }>) : null))
      .then((d) => setSeller(d?.profile ? profileLabel(d.profile) : null))
      .catch(() => setSeller(null));
    void fetch("/api/health", { cache: "no-store" })
      .then((r) => r.json())
      .then((h: Health) => setHealth(h))
      .catch(() => undefined);
    // An alert email links to /?plan=<id>. Open that plan (the API only returns it to its owner), then tidy the address.
    const linked = new URLSearchParams(window.location.search).get("plan");
    if (linked && /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(linked)) {
      window.history.replaceState(null, "", window.location.pathname);
      void fetch(`/api/plans/${linked}`, { cache: "no-store" })
        .then((r) => (r.ok ? r.json() : null))
        .then((d: { plan: AccountPlan; charts: ChartBundle; threadId: string } | null) => {
          if (!d) return;
          setPlan(d.plan);
          setCharts(d.charts);
          setSessionId(d.threadId);
          setMessages([{ id: crypto.randomUUID(), role: "assistant", text: `Loaded the saved plan for **${d.plan.company}**. The Changes tab shows what the last check found.` }]);
          setTab("changes");
          setMobileView("results");
        })
        .catch(() => undefined);
      return;
    }
    if (init.planId) {
      void fetch(`/api/plans/${init.planId}`, { cache: "no-store" })
        .then((r) => (r.ok ? r.json() : null))
        .then((d: { plan: AccountPlan; charts: ChartBundle } | null) => {
          if (!d) return;
          setPlan(d.plan);
          setCharts(d.charts);
          setMobileView("results"); // on a phone the saved report comes first
        })
        .catch(() => undefined);
    }
  }, [init.planId]);

  const send = useCallback(
    async (text: string, voice = false) => {
      if (running || !text.trim()) return;
      const uid = crypto.randomUUID();
      const aid = crypto.randomUUID();
      const run: RunTrace = { nodes: [], logs: [], startedAt: Date.now() };
      setMessages((m) => [...m, { id: uid, role: "user", text, voice }, { id: aid, role: "assistant", text: "", streaming: true, run }]);
      setRunning(true);
      setMobileView("chat");
      setDraft(null);
      setDraftStage("writing");
      const ac = new AbortController();
      abort.current = ac;

      type A = Extract<ChatMessage, { role: "assistant" }>;
      const patch = (fn: (a: A) => A) => setMessages((ms) => ms.map((m) => (m.id === aid && m.role === "assistant" ? fn(m) : m)));
      let key = 0;

      try {
        for await (const ev of streamChat(sessionId, text, ac.signal)) {
          switch (ev.type) {
            case "node":
              if (ev.node === "synthesize" && ev.status === "end") setDraftStage("reviewing");
              patch((a) => {
                const r = a.run!;
                if (ev.status === "start") return { ...a, run: { ...r, nodes: [...r.nodes, { key: key++, id: ev.node, status: "running" }] } };
                const idx = r.nodes.findLastIndex((n) => n.id === ev.node && n.status === "running");
                const done = { status: ev.status === "end" ? ("done" as const) : ("error" as const), ms: ev.ms, provider: ev.provider, model: ev.model, detail: ev.detail };
                const nodes = idx >= 0 ? r.nodes.map((n, i) => (i === idx ? { ...n, ...done } : n)) : [...r.nodes, { key: key++, id: ev.node, ...done }];
                return { ...a, run: { ...r, nodes } };
              });
              break;
            case "log":
              patch((a) => ({ ...a, run: { ...a.run!, logs: [...a.run!.logs, { node: ev.node, text: ev.text }] } }));
              break;
            case "token":
              patch((a) => ({ ...a, text: a.text + ev.text }));
              break;
            case "reply":
              patch((a) => ({ ...a, text: ev.text }));
              break;
            case "partial":
              setDraft((d) => ({
                ...(d ?? blankDraft(ev.company, ev.goal)),
                ...ev.fields,
                sources: ev.sources,
                confidence: { ...(d?.confidence ?? {}), ...(ev.fields.confidence ?? {}) },
              }));
              setTab("plan");
              break;
            case "partial_reset":
              setDraft(null);
              setDraftStage("writing");
              break;
            case "plan": {
              setDraft(null);
              setPlan(ev.plan);
              setCharts(ev.charts);
              setTab("plan");
              setMobileView("results");
              const cs = ev.charts.confidence.counts;
              patch((a) => ({
                ...a,
                planId: ev.plan.id,
                text: `The account plan for **${ev.plan.company}** is ready (v${ev.plan.version}): ${ev.charts.confidence.sections.length} sections, ${cs.HIGH} high / ${cs.MEDIUM} medium / ${cs.LOW} low confidence, ${ev.plan.sources.length} sources. Ask me to update a section or ask a follow-up.`,
              }));
              break;
            }
            case "comparison":
              setComparison(ev.comparison);
              setTab("compare");
              setMobileView("results");
              patch((a) => ({ ...a, text: `**${ev.comparison.companyA} vs ${ev.comparison.companyB}.** ${ev.comparison.recommendation}` }));
              break;
            case "error":
              patch((a) => ({ ...a, text: ev.message, error: true }));
              break;
            case "done":
              break;
          }
        }
      } catch (err) {
        const aborted = err instanceof DOMException && err.name === "AbortError";
        patch((a) => ({ ...a, text: aborted ? a.text || "Stopped." : "The connection was lost. Please try again.", error: !aborted }));
      } finally {
        setDraft(null); // a half-written plan must never outlive its run (error, stop, or lost connection)
        patch((a) => ({ ...a, streaming: false, run: a.run && { ...a.run, endedAt: Date.now() } }));
        setRunning(false);
        abort.current = null;
        void refreshPlans();
      }
    },
    [running, sessionId, refreshPlans],
  );

  const stop = () => abort.current?.abort();

  const startNew = () => {
    setSessionId(newSessionId());
    setMessages([]);
    setPlan(null);
    setCharts(null);
    setComparison(null);
    setMobileView("chat");
    setDrawer(false);
  };

  const openPlan = async (row: PlanRow) => {
    setDrawer(false);
    const ok = await loadPlan(row.id);
    if (!ok) return void refreshPlans();
    setComparison(null);
    setSessionId(row.threadId);
    try {
      const saved = JSON.parse(localStorage.getItem(msgKey(row.threadId)) ?? "null") as { messages: ChatMessage[] } | null;
      setMessages(saved?.messages?.length ? saved.messages.map((m) => (m.role === "assistant" ? { ...m, streaming: false } : m)) : [{ id: crypto.randomUUID(), role: "assistant", text: `Loaded the saved plan for **${row.company}**. Ask me to update a section or ask a follow-up.` }]);
    } catch {
      setMessages([]);
    }
    setMobileView("results");
  };

  const removePlan = async (row: PlanRow) => {
    if (!window.confirm(`Delete the saved plan for ${row.company}?`)) return;
    await fetch(`/api/plans/${row.id}`, { method: "DELETE" });
    if (plan?.id === row.id) {
      setPlan(null);
      setCharts(null);
    }
    void refreshPlans();
  };

  const voiceEnabled = health ? health.providers.find((p) => p.id === "groq")?.configured !== false : true;
  const noProvider = health ? health.providers.every((p) => !p.configured) : false;
  const hasResults = !!plan || !!comparison;

  const lastRun = [...messages].reverse().find((m): m is Extract<ChatMessage, { role: "assistant" }> => m.role === "assistant" && !!m.run)?.run;
  const summary = lastRun ? runSummary(lastRun) : null;
  const stepsShown = stepsMode === "open" || (stepsMode === "auto" && running);

  const sidebar = <Sidebar plans={plans} activeId={plan?.id} onOpen={openPlan} onDelete={removePlan} onNew={startNew} disabled={running} health={health} me={me} />;

  return (
    <div className="flex h-dvh bg-background">
      {/* Navigation rail: fixed on desktop, a drawer below 1024px */}
      <aside className="hidden w-[216px] shrink-0 lg:block">{sidebar}</aside>
      {drawer && (
        <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true" aria-label="Saved plans">
          <button type="button" className="absolute inset-0 bg-[#0F172A]/60" onClick={() => setDrawer(false)} aria-label="Close menu" />
          <aside className="absolute inset-y-0 left-0 w-[260px] max-w-[85vw]">
            {sidebar}
            <button type="button" onClick={() => setDrawer(false)} aria-label="Close" className="absolute right-2 top-3 rounded-md p-1.5 text-sidebar-muted hover:bg-sidebar-active hover:text-white">
              <X className="size-4" />
            </button>
          </aside>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        {/* Below 1024px the rail becomes a 56px dark bar */}
        <div className="flex h-14 shrink-0 items-center gap-3 bg-sidebar px-3 lg:hidden">
          <button type="button" onClick={() => setDrawer(true)} aria-label="Open saved plans" className="grid size-9 place-items-center rounded-lg text-sidebar-text hover:bg-sidebar-active">
            <Menu className="size-5" />
          </button>
          <Mark />
          <span className="text-[15px] font-semibold tracking-[-0.01em] text-white">Account Planner</span>
        </div>

        <TopBar plan={plan} draft={draft} draftStage={draftStage} health={health} busy={running} />

        {/* Below 1024px: one panel at a time. The report comes first once there is one. */}
        <div className="flex shrink-0 border-b bg-card lg:hidden" role="tablist" aria-label="View">
          {(
            [
              ["results", "Analysis"],
              ["chat", "Agent Thread"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              role="tab"
              type="button"
              aria-selected={mobileView === id}
              onClick={() => setMobileView(id)}
              className={cn("flex flex-1 items-center justify-center gap-2 border-b-2 py-3 text-sm font-medium", mobileView === id ? "border-primary text-primary" : "border-transparent text-muted-foreground")}
            >
              {label}
              {id === "results" && hasResults && mobileView !== "results" && <span className="size-1.5 rounded-full bg-primary" aria-label="has content" />}
              {id === "chat" && running && mobileView !== "chat" && <span className="pulse-dot size-1.5 rounded-full bg-primary" aria-label="agent is working" />}
            </button>
          ))}
        </div>

        <main className="grid min-h-0 flex-1 grid-cols-1 gap-5 p-3 sm:p-5 lg:grid-cols-12">
          {/* Agent thread and the follow-up composer */}
          <section aria-label="Agent Thread" className={cn("min-h-0 flex-col gap-4 lg:col-span-5 xl:col-span-4", mobileView === "chat" ? "flex" : "hidden lg:flex")}>
            <Card className="flex min-h-0 flex-1 flex-col overflow-hidden">
              <div className="flex h-12 shrink-0 items-center justify-between gap-3 border-b px-4">
                <h2 className="text-sm font-semibold">Agent Thread</h2>
                <div className="flex min-w-0 items-center gap-1.5 text-xs tabular-nums text-muted-foreground">
                  {summary && (
                    <span className="truncate">
                      {summary.steps} step{summary.steps === 1 ? "" : "s"}
                      {summary.seconds ? ` · ${summary.seconds}s` : ""}
                      {summary.providers.length ? ` · ${summary.providers.join(" + ")}` : ""}
                    </span>
                  )}
                  {summary && (
                    <button
                      type="button"
                      onClick={() => setStepsMode(stepsShown ? "closed" : "open")}
                      aria-label={stepsShown ? "Hide run steps" : "Show run steps"}
                      title={stepsShown ? "Hide run steps" : "Show run steps"}
                      className="grid size-7 shrink-0 place-items-center rounded-md hover:bg-muted"
                    >
                      <ChevronDown className={cn("size-4 transition-transform", stepsShown && "rotate-180")} aria-hidden />
                    </button>
                  )}
                </div>
              </div>
              <div className="min-h-0 flex-1 overflow-y-auto p-4">
                {messages.length === 0 ? (
                  <div className="space-y-5">
                    <div>
                      <h3 className="text-base font-bold tracking-[-0.01em]">What account are we researching?</h3>
                      <p className="mt-1 text-sm leading-relaxed text-ink-2">Name a company and your sales goal. The agent plans its research, runs web search and market data in parallel, then checks its own plan.</p>
                    </div>
                    {seller !== undefined && (
                      <p className="text-[13px] leading-snug text-ink-2">
                        {seller ? (
                          <>
                            Plans are written for <span className="font-medium text-foreground">{seller}</span>.{" "}
                            <Link href="/profile" className="text-primary hover:underline">
                              Change
                            </Link>
                          </>
                        ) : (
                          <>
                            <Link href="/profile" className="font-medium text-primary hover:underline">
                              Describe what you sell
                            </Link>{" "}
                            and every plan says how your product fits the account, who to contact, and what to write to them.
                          </>
                        )}
                      </p>
                    )}
                    {noProvider && (
                      <p role="alert" className="rounded-lg border border-warning/30 bg-[#FFFBEB] px-3 py-2 text-xs text-[#78350F]">
                        No AI provider is configured. Add GROQ_API_KEY, GOOGLE_API_KEY or NVIDIA_API_KEY to web/.env.local and restart the server.
                      </p>
                    )}
                    <ul className="space-y-2">
                      {STARTERS.map((s) => (
                        <li key={s.title}>
                          <button
                            type="button"
                            onClick={() => void send(s.text)}
                            disabled={running}
                            className="block w-full rounded-lg border bg-card p-3 text-left transition-colors hover:border-primary hover:bg-accent disabled:opacity-60"
                          >
                            <span className="block text-sm font-medium">{s.title}</span>
                            <span className="mt-0.5 block text-[13px] leading-snug text-muted-foreground">{s.text}</span>
                          </button>
                        </li>
                      ))}
                    </ul>
                  </div>
                ) : (
                  <Chat messages={messages} running={running} stepsMode={stepsMode} />
                )}
              </div>
            </Card>
            <Composer busy={running} onSend={send} onStop={stop} voiceEnabled={voiceEnabled} hasPlan={hasResults} />
          </section>

          {/* Analysis canvas */}
          <section aria-label="Analysis Canvas" className={cn("min-h-0 min-w-0 lg:col-span-7 xl:col-span-8", mobileView === "results" ? "block" : "hidden lg:block")}>
            <ResultsPanel plan={plan} draft={draft} charts={charts} comparison={comparison} tab={tab} onTab={setTab} busy={running} onRefresh={(t) => void send(t)} onWatchChange={() => void refreshPlans()} hasProfile={seller === undefined ? null : !!seller} />
          </section>
        </main>
      </div>
    </div>
  );
}