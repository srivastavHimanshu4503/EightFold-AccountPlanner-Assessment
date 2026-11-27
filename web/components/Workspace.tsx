"use client";

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { GitCompare, MessageSquare, PanelRight, Search, Sparkles, X } from "lucide-react";
import type { AccountPlan, ChartBundle, Comparison } from "@/lib/schemas";
import { streamChat } from "@/lib/client/sse";
import { Chat } from "./Chat";
import { Composer } from "./Composer";
import { Header, type Health } from "./Header";
import { ResultsPanel, type Tab } from "./ResultsPanel";
import { Sidebar, type PlanRow } from "./Sidebar";
import { cn } from "./ui";
import type { ChatMessage, RunTrace } from "./types";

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
  { icon: Search, title: "Research a company", text: "Research Microsoft. I'm selling an AI-powered cybersecurity platform to their enterprise customers" },
  { icon: GitCompare, title: "Compare two accounts", text: "Compare Adobe vs Salesforce" },
  { icon: Sparkles, title: "Research a private company", text: "Research Stripe, I'm pitching our fraud detection API" },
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
  const [plans, setPlans] = useState<PlanRow[]>([]);
  const [health, setHealth] = useState<Health | null>(null);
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
    void fetch("/api/health", { cache: "no-store" })
      .then((r) => r.json())
      .then((h: Health) => setHealth(h))
      .catch(() => undefined);
    if (init.planId) {
      void fetch(`/api/plans/${init.planId}`, { cache: "no-store" })
        .then((r) => (r.ok ? r.json() : null))
        .then((d: { plan: AccountPlan; charts: ChartBundle } | null) => {
          if (!d) return;
          setPlan(d.plan);
          setCharts(d.charts);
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

  return (
    <div className="flex h-dvh flex-col">
      <Header health={health} onMenu={() => setDrawer(true)} />

      {/* Mobile / tablet: switch between chat and results */}
      <div className="flex shrink-0 border-b bg-card/60 lg:hidden" role="tablist" aria-label="View">
        {(
          [
            ["chat", "Chat", MessageSquare],
            ["results", "Results", PanelRight],
          ] as const
        ).map(([id, label, Icon]) => (
          <button
            key={id}
            role="tab"
            type="button"
            aria-selected={mobileView === id}
            onClick={() => setMobileView(id)}
            className={cn("flex flex-1 items-center justify-center gap-2 border-b-2 py-2.5 text-sm font-medium", mobileView === id ? "border-primary text-foreground" : "border-transparent text-muted-foreground")}
          >
            <Icon className="size-4" aria-hidden />
            {label}
            {id === "results" && hasResults && <span className="size-1.5 rounded-full bg-primary" aria-label="has content" />}
          </button>
        ))}
      </div>

      <div className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[minmax(340px,440px)_1fr] xl:grid-cols-[250px_minmax(360px,460px)_1fr]">
        {/* Saved plans: static on xl, drawer below */}
        <aside className="hidden border-r bg-card/40 xl:block">
          <Sidebar plans={plans} activeId={plan?.id} onOpen={openPlan} onDelete={removePlan} onNew={startNew} disabled={running} />
        </aside>
        {drawer && (
          <div className="fixed inset-0 z-40 xl:hidden" role="dialog" aria-modal="true" aria-label="Saved plans">
            <button type="button" className="absolute inset-0 bg-black/50" onClick={() => setDrawer(false)} aria-label="Close menu" />
            <aside className="absolute inset-y-0 left-0 w-72 max-w-[85vw] border-r bg-card shadow-xl">
              <button type="button" onClick={() => setDrawer(false)} aria-label="Close" className="absolute right-2 top-2 rounded-md p-1.5 text-muted-foreground hover:bg-muted">
                <X className="size-4" />
              </button>
              <Sidebar plans={plans} activeId={plan?.id} onOpen={openPlan} onDelete={removePlan} onNew={startNew} disabled={running} />
            </aside>
          </div>
        )}

        {/* Chat */}
        <section aria-label="Chat" className={cn("min-h-0 flex-col border-r", mobileView === "chat" ? "flex" : "hidden lg:flex")}>
          <div className="min-h-0 flex-1 overflow-y-auto">
            {messages.length === 0 ? (
              <div className="space-y-5 p-5">
                <div>
                  <h2 className="text-lg font-semibold">What account are we researching?</h2>
                  <p className="mt-1 text-sm text-muted-foreground">Name a company and your sales goal. The agent plans its research, runs web search and market data in parallel, then checks its own plan.</p>
                </div>
                {noProvider && (
                  <p role="alert" className="rounded-lg border border-warning/40 bg-warning/10 px-3 py-2 text-xs">
                    No AI provider is configured. Add GROQ_API_KEY, GOOGLE_API_KEY or NVIDIA_API_KEY to web/.env.local and restart the server.
                  </p>
                )}
                <div className="grid gap-2">
                  {STARTERS.map((s) => (
                    <button
                      key={s.title}
                      type="button"
                      onClick={() => void send(s.text)}
                      disabled={running}
                      className="flex items-start gap-3 rounded-xl border bg-card p-3 text-left transition-colors hover:border-primary/50 hover:bg-accent/50 disabled:opacity-60"
                    >
                      <s.icon className="mt-0.5 size-4 shrink-0 text-primary" aria-hidden />
                      <span>
                        <span className="block text-sm font-medium">{s.title}</span>
                        <span className="block text-xs text-muted-foreground">{s.text}</span>
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <Chat messages={messages} running={running} />
            )}
          </div>
          <div className="shrink-0 border-t bg-background/80 p-3">
            <Composer busy={running} onSend={send} onStop={stop} voiceEnabled={voiceEnabled} />
          </div>
        </section>

        {/* Results */}
        <section aria-label="Results" className={cn("min-h-0 min-w-0 bg-background", mobileView === "results" ? "block" : "hidden lg:block")}>
          <ResultsPanel plan={plan} draft={draft} draftStage={draftStage} charts={charts} comparison={comparison} tab={tab} onTab={setTab} busy={running} onRefresh={(t) => void send(t)} onWatchChange={() => void refreshPlans()} />
        </section>
      </div>
    </div>
  );
}
