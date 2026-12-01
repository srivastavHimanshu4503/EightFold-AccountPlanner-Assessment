import { accessRequired } from "@/lib/access";
import { guard } from "@/lib/auth/guard";
import { backend } from "@/lib/db";
import { env, type ProviderId } from "@/lib/env";
import { json } from "@/lib/http";
import { plannedProvider, probeProvider, providerState } from "@/lib/llm/providers";
import { pgPool } from "@/lib/pg";
import { searchProviderState } from "@/lib/tools/search";

export const runtime = "nodejs";

const IDS: ProviderId[] = ["gemini", "nvidia", "groq"];
const ROLE_OF: Record<ProviderId, string> = { gemini: "fast tasks", nvidia: "deep synthesis", groq: "fallback + speech-to-text" };

/** Lists the DeepSeek models this NVIDIA key can actually call, so NVIDIA_MODEL can be set correctly. */
async function nvidiaModels(): Promise<{ deepseek: string[]; error?: string }> {
  try {
    const res = await fetch(`${env.nvidiaBaseUrl}/models`, {
      headers: { Authorization: `Bearer ${env.nvidiaKey}` },
      signal: AbortSignal.timeout(10_000),
      cache: "no-store",
    });
    if (!res.ok) return { deepseek: [], error: `HTTP ${res.status}` };
    const data = (await res.json()) as { data?: { id: string }[] };
    return { deepseek: (data.data ?? []).map((m) => m.id).filter((id) => /deepseek/i.test(id)) };
  } catch (err) {
    return { deepseek: [], error: err instanceof Error ? err.message : "failed" };
  }
}

/** With Postgres, checks that the database answers. Never includes the connection string. */
async function storageStatus(probe: boolean) {
  const kind = backend();
  if (kind === "sqlite" || !probe) return { backend: kind };
  try {
    await pgPool().query("SELECT 1");
    return { backend: kind, reachable: true };
  } catch (err) {
    return { backend: kind, reachable: false, error: err instanceof Error ? err.message : "failed" };
  }
}

/**
 * GET /api/health            -> configuration only (no network calls, no secrets)
 * GET /api/health?probe=1    -> also sends a tiny request to each configured provider and to the database
 */
export async function GET(req: Request) {
  const g = await guard(req, "app:use");
  if (!g.ok) return g.res;
  const probe = new URL(req.url).searchParams.get("probe") === "1";
  const providers = await Promise.all(
    IDS.map(async (id) => {
      const s = providerState(id);
      const base = { id, role: ROLE_OF[id], configured: s.configured, model: s.model, tripped: s.tripped, lastError: s.reason };
      if (!probe || !s.configured) return base;
      const result = await probeProvider(id);
      const extra = id === "nvidia" ? await nvidiaModels() : {};
      return { ...base, probe: result, ...extra };
    }),
  );
  return json({
    access: { required: accessRequired() },
    storage: await storageStatus(probe),
    schedule: { available: !!env.cronSecret },
    providers,
    routing: { fast: plannedProvider("fast"), deep: plannedProvider("deep") },
    search: {
      order: env.searchOrder(),
      providers: Object.fromEntries(env.searchOrder().map((id) => [id, searchProviderState(id)])),
    },
    notes: [
      "gemini-2.5-flash is retired by Google on 2026-12-01 and rerouted to gemini-3.5-flash-lite. Set GEMINI_MODEL to a current model.",
    ],
  });
}
