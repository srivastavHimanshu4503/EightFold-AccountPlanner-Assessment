/** Central, typed access to environment configuration. Server-side only. */

export type ProviderId = "gemini" | "nvidia" | "groq";
export type ModelRole = "fast" | "deep";
export type SearchProviderId = "exa" | "brave" | "serpapi" | "duckduckgo";

const clean = (v: string | undefined) => (v ?? "").trim();

export const env = {
  get googleKey() {
    return clean(process.env.GOOGLE_API_KEY) || clean(process.env.GEMINI_API_KEY);
  },
  get geminiModel() {
    return clean(process.env.GEMINI_MODEL) || "gemini-2.5-flash";
  },
  get nvidiaKey() {
    return clean(process.env.NVIDIA_API_KEY);
  },
  get nvidiaModel() {
    return clean(process.env.NVIDIA_MODEL) || "deepseek-ai/deepseek-v4-flash";
  },
  get nvidiaBaseUrl() {
    return clean(process.env.NVIDIA_BASE_URL) || "https://integrate.api.nvidia.com/v1";
  },
  get groqKey() {
    return clean(process.env.GROQ_API_KEY);
  },
  /** Optional override, for a proxy or a local test double. Empty means the provider default. */
  get groqBaseUrl() {
    return clean(process.env.GROQ_BASE_URL);
  },
  get groqModel() {
    return clean(process.env.GROQ_MODEL) || "openai/gpt-oss-120b";
  },
  get serpKey() {
    return clean(process.env.SERP_API_KEY) || clean(process.env.SERPAPI_API_KEY);
  },
  get exaKey() {
    return clean(process.env.EXA_API_KEY);
  },
  get braveKey() {
    return clean(process.env.BRAVE_API_KEY) || clean(process.env.BRAVE_SEARCH_API_KEY);
  },
  /** Search providers in the order they are tried. DuckDuckGo (no key) is always kept as the last resort. */
  searchOrder(): SearchProviderId[] {
    const valid: SearchProviderId[] = ["exa", "brave", "serpapi", "duckduckgo"];
    const given = clean(process.env.SEARCH_PROVIDERS)
      .split(",")
      .map((s) => s.trim().toLowerCase())
      .filter((s): s is SearchProviderId => (valid as string[]).includes(s));
    const order = given.length ? given : (["exa", "brave", "serpapi"] as SearchProviderId[]);
    return [...new Set([...order.filter((id) => id !== "duckduckgo"), "duckduckgo" as const])];
  },
  /** When set, plans and conversation memory live in this Postgres database instead of local SQLite files. */
  /**
   * The Postgres connection string. DATABASE_URL_UNPOOLED wins when both are set: the Neon integration on Vercel sets
   * DATABASE_URL to its pooler (PgBouncer in transaction mode), which cannot hold the session advisory lock that
   * migrations and the LangGraph checkpointer setup take, and a lock left behind would block every later start.
   */
  get databaseUrl() {
    return clean(process.env.DATABASE_URL_UNPOOLED) || clean(process.env.DATABASE_URL);
  },
  /** True on Vercel, where the file system is read-only and not kept between requests. */
  get onVercel() {
    return clean(process.env.VERCEL) === "1";
  },
  /** Bearer token the scheduler (cron) must present to POST /api/cron/refresh. 16+ characters, or scheduling is off. */
  get cronSecret() {
    const s = clean(process.env.CRON_SECRET);
    return s.length >= 16 ? s : "";
  },
  /** Plans re-researched per scheduler call. Each costs model and search quota, so the default is 1 (max 5). */
  get cronBatch() {
    const n = Math.floor(Number(process.env.CRON_BATCH));
    return Number.isFinite(n) && n >= 1 ? Math.min(n, 5) : 1;
  },
  /** When true, nothing works without a signed-in account (no guest mode). */
  get requireAccount() {
    return /^(1|true|yes|on)$/i.test(clean(process.env.REQUIRE_ACCOUNT));
  },
  /** When false, no one can make a read-only share link, and existing links stop opening. */
  get allowSharing() {
    return !/^(0|false|no|off)$/i.test(clean(process.env.ALLOW_SHARING));
  },
  /** When false, only addresses listed in ADMIN_EMAILS can create an account; an administrator adds everyone else. */
  get allowRegistration() {
    return !/^(0|false|no|off)$/i.test(clean(process.env.ALLOW_REGISTRATION));
  },
  /** Addresses that become administrators when they register. Compared case-insensitively. */
  get adminEmails(): string[] {
    return clean(process.env.ADMIN_EMAILS)
      .split(",")
      .map((s) => s.trim().toLowerCase())
      .filter(Boolean);
  },
  get rateLimitPerMinute() {
    const n = Number(process.env.RATE_LIMIT_PER_MINUTE);
    return Number.isFinite(n) && n > 0 ? n : 12;
  },
  order(role: ModelRole): ProviderId[] {
    const override = clean(role === "fast" ? process.env.FAST_ORDER : process.env.DEEP_ORDER);
    const defaults: ProviderId[] = role === "fast" ? ["gemini", "groq", "nvidia"] : ["nvidia", "groq", "gemini"];
    if (!override) return defaults;
    const parsed = override
      .split(",")
      .map((s) => s.trim().toLowerCase())
      .filter((s): s is ProviderId => s === "gemini" || s === "nvidia" || s === "groq");
    return parsed.length ? parsed : defaults;
  },
};
