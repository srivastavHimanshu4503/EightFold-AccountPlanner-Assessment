/** Central, typed access to environment configuration. Server-side only. */

export type ProviderId = "gemini" | "nvidia" | "groq";
export type ModelRole = "fast" | "deep";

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
  get tavilyKey() {
    return clean(process.env.TAVILY_API_KEY);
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
