import { Annotation, messagesStateReducer } from "@langchain/langgraph";
import type { BaseMessage } from "@langchain/core/messages";
import type {
  AccountPlan,
  ChartBundle,
  Critique,
  FinancialData,
  PlanDraft,
  RouteDecision,
} from "@/lib/schemas";
import type { SellerProfile } from "@/lib/profile";
import type { SearchHit } from "@/lib/tools/search";
import type { PageDoc } from "@/lib/tools/scrape";

const MAX_MEMORY = 16;

/**
 * Graph state. Every channel is last-write-wins except `messages`, so parallel branches
 * (search / financials) must write different keys, which they do.
 */
export const AgentState = Annotation.Root({
  /** Long-term conversation memory (persisted by the checkpointer per thread). */
  messages: Annotation<BaseMessage[]>({
    reducer: (a, b) => messagesStateReducer(a, b).slice(-MAX_MEMORY),
    default: () => [],
  }),
  /** Scratch messages for the tool-calling follow-up loop; reset every run. */
  scratch: Annotation<BaseMessage[]>({
    reducer: (_a, b) => b,
    default: () => [],
  }),
  userInput: Annotation<string>(),
  routing: Annotation<RouteDecision | null>(),
  company: Annotation<string>(),
  goal: Annotation<string>(),
  section: Annotation<string>(),
  steps: Annotation<number>(),

  plan: Annotation<AccountPlan | null>(),
  charts: Annotation<ChartBundle | null>(),

  queries: Annotation<string[]>(),
  hits: Annotation<SearchHit[]>(),
  pages: Annotation<PageDoc[]>(),
  fin: Annotation<FinancialData | null>(),
  draft: Annotation<PlanDraft | null>(),
  critique: Annotation<Critique | null>(),
  refined: Annotation<boolean>(),
  models: Annotation<Record<string, string>>(),
  /** What the user sells (loaded by the router from their profile), or null. */
  seller: Annotation<SellerProfile | null>(),
  /** When this run started (ms), for the measured run time saved with the plan. */
  startedAt: Annotation<number>(),
});

export type State = typeof AgentState.State;

/** Values written at the start of every run so nothing leaks from the previous turn. */
export const RESET_INPUT = {
  routing: null,
  company: "",
  goal: "",
  section: "",
  steps: 0,
  charts: null,
  queries: [],
  hits: [],
  pages: [],
  fin: null,
  draft: null,
  critique: null,
  refined: false,
  models: {},
  seller: null,
  startedAt: 0,
  scratch: [],
} satisfies Partial<State>;
