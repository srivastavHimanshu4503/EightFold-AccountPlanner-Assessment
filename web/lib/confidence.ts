/**
 * Explains a section's confidence rating from the evidence saved with the plan.
 * Pure and dependency-free. Client code may import it.
 *
 * The rating itself is the model's judgement. This adds the facts a reader needs to check it: which sources are
 * cited for the section, how many distinct sites they come from, and a caution when the evidence does not
 * support the level (the synthesis prompt reserves HIGH for two or more independent sources or verified market data).
 */
import type { AccountPlan, Level, SectionKey, Source, SourceKind } from "@/lib/schemas";

export interface ConfidenceExplanation {
  level: Level;
  rationale: string;
  /** Sources cited for this section, in id order. */
  sources: Source[];
  /** Distinct websites among those sources (www. ignored). */
  sites: number;
  kinds: Partial<Record<SourceKind, number>>;
  /** True for a public company's financial snapshot, whose figures come straight from market data. */
  verified: boolean;
  /** Set when the cited evidence looks too thin for the level. Absent when nothing looks wrong. */
  caution?: string;
}

const site = (s: Source) => s.domain.toLowerCase().replace(/^www\./, "");

export function explainConfidence(plan: AccountPlan, key: SectionKey): ConfidenceExplanation | null {
  const conf = plan.confidence?.[key];
  if (!conf) return null;

  const byId = new Map((plan.sources ?? []).map((s) => [s.id, s]));
  const sources = [...new Set(plan.citations?.[key] ?? [])]
    .sort((a, b) => a - b)
    .map((id) => byId.get(id))
    .filter((s): s is Source => !!s);

  const kinds: Partial<Record<SourceKind, number>> = {};
  for (const s of sources) kinds[s.kind] = (kinds[s.kind] ?? 0) + 1;
  const sites = new Set(sources.map(site)).size;
  const verified = key === "financial_snapshot" && plan.isPublic && conf.level === "HIGH";

  let caution: string | undefined;
  if (!verified) {
    if (sources.length === 0) {
      caution = "No sources are cited for this section. Treat it as the model's inference.";
    } else if (conf.level === "HIGH" && sites < 2) {
      caution = "Rated HIGH, but all cited sources are from one site. HIGH is meant for two or more independent sources.";
    }
  }

  return { level: conf.level, rationale: (conf.rationale ?? "").trim(), sources, sites, kinds, verified, ...(caution ? { caution } : {}) };
}

/** "2 sources from 2 sites: 1 official, 1 news" */
export function describeEvidence(e: ConfidenceExplanation): string {
  if (e.sources.length === 0) return e.verified ? "Verified market data" : "No cited sources";
  const n = e.sources.length;
  const parts = Object.entries(e.kinds).map(([k, c]) => `${c} ${k}`);
  return `${n} ${n === 1 ? "source" : "sources"} from ${e.sites} ${e.sites === 1 ? "site" : "sites"}: ${parts.join(", ")}`;
}
