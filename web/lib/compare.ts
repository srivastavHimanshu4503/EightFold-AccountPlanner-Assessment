/** Presentation maths for the comparison table. Pure, so it can be tested without rendering anything. */
import type { Comparison } from "@/lib/schemas";

export type Metric = Comparison["metrics"][number];

/** "$91.5B" for billions of dollars, "25%" for percentages, otherwise the number and its unit. */
export function showMetric(v: number | undefined, unit?: string): string {
  if (v === undefined) return "n/a";
  if (unit === "$B") return `$${v}B`;
  if (unit === "%") return `${v}%`;
  return `${v}${unit ? ` ${unit}` : ""}`;
}

/**
 * How far A is from B. Money and counts: relative difference. Percentages: difference in percentage points, because
 * "12% vs 10%" is 2 points, not "+20%". Null when either side is missing, or B is zero for a relative difference.
 */
export function diffOf(m: Metric): { text: string; sign: -1 | 0 | 1 } | null {
  if (m.a === undefined || m.b === undefined) return null;
  if (m.unit === "%") {
    const d = Math.round((m.a - m.b) * 10) / 10;
    return { text: `${d > 0 ? "+" : ""}${d} pp`, sign: Math.sign(d) as -1 | 0 | 1 };
  }
  if (m.b === 0) return null;
  const pct = Math.round(((m.a - m.b) / Math.abs(m.b)) * 1000) / 10;
  return { text: `${pct > 0 ? "+" : ""}${pct}%`, sign: Math.sign(pct) as -1 | 0 | 1 };
}

/** Which side leads on a metric. Every metric in the table is better when higher. Null for a tie or missing data. */
export const leader = (m: Metric): "A" | "B" | null => (m.a === undefined || m.b === undefined || m.a === m.b ? null : m.a > m.b ? "A" : "B");
