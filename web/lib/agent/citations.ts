/**
 * Inline citation handling.
 *
 * Models cite sources in many styles: [1], 【2】, (source 3), [S4], (sources 1, 3 and 5), [Source 2].
 * We normalise all of them to one marker, `[n]`, and drop any marker that does not point at a real source,
 * so the UI can turn every marker into a working link and no hallucinated number survives.
 */

/** Maps the number the model wrote to the final source id, or null if there is no such source. */
export type IdMapper = (n: number) => number | null;

const MAX_ID = 99; // anything larger is a year or a quantity, never a source number

// A candidate group: [ ... ], 【 ... 】, or ( ... ). Round brackets must say "source" so "(1)" or "(2026)" are left alone.
const GROUP = /\[([^\[\]\n]{1,60})\]|\u3010([^\u3010\u3011\n]{1,60})\u3011|\(\s*((?:sources?|src|refs?|refs\.|ref\.)\b[^()\n]{1,60})\)/gi;

/** Parses the inside of a group into ids, or returns null when it is not a pure citation list. */
function parseIds(inner: string, requireWord: boolean): number[] | null {
  const s = inner.trim().replace(/\s+/g, " ");
  const word = "(?:sources?|src|refs?\\.?|s)";
  // item := [word] number [ (-|–|—|to) number ]     list := item (sep item)*
  const item = `(?:${word}\\s*)?\\d{1,3}(?:\\s*(?:-|\u2013|\u2014|to)\\s*\\d{1,3})?`;
  const sep = "(?:\\s*[,;&/]\\s*|\\s+and\\s+|\\s*,\\s*and\\s+|\\s+)";
  const whole = new RegExp(`^${item}(?:${sep}${item})*$`, "i");
  if (!whole.test(s)) return null;
  if (requireWord && !/(?:sources?|src|refs?)/i.test(s)) return null;

  const ids: number[] = [];
  const parts = s.matchAll(new RegExp(`(?:${word}\\s*)?(\\d{1,3})(?:\\s*(?:-|\u2013|\u2014|to)\\s*(\\d{1,3}))?`, "gi"));
  for (const m of parts) {
    const a = Number(m[1]);
    const b = m[2] ? Number(m[2]) : a;
    if (a > MAX_ID || b > MAX_ID || b < a || b - a > 6) return null; // a year, a count, or a nonsense range
    for (let n = a; n <= b; n++) ids.push(n);
  }
  return ids.length ? ids : null;
}

/** Rewrites every recognised citation in `text` as `[n][m]`, remapping ids and removing unresolvable ones. */
export function normalizeCitations(text: string, map: IdMapper): string {
  if (!text) return text;
  const out = text.replace(GROUP, (whole, square: string | undefined, fullwidth: string | undefined, round: string | undefined, offset: number, full: string) => {
    const inner = square ?? fullwidth ?? round ?? "";
    // Markdown links look like [text](url); a bracket group directly followed by "(" is a link label, not a citation.
    if (square !== undefined && full[offset + whole.length] === "(") return whole;
    const ids = parseIds(inner, round !== undefined);
    if (!ids) return whole;
    const resolved = [...new Set(ids.map(map).filter((n): n is number => n !== null))].sort((a, b) => a - b);
    return resolved.map((n) => `[${n}]`).join("");
  });
  // Removing a marker can leave "word ." or double spaces behind.
  return out.replace(/[ \t]+([.,;:!?])/g, "$1").replace(/[ \t]{2,}/g, " ").trim();
}

/** All `[n]` ids appearing in already-normalised text. */
export function extractIds(text: string): number[] {
  const ids = new Set<number>();
  for (const m of (text ?? "").matchAll(/\[(\d{1,3})\]/g)) ids.add(Number(m[1]));
  return [...ids].sort((a, b) => a - b);
}

/** Splits text into plain and citation parts so a UI can render citations as links. */
export function splitCitations(text: string): ({ text: string } | { id: number })[] {
  const parts: ({ text: string } | { id: number })[] = [];
  let last = 0;
  for (const m of text.matchAll(/\[(\d{1,3})\]/g)) {
    if (m.index! > last) parts.push({ text: text.slice(last, m.index) });
    parts.push({ id: Number(m[1]) });
    last = m.index! + m[0].length;
  }
  if (last < text.length) parts.push({ text: text.slice(last) });
  return parts;
}
