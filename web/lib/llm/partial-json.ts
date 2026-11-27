/**
 * Incremental reading of a JSON object that is still being written.
 *
 * `completedFields(text)` takes whatever the model has produced so far (a prefix of its reply, possibly with a
 * leading <think> block or code fence) and returns every top-level field whose value is already complete. A field is
 * only returned once its value can no longer change, so a value is never shown half-written:
 *
 *   {"a": "hello", "b": [1, 2,        ->  { a: "hello" }          (b is still open)
 *   {"a": "hello", "b": [1, 2, 3], "c": 4  ->  { a: "hello", b: [1,2,3] }   (a bare number needs a following delimiter)
 */

type Fields = Record<string, unknown>;

const WS = /\s/;

/** Index just past the string that starts at `i` (which must be a quote), or -1 if it is not closed yet. */
function endOfString(s: string, i: number): number {
  for (let j = i + 1; j < s.length; j++) {
    if (s[j] === "\\") j++; // skip the escaped character, whatever it is
    else if (s[j] === '"') return j + 1;
  }
  return -1;
}

/** Index just past the object or array that starts at `i`, or -1 if it is not closed yet. */
function endOfContainer(s: string, i: number): number {
  let depth = 0;
  for (let j = i; j < s.length; j++) {
    const ch = s[j];
    if (ch === '"') {
      const e = endOfString(s, j);
      if (e === -1) return -1;
      j = e - 1;
    } else if (ch === "{" || ch === "[") depth++;
    else if (ch === "}" || ch === "]") {
      depth--;
      if (depth === 0) return j + 1;
    }
  }
  return -1;
}

/** Index just past a number, true, false or null starting at `i`; -1 unless a delimiter follows it. */
function endOfPrimitive(s: string, i: number): number {
  let j = i;
  while (j < s.length && !WS.test(s[j]) && s[j] !== "," && s[j] !== "}" && s[j] !== "]") j++;
  return j < s.length ? j : -1; // reaching the end of the text means the token may still be growing ("12" -> "123")
}

export function completedFields(raw: string): Fields {
  let text = raw;
  // Reasoning models write <think>...</think> first. While it is open nothing real has started.
  text = text.replace(/<think>[\s\S]*?<\/think>/gi, "");
  if (/<think>/i.test(text)) return {};

  const start = text.indexOf("{");
  if (start === -1) return {};

  const out: Fields = {};
  let i = start + 1;
  for (;;) {
    while (i < text.length && (WS.test(text[i]) || text[i] === ",")) i++;
    if (i >= text.length || text[i] === "}") return out;
    if (text[i] !== '"') return out; // not a key: malformed, stop rather than guess

    const keyEnd = endOfString(text, i);
    if (keyEnd === -1) return out;
    let key: string;
    try {
      key = JSON.parse(text.slice(i, keyEnd)) as string;
    } catch {
      return out;
    }

    i = keyEnd;
    while (i < text.length && WS.test(text[i])) i++;
    if (text[i] !== ":") return out; // either the colon has not arrived yet, or the text is malformed
    i++;
    while (i < text.length && WS.test(text[i])) i++;
    if (i >= text.length) return out;

    const ch = text[i];
    const end = ch === '"' ? endOfString(text, i) : ch === "{" || ch === "[" ? endOfContainer(text, i) : endOfPrimitive(text, i);
    if (end === -1) return out;

    try {
      out[key] = JSON.parse(text.slice(i, end));
    } catch {
      return out; // e.g. a trailing-comma array the model is mid-way through; the final parse will repair it
    }
    i = end;
  }
}
