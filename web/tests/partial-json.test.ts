import { describe, expect, it } from "vitest";
import { completedFields } from "@/lib/llm/partial-json";

const DOCS: Record<string, unknown> = {
  simple: { a: "hello", b: 2, c: true, d: null, e: [1, 2, 3], f: { g: "x" } },
  tricky_strings: { quote: 'He said "hi"', brace: "a } and { b", bracket: "x ] y [ z", backslash: "C:\\path\\n", unicode: "caf\u00e9 \u20b9 \u65e5\u672c \u2705", newline: "line1\nline2", colon: "k: v, w" },
  nested: { competitors: [{ name: "A", scores: { x: 1, y: [1, 2, { z: "}" }] } }, { name: "B" }], after: "done" },
  numbers: { int: 12345, neg: -7, float: 3.14159, exp: 1e3, zero: 0 },
  empties: { s: "", a: [], o: {}, n: null },
  plan_like: {
    company_overview: "Acme builds software (source 1).",
    competitors: [{ name: "Rival", differentiation: "Cheaper", scores: { market_presence: 7 } }],
    pain_points: ["One", "Two with \"quotes\""],
    confidence: { company_overview: { level: "HIGH", rationale: "ok" } },
    citations: { company_overview: [1, 2] },
  },
};

describe("completedFields on every prefix of a document", () => {
  for (const [name, doc] of Object.entries(DOCS)) {
    const text = JSON.stringify(doc, null, 2);

    it(`${name}: never returns a half-written value, and never loses or changes a field as text arrives`, () => {
      let previous: Record<string, unknown> = {};
      for (let n = 0; n <= text.length; n++) {
        const got = completedFields(text.slice(0, n));
        for (const [k, v] of Object.entries(got)) {
          expect(v, `field ${k} at ${n} chars`).toEqual((doc as Record<string, unknown>)[k]); // exactly the final value
        }
        for (const k of Object.keys(previous)) expect(k in got, `field ${k} vanished at ${n} chars`).toBe(true);
        previous = got;
      }
    });

    it(`${name}: returns every field once the text is complete`, () => {
      expect(completedFields(text)).toEqual(doc);
    });

    it(`${name}: works on compact JSON too`, () => {
      expect(completedFields(JSON.stringify(doc))).toEqual(doc);
    });
  }
});

describe("fields appear in order, as soon as they are finished", () => {
  it("holds a field back until its value closes", () => {
    expect(completedFields('{"a": "hello", "b": [1, 2,')).toEqual({ a: "hello" });
    expect(completedFields('{"a": "hello", "b": [1, 2, 3]')).toEqual({ a: "hello", b: [1, 2, 3] });
  });
  it("does not return a number that might still be growing", () => {
    expect(completedFields('{"a": 12')).toEqual({});
    expect(completedFields('{"a": 12,')).toEqual({ a: 12 });
    expect(completedFields('{"a": 12 ')).toEqual({ a: 12 });
    expect(completedFields('{"a": tru')).toEqual({});
  });
  it("does not return a string that is not closed", () => {
    expect(completedFields('{"a": "partial')).toEqual({});
    expect(completedFields('{"a": "ends with backslash\\')).toEqual({});
    expect(completedFields('{"a": "escaped quote \\" still open')).toEqual({});
  });
  it("waits for the key, colon and value to arrive", () => {
    for (const t of ["{", '{"', '{"ab', '{"ab"', '{"ab":', '{"ab": ']) expect(completedFields(t)).toEqual({});
  });
});

describe("model noise around the JSON", () => {
  it("ignores a code fence and chatter before the object", () => {
    expect(completedFields('Here you go:\n```json\n{"a": 1, "b": "x"}\n```')).toEqual({ a: 1, b: "x" });
    expect(completedFields('```json\n{"a": 1,')).toEqual({ a: 1 });
  });
  it("returns nothing while a <think> block is still open, and ignores it once closed", () => {
    expect(completedFields('<think>I will output {"a": 1} soon')).toEqual({});
    expect(completedFields('<think>the answer is {"a": 99}</think>\n{"a": 1, "b": 2}')).toEqual({ a: 1, b: 2 });
    expect(completedFields('<think>draft</think>\n{"a": 1')).toEqual({});
  });
  it("is safe on empty or non-JSON text", () => {
    for (const t of ["", "   ", "no json here", "[1,2,3]", "}"]) expect(completedFields(t)).toEqual({});
  });
  it("stops at malformed input instead of guessing", () => {
    expect(completedFields('{"a": 1, oops, "b": 2}')).toEqual({ a: 1 });
    expect(completedFields('{"a": 1, "b" 2}')).toEqual({ a: 1 });
  });
  it("does not return a field whose container the model has left with a trailing comma, and recovers nothing wrong", () => {
    // The container closes, but "[1, 2,]" is not valid JSON; the final repair parse handles it, not this reader.
    expect(completedFields('{"a": 1, "b": [1, 2,], "c": 3}')).toEqual({ a: 1 });
  });
  it("keeps the last value when a key repeats", () => {
    expect(completedFields('{"a": 1, "a": 2}')).toEqual({ a: 2 });
  });
});

describe("speed", () => {
  it("handles a very large reply being re-scanned on every chunk", () => {
    const big = JSON.stringify({ a: "x".repeat(20_000), list: Array.from({ length: 2000 }, (_, i) => ({ i, t: "item " + i })), z: 1 });
    const t = Date.now();
    for (let n = 0; n < 40; n++) completedFields(big.slice(0, Math.floor((big.length * (n + 1)) / 40)));
    expect(Date.now() - t).toBeLessThan(2000);
  });
});
