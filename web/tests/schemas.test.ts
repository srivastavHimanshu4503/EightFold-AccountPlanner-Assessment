import { describe, expect, it } from "vitest";
import { ComparisonDraftSchema, CritiqueSchema, PlanDraftSchema, RouteSchema } from "@/lib/schemas";
import { extractJson, rateLimitWaitMs, stripThinking, unwrapSingleKey } from "@/lib/llm/providers";

const citations = (value: unknown) => {
  const r = PlanDraftSchema.parse({ citations: { company_overview: value } });
  return r.citations?.company_overview;
};

describe("plan schema tolerates the shapes real models return", () => {
  // Regression: Groq returned citations as strings, which used to fail validation on most runs.
  it.each([
    ["numbers", [1, 2], [1, 2]],
    ["numeric strings", ["1", "2"], [1, 2]],
    ["bracketed", ["[1]", "[2]"], [1, 2]],
    ["prefixed", ["S1", "source 2"], [1, 2]],
    ["mixed", [1, "2", "[3]"], [1, 2, 3]],
    ["duplicates", [1, "1", "[1]"], [1]],
    ["junk is dropped", ["n/a", null, {}, "none"], []],
    // Regression: a model wrote source 0 (counting from zero), which rejected the whole plan and failed a scheduled refresh.
    ["zero and negatives are dropped, not fatal", [0, "0", "[0]", -1, 0.4, 2], [2]],
    ["only a zero", [0], []],
    ["huge and non-finite numbers", [Infinity, NaN, 7], [7]],
    ["a single value", "3", [3]],
    ["null", null, []],
  ])("citations: %s", (_name, input, expected) => {
    expect(citations(input)).toEqual(expected);
  });

  it("accepts competitors and executives written as plain strings", () => {
    const r = PlanDraftSchema.parse({
      competitors: ["Cisco", "Fortinet - firewall focus"],
      key_executives: ["Satya Nadella - CEO"],
    });
    expect(r.competitors).toEqual([
      { name: "Cisco", differentiation: "" },
      { name: "Fortinet", differentiation: "firewall focus" },
    ]);
    expect(r.key_executives?.[0]).toMatchObject({ name: "Satya Nadella", title: "CEO" });
  });

  it("coerces scores, confidence levels and scalar-for-list mistakes", () => {
    const r = PlanDraftSchema.parse({
      competitors: [{ name: "X", differentiation: "d", scores: { market_presence: "8", product_breadth: 99, enterprise_fit: -3, innovation: "n/a", pricing_power: 6 } }],
      confidence: { company_overview: { level: "High (verified)", rationale: null } },
      pain_points: "just one",
    });
    expect(r.competitors?.[0].scores).toEqual({ market_presence: 8, product_breadth: 10, enterprise_fit: 0, innovation: 5, pricing_power: 6 });
    expect(r.confidence?.company_overview).toEqual({ level: "HIGH", rationale: "" });
    expect(r.pain_points).toEqual(["just one"]);
  });

  it("flattens objects the model put where a string belongs", () => {
    const r = PlanDraftSchema.parse({ company_overview: { summary: "A", hq: "B" }, action_plan: [{ step: "one" }, "two"] });
    expect(r.company_overview).toBe("A - B");
    expect(r.action_plan).toEqual(["one", "two"]);
  });

  it("still rejects genuinely invalid confidence levels", () => {
    expect(PlanDraftSchema.safeParse({ confidence: { a: { level: "CERTAIN" } } }).success).toBe(false);
  });
});

describe("router, critic and comparison schemas", () => {
  it("rejects an unknown intent", () => {
    expect(RouteSchema.safeParse({ intent: "DELETE_EVERYTHING" }).success).toBe(false);
    expect(RouteSchema.parse({ intent: "NEW_COMPANY", company: "Stripe" }).goal).toBe("");
  });
  it("accepts an empty critique", () => {
    expect(CritiqueSchema.parse({ score: "88", weak_sections: [] })).toEqual({ score: 88, weak_sections: [] });
  });
  it("defaults an unrecognised comparison winner to a tie", () => {
    const r = ComparisonDraftSchema.parse({ summary: "s", recommendation: "r", dimensions: [{ name: "n", a: "x", b: "y", winner: "nobody" }] });
    expect(r.dimensions[0].winner).toBe("TIE");
  });
});

describe("JSON extraction from model output", () => {
  it("strips reasoning blocks and code fences", () => {
    expect(extractJson('<think>let me plan {"x": 0}</think>\n```json\n{"ok": true}\n```')).toEqual({ ok: true });
  });
  it("repairs trailing commas", () => {
    expect(extractJson('Sure! {"a": 1, "b": [1, 2,],}')).toEqual({ a: 1, b: [1, 2] });
  });
  it("throws when there is no JSON at all", () => {
    expect(() => extractJson("I cannot do that.")).toThrow(/parseable JSON/);
  });
  it("hides <think> text", () => {
    expect(stripThinking("<think>secret</think>Answer")).toBe("Answer");
  });
  it("unwraps a single wrapper key but leaves normal objects alone", () => {
    expect(unwrapSingleKey({ plan: { a: 1 } })).toEqual({ a: 1 });
    expect(unwrapSingleKey({ a: 1, b: 2 })).toEqual({ a: 1, b: 2 });
    expect(unwrapSingleKey({ list: [1] })).toEqual({ list: [1] });
  });
});

describe("rate-limit wait parsing", () => {
  it.each([
    ["429 ... Please try again in 6.6s.", 7100],
    ["rate limit, try again in 850ms", 1350],
    ["429 with no hint", 8000],
  ])("%s", (msg, ms) => {
    expect(rateLimitWaitMs(new Error(msg))).toBe(ms);
  });
  it("does not wait on non-rate-limit errors or on long waits", () => {
    expect(rateLimitWaitMs(new Error("500 server error"))).toBeNull();
    expect(rateLimitWaitMs(new Error("429 try again in 5m10s"))).toBeNull();
  });
});
