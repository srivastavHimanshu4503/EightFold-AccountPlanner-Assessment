import { describe, expect, it } from "vitest";
import { diffOf, leader, showMetric, type Metric } from "@/lib/compare";

const m = (a: number | undefined, b: number | undefined, unit?: string): Metric => ({ label: "x", a, b, unit });

describe("diffOf: how far company A is from company B", () => {
  it("is a relative difference for money", () => {
    expect(diffOf(m(91.5, 49.4, "$B"))).toEqual({ text: "+85.2%", sign: 1 });
    expect(diffOf(m(5.1, 34.3, "$B"))).toEqual({ text: "-85.1%", sign: -1 });
    expect(diffOf(m(10, 10, "$B"))).toEqual({ text: "0%", sign: 0 });
  });

  it("is a difference in percentage points for percentages, never a percentage of a percentage", () => {
    expect(diffOf(m(25, 2, "%"))).toEqual({ text: "+23 pp", sign: 1 });
    expect(diffOf(m(38.2, 40.5, "%"))).toEqual({ text: "-2.3 pp", sign: -1 });
    expect(diffOf(m(12, 10, "%"))?.text).toBe("+2 pp"); // not "+20%"
  });

  it("rounds without floating-point noise", () => {
    expect(diffOf(m(0.3, 0.1, "%"))?.text).toBe("+0.2 pp");
    expect(diffOf(m(1.1, 1, "$B"))?.text).toBe("+10%");
  });

  it("is null when either side is missing, and when a relative difference would divide by zero", () => {
    expect(diffOf(m(undefined, 5, "$B"))).toBeNull();
    expect(diffOf(m(5, undefined, "%"))).toBeNull();
    expect(diffOf(m(5, 0, "$B"))).toBeNull();
    expect(diffOf(m(5, 0, "%"))).toEqual({ text: "+5 pp", sign: 1 }); // points are fine against zero
  });

  it("measures against the size of B, so a negative base does not flip the sign", () => {
    expect(diffOf(m(-5, -10, "$B"))).toEqual({ text: "+50%", sign: 1 });
  });
});

describe("leader: who holds the Edge", () => {
  it("is the higher side", () => {
    expect(leader(m(2, 1))).toBe("A");
    expect(leader(m(1, 2))).toBe("B");
  });
  it("is nobody on a tie or when a side has no figure", () => {
    expect(leader(m(3, 3))).toBeNull();
    expect(leader(m(undefined, 3))).toBeNull();
    expect(leader(m(3, undefined))).toBeNull();
  });
  it("handles zero and negatives", () => {
    expect(leader(m(0, -1))).toBe("A");
    expect(leader(m(0, 0))).toBeNull();
  });
});

describe("showMetric", () => {
  it("puts the unit where it belongs", () => {
    expect(showMetric(91.5, "$B")).toBe("$91.5B");
    expect(showMetric(25, "%")).toBe("25%");
    expect(showMetric(12, "k")).toBe("12 k");
    expect(showMetric(12)).toBe("12");
  });
  it("says n/a rather than printing undefined", () => {
    expect(showMetric(undefined, "$B")).toBe("n/a");
  });
});
