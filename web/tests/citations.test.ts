import { describe, expect, it } from "vitest";
import { extractIds, normalizeCitations, splitCitations } from "@/lib/agent/citations";

const valid = (...ids: number[]) => (n: number) => (ids.includes(n) ? n : null);
const norm = (text: string, ...ids: number[]) => normalizeCitations(text, valid(...ids));

describe("normalising the many citation styles models use", () => {
  it.each([
    ["Revenue grew 18% [1].", "Revenue grew 18% [1]."],
    ["Revenue grew 18%【2】.", "Revenue grew 18%[2]."],
    ["Revenue grew 18% (source 3).", "Revenue grew 18% [3]."],
    ["Revenue grew 18% (Source 3).", "Revenue grew 18% [3]."],
    ["Revenue grew 18% [S4].", "Revenue grew 18% [4]."],
    ["Revenue grew 18% [Source 5].", "Revenue grew 18% [5]."],
    ["Revenue grew 18% (src 1).", "Revenue grew 18% [1]."],
    ["It grew [1, 3].", "It grew [1][3]."],
    ["It grew [1; 3].", "It grew [1][3]."],
    ["It grew (sources 1, 3 and 5).", "It grew [1][3][5]."],
    ["It grew (source 1 and 3).", "It grew [1][3]."],
    ["It grew (source 1; source 3).", "It grew [1][3]."],
    ["It grew [S1, S2].", "It grew [1][2]."],
    ["It grew [1-3].", "It grew [1][2][3]."],
    ["It grew [1\u20133].", "It grew [1][2][3]."],
    ["It grew [3][1].", "It grew [3][1]."], // separate markers are kept as written; only ids inside one group are sorted
    ["It grew [2, 2, 2].", "It grew [2]."],
  ])("%s", (input, expected) => {
    expect(norm(input, 1, 2, 3, 4, 5)).toBe(expected);
  });
});

describe("dropping citations that do not point at a real source", () => {
  it("removes ids with no matching source and tidies the spacing", () => {
    expect(norm("Revenue grew (source 9).", 1, 2)).toBe("Revenue grew.");
    expect(norm("Revenue grew [7] and margins rose [1].", 1)).toBe("Revenue grew and margins rose [1].");
  });
  it("keeps the valid ids of a mixed group", () => {
    expect(norm("It grew [1, 8].", 1)).toBe("It grew [1].");
  });
});

describe("leaving non-citations alone", () => {
  it.each([
    "The company was founded in [2019] by two engineers.",
    "Market size is [estimated] at $2.5T.",
    "See the (2026) plan and the (1) option.",
    "Revenue [in billions] rose.",
    "Headcount reached [1,200] people.",
    "A [markdown link](https://example.com/x) stays intact.",
    "Costs (source of truth) matter.",
    "Grew from 1 to 3 in (Q1 2026).",
    "[1](https://example.com)",
  ])("%s", (input) => {
    expect(norm(input, 1, 2, 3)).toBe(input);
  });

  it("does not treat a year or a count as a source number", () => {
    expect(norm("Founded [1999].", 1, 99)).toBe("Founded [1999].");
  });
});

describe("remapping ids", () => {
  it("maps evidence numbers to final source ids (section updates renumber sources)", () => {
    // Model saw new evidence 1 and 2; they became sources 4 and 7 in the merged plan.
    const map = (n: number) => ({ 1: 4, 2: 7 })[n as 1 | 2] ?? null;
    expect(normalizeCitations("New rival [1] and funding (source 2); stale [3].", map)).toBe("New rival [4] and funding [7]; stale.");
  });
});

describe("helpers", () => {
  it("extracts ids from normalised text", () => {
    expect(extractIds("A [3] b [1][3] c [12]")).toEqual([1, 3, 12]);
    expect(extractIds("")).toEqual([]);
  });
  it("splits text into plain parts and citations in order", () => {
    expect(splitCitations("Grew [1][2] fast.")).toEqual([{ text: "Grew " }, { id: 1 }, { id: 2 }, { text: " fast." }]);
    expect(splitCitations("no citations")).toEqual([{ text: "no citations" }]);
    expect(splitCitations("[4]")).toEqual([{ id: 4 }]);
  });
  it("is safe on empty input", () => {
    expect(normalizeCitations("", () => 1)).toBe("");
  });
});
