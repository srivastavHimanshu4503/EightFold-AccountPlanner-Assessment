import { describe, expect, it } from "vitest";
import { bestListing, corroborateFinancials, evidenceFrom, extraWords } from "@/lib/tools/listing";
import type { FinancialData } from "@/lib/schemas";

describe("extraWords: what a listing's name adds to the company name", () => {
  it.each([
    ["Apple", "Apple Inc.", []],
    ["Microsoft", "Microsoft Corporation", []],
    ["Nestle", "Nestle S.A.", []], // the S and A are not words
    ["Alphabet", "Alphabet Inc. Class A", ["class"]],
    ["Meta", "Meta Platforms, Inc.", ["platforms"]],
    ["Disney", "The Walt Disney Company", ["walt"]],
    ["Ford", "Ford Motor Company", ["motor"]],
    ["Notion", "Notion Vtec Berhad", ["vtec", "berhad"]],
    ["Apple", "Apple Hospitality REIT, Inc.", ["hospitality", "reit"]],
    ["Walt Disney", "The Walt Disney Company", []],
    ["3M", "3M Company", []],
  ])("%s vs %s", (query, listing, expected) => {
    expect(extraWords(query, listing)).toEqual(expected);
  });

  it("is null when the listing does not contain every word of the company name", () => {
    expect(extraWords("Stripe", "Notion Vtec Berhad")).toBeNull();
    expect(extraWords("Notion Labs", "Notion Vtec Berhad")).toBeNull();
    expect(extraWords("", "Apple Inc.")).toBeNull();
    expect(extraWords("Inc", "Apple Inc.")).toBeNull(); // only corporate-form words: nothing to match on
  });

  it("ignores case and punctuation, and does not match part of a word", () => {
    expect(extraWords("APPLE", "apple, inc.")).toEqual([]);
    expect(extraWords("App", "Apple Inc.")).toBeNull();
  });
});

describe("bestListing", () => {
  const L = (symbol: string, name: string) => ({ symbol, name });

  it("takes the closest name, not the first one the search returned", () => {
    const got = bestListing("Apple", [L("APLE", "Apple Hospitality REIT, Inc."), L("AAPL", "Apple Inc."), L("APLY", "Apple Rush Co")]);
    expect(got).toMatchObject({ symbol: "AAPL", extras: [] });
  });

  it("keeps the search engine's order between equally good matches", () => {
    expect(bestListing("Acme", [L("A1", "Acme Corp"), L("A2", "Acme Inc.")])?.symbol).toBe("A1");
  });

  it("reports the extras of the best match when there is no clean one", () => {
    expect(bestListing("Notion", [L("0083.KL", "Notion Vtec Berhad")])).toEqual({ symbol: "0083.KL", name: "Notion Vtec Berhad", extras: ["vtec", "berhad"] });
  });

  it("drops listings with more extras than allowed, and returns null when nothing fits", () => {
    expect(bestListing("Notion", [L("0083.KL", "Notion Vtec Berhad")], 1)).toBeNull();
    expect(bestListing("Meta", [L("META", "Meta Platforms, Inc.")], 1)?.symbol).toBe("META");
    expect(bestListing("Stripe", [L("X", "Other Co")])).toBeNull();
    expect(bestListing("Stripe", [])).toBeNull();
  });
});

describe("corroborateFinancials: does the research back up the listing?", () => {
  const fin = (over: Partial<FinancialData> = {}): FinancialData => ({
    isPublic: true,
    ticker: "0083.KL",
    name: "Notion Vtec Berhad",
    matchExtras: ["vtec", "berhad"],
    website: "https://www.notion.com.my",
    marketCap: 2.8e8,
    history: [],
    annual: [{ year: "2025", revenue: 4.5e8 }],
    ...over,
  });
  const saas = evidenceFrom([
    { title: "Notion: your connected workspace", snippet: "Notes, docs and wikis for teams.", url: "https://www.notion.com/product", text: "Notion is a workspace used by millions of teams." },
    { title: "Notion raises funding", url: "https://techcrunch.com/notion-funding" },
  ]);

  it("rejects a namesake: its distinguishing words never appear in the research", () => {
    const r = corroborateFinancials(fin(), saas);
    expect(r.fin).toEqual({ isPublic: false, history: [], annual: [] });
    expect(r.rejected).toEqual({ ticker: "0083.KL", name: "Notion Vtec Berhad", missing: ["vtec", "berhad"] });
  });

  it("keeps the listing when the research uses its full name", () => {
    const e = evidenceFrom([{ title: "Notion Vtec Berhad reports quarterly results", text: "The Bursa Malaysia listed company Notion VTEC Berhad said revenue rose." }]);
    const r = corroborateFinancials(fin(), e);
    expect(r.rejected).toBeUndefined();
    expect(r.fin).toMatchObject({ isPublic: true, ticker: "0083.KL", matchExtras: [] });
  });

  it("needs every extra word, not just one", () => {
    const e = evidenceFrom([{ text: "Notion Berhad is mentioned here but the electronics maker is not." }]);
    expect(corroborateFinancials(fin(), e).rejected?.missing).toEqual(["vtec"]);
  });

  it("does not count a word that only appears inside another word", () => {
    const e = evidenceFrom([{ text: "Notion's vtecnology and berhadness are not the words." }]);
    expect(corroborateFinancials(fin(), e).rejected).toBeDefined();
  });

  it("keeps the listing when its own website is one of the pages the research found", () => {
    const meta = fin({ ticker: "META", name: "Meta Platforms, Inc.", matchExtras: ["platforms"], website: "https://investor.atmeta.com" });
    const e = evidenceFrom([{ title: "Meta Q3 results", text: "Meta reported revenue growth.", url: "https://www.atmeta.com/results" }]);
    expect(corroborateFinancials(meta, e).fin).toMatchObject({ isPublic: true, ticker: "META", matchExtras: [] });
  });

  it("does not let an unrelated website rescue a namesake", () => {
    const e = evidenceFrom([{ text: "A workspace app.", url: "https://www.notion.com/product" }]); // notion.com is not notion.com.my
    expect(corroborateFinancials(fin(), e).rejected).toBeDefined();
  });

  it("leaves a clean match, private companies and missing data alone", () => {
    const clean = fin({ ticker: "AAPL", name: "Apple Inc.", matchExtras: [] });
    expect(corroborateFinancials(clean, saas)).toEqual({ fin: clean });
    const noInfo = fin({ matchExtras: undefined });
    expect(corroborateFinancials(noInfo, saas)).toEqual({ fin: noInfo });
    const priv: FinancialData = { isPublic: false, history: [], annual: [] };
    expect(corroborateFinancials(priv, saas)).toEqual({ fin: priv });
    expect(corroborateFinancials(null, saas)).toEqual({ fin: null });
    expect(corroborateFinancials(undefined, saas)).toEqual({ fin: null });
  });

  it("copes with an empty evidence set", () => {
    expect(corroborateFinancials(fin(), evidenceFrom([])).rejected).toBeDefined();
  });
});
