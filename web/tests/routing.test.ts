import { describe, expect, it } from "vitest";
import { extractCompany, looksUnidentified, mismatchedCompany, toSectionKey, toSectionKeys } from "@/lib/agent/nodes";
import { OUTREACH_KEYS, type PlanDraft } from "@/lib/schemas";

describe("rule-based company extraction (used when every model is down)", () => {
  it.each([
    ["Research Acme, I'm pitching our fraud detection API", "Acme"],
    ["Research Stripe - I'm pitching our fraud detection API", "Stripe"],
    ["Research Microsoft. I'm selling an AI-powered cybersecurity platform", "Microsoft"],
    ["research microsoft", "Microsoft"],
    ["Research Stripe", "Stripe"],
    ["Research IBM, goal: sell AI infrastructure", "IBM"],
    ["Analyze Acme Corp for me", "Acme Corp"],
    ["analyse Tata Consultancy Services", "Tata Consultancy Services"],
    ["Build an account plan for Netflix", "Netflix"],
    ["Do an account plan on Shopify we want to sell payments", "Shopify"],
    ["Profile Adobe so I can pitch DRM", "Adobe"],
    ["Please research Snowflake and I'm selling observability", "Snowflake"],
    ["Research iRobot.", "iRobot"],
  ])("%s", (input, company) => {
    expect(extractCompany(input)).toBe(company);
  });

  it.each([
    "hello there",
    "What can you do?",
    "Tell me about Acme",
    "research",
    "Research " + "word ".repeat(30),
    "thanks!",
  ])("returns null for %j", (input) => {
    expect(extractCompany(input)).toBeNull();
  });
});

describe("section name mapping", () => {
  it.each([
    ["competitors", "competitors"],
    ["Competitors", "competitors"],
    ["pain points", "pain_points"],
    ["pain_points", "pain_points"],
    ["leadership team", "key_executives"],
    ["the CFO", "key_executives"],
    ["revenue figures", "financial_snapshot"],
    ["TAM", "market_revenue"],
    ["market size", "market_revenue"],
    ["strategy", "strategic_priorities"],
    ["next steps", "action_plan"],
    ["value proposition", "value_proposition"],
    ["overview", "company_overview"],
  ])("%s -> %s", (input, key) => {
    expect(toSectionKey(input)).toBe(key);
  });

  it("returns null for anything unknown or empty", () => {
    expect(toSectionKey("")).toBeNull();
    expect(toSectionKey("the weather")).toBeNull();
  });
});
describe("detecting a company the model could not identify", () => {
  const conf = (levels: ("HIGH" | "MEDIUM" | "LOW")[]): PlanDraft["confidence"] =>
    Object.fromEntries(["company_overview", "financial_snapshot", "market_revenue", "competitors", "key_executives", "pain_points"].slice(0, levels.length).map((k, i) => [k, { level: levels[i], rationale: "" }]));

  it("flags a plan that says the company is fictional and is mostly low confidence", () => {
    expect(looksUnidentified({
      company_overview: "No reliable public information is available. The only mention refers to a fictional cartoon corporation.",
      confidence: conf(["LOW", "LOW", "LOW", "MEDIUM", "LOW", "LOW"]),
    })).toBe(true);
    expect(looksUnidentified({ warnings: ["The company could not be identified."], confidence: conf(["LOW", "LOW", "LOW", "LOW"]) })).toBe(true);
  });

  it.each([
    "The company could not be identified.",
    "Acme could not be verified as a real business.",
    "I was unable to find this company.",
    "We cannot identify the target.",
    "There is no reliable information about this firm.",
    "This appears to be a fictional company.",
  ])("recognises the admission %j", (text) => {
    expect(looksUnidentified({ warnings: [text], confidence: conf(["LOW", "LOW", "LOW", "LOW"]) })).toBe(true);
  });

  it.each([
    "Some executive details could not be verified.",
    "Revenue is estimated and may differ from filings.",
    "Market size could not be found in the sources.",
  ])("does not treat the narrow caveat %j as failure when the rest is solid", (text) => {
    expect(looksUnidentified({ warnings: [text], confidence: conf(["HIGH", "HIGH", "MEDIUM", "HIGH", "LOW", "MEDIUM"]) })).toBe(false);
  });

  it("does not flag a real company just because some sections are uncertain", () => {
    expect(looksUnidentified({ company_overview: "Datadog sells observability software.", confidence: conf(["HIGH", "HIGH", "MEDIUM", "LOW", "LOW", "MEDIUM"]) })).toBe(false);
    // A private company with low financial confidence and the usual caveat is still a valid plan.
    expect(looksUnidentified({ company_overview: "Stripe is a payments company.", warnings: ["Stripe is private; figures are estimates."], confidence: conf(["HIGH", "LOW", "LOW", "MEDIUM", "MEDIUM", "MEDIUM"]) })).toBe(false);
  });

  it("does not flag an admission when confidence is still mostly high", () => {
    expect(looksUnidentified({ company_overview: "Some detail could not be verified.", confidence: conf(["HIGH", "HIGH", "HIGH", "HIGH", "LOW"]) })).toBe(false);
  });

  it("needs enough rated sections to judge", () => {
    expect(looksUnidentified({ company_overview: "fictional", confidence: conf(["LOW", "LOW"]) })).toBe(false);
    expect(looksUnidentified({})).toBe(false);
  });
});
describe("warning when the sources describe a different company than requested", () => {
  it("warns when the requested name resolves to a differently named company", () => {
    expect(mismatchedCompany("Acme Corp", "Acme United Corporation (ticker ACU) is a publicly traded manufacturer of consumer products.")).toBe("Acme United Corporation");
  });

  // Legal names and suffixes are the same company, so warning there would just train users to ignore warnings.
  it.each([
    ["Acme Corp", "Acme Corp is a global conglomerate."],
    ["Acme", "Acme Corporation builds payment software."],
    ["Stripe", "Stripe, Inc. provides payment processing."],
    ["Meta", "Meta Platforms, Inc. operates Facebook and Instagram."],
    ["Notion", "Notion Labs, Inc. makes a connected workspace."],
    ["Block", "Block, Inc. (formerly Square) builds payment tools."],
    ["Datadog", "Datadog is an observability platform."],
    ["Stripe", "It is a financial infrastructure platform."],
    ["Stripe", "Payments company headquartered in San Francisco."],
    ["Stripe", ""],
  ])("stays quiet for %s: %j", (asked, overview) => {
    expect(mismatchedCompany(asked, overview)).toBeNull();
  });
});

describe("outreach section names", () => {
  it.each([
    ["outreach", OUTREACH_KEYS.length],
    ["the outreach section", OUTREACH_KEYS.length],
    ["outreach for this plan", OUTREACH_KEYS.length],
    ["meeting prep", OUTREACH_KEYS.length],
  ])("%s means every outreach section", (raw, n) => {
    expect(toSectionKeys(raw)).toEqual([...OUTREACH_KEYS]);
    expect(n).toBe(6);
  });

  it.each([
    ["who to contact", "contacts"],
    ["people to contact", "contacts"], // not key_executives
    ["the buying committee", "contacts"],
    ["discovery questions", "discovery_questions"],
    ["objection handling", "objections"], // not pain_points
    ["outreach email", "outreach_email"], // one section, not the whole group
    ["first email", "outreach_email"],
    ["call opener", "call_opener"],
    ["fit", "fit_assessment"],
    ["fit_score", "fit_assessment"],
    ["pain points", "pain_points"],
    ["key executives", "key_executives"],
    ["action plan", "action_plan"],
  ])("%s means %s", (raw, key) => {
    expect(toSectionKeys(raw)).toEqual([key]);
  });

  it("knows nothing about made-up sections", () => {
    expect(toSectionKeys("")).toEqual([]);
    expect(toSectionKeys("the weather")).toEqual([]);
  });
});