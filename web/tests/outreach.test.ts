/** The outreach layer outside the agent: how it is copied, exported and compared between versions. */
import { describe, expect, it } from "vitest";
import { fitWord } from "@/components/fit";
import { forSending } from "@/components/OutreachView";
import { stripSignature } from "@/lib/agent/nodes";
import { diffPlans } from "@/lib/diff";
import { profileLabel } from "@/lib/profile-text";
import { SellerProfileSchema } from "@/lib/profile";
import { CSV_COLUMNS, planToCsv } from "@/lib/export/csv";
import { planToMarkdown } from "@/lib/export/markdown";
import { planToPdf } from "@/lib/export/pdf";
import { planToPptx } from "@/lib/export/pptx";
import { EMPTY_CHARTS, makePlan } from "./fixtures";

const withOutreach = (over: Record<string, unknown> = {}) =>
  makePlan({
    fit_assessment: "Strong fit: Acme is expanding cross-border [2].",
    fit_score: 8,
    contacts: ["VP of Risk - owns chargeback losses [2]", "Jane Doe, CEO - final decision maker"],
    discovery_questions: ["How are chargebacks trending?", "Who reviews flagged payments?", "What would make you switch?"],
    outreach_email: "Subject: Chargebacks at Acme\n\nHi [First name], I saw Acme raised a Series D [2]. Worth a call?",
    call_opener: "I saw Acme raised a Series D [2], so I wanted to ask about chargebacks.",
    objections: ["We already use Riskified - ask what it misses on cross-border orders"],
    tailoredTo: "Sift: A fraud detection API",
    ...over,
  });

describe("copying outreach to send it", () => {
  it("removes source numbers but keeps the [First name] placeholder and the line breaks", () => {
    const plan = withOutreach();
    expect(forSending(plan.outreach_email!)).toBe("Subject: Chargebacks at Acme\n\nHi [First name], I saw Acme raised a Series D. Worth a call?");
    expect(forSending("Revenue grew 20% [1][3] last year [12].")).toBe("Revenue grew 20% last year.");
  });

  it("keeps bracketed text that is not a source number", () => {
    expect(forSending("Ask about [Q3] plans and the 2026 [budget]")).toBe("Ask about [Q3] plans and the 2026 [budget]");
  });

  it("names the fit from the score", () => {
    expect([10, 7, 6, 4, 3, 0].map(fitWord)).toEqual(["Strong fit", "Strong fit", "Possible fit", "Possible fit", "Weak fit", "Weak fit"]);
  });
});

describe("exports include the outreach", () => {
  it("adds outreach columns to the CSV, with the values in the same positions", () => {
    const csv = planToCsv(withOutreach());
    const [header] = csv.replace(/^\uFEFF/, "").split("\r\n");
    for (const col of ["Fit score", "Fit", "Who to contact", "Discovery questions", "First email", "Call opener", "Objections"]) expect(header).toContain(col);
    expect(CSV_COLUMNS.indexOf("Fit score")).toBeGreaterThan(CSV_COLUMNS.indexOf("Action plan"));
    expect(csv).toContain("8/10");
    expect(csv).toContain("We already use Riskified");
  });

  it("leaves the outreach columns empty for a plan made before outreach existed", () => {
    const csv = planToCsv(makePlan());
    expect(csv).not.toContain("/10");
  });

  it("writes outreach sections into Markdown after the plan", () => {
    const md = planToMarkdown(withOutreach());
    expect(md.indexOf("## Who to contact")).toBeGreaterThan(md.indexOf("## Action plan"));
    expect(md).toContain("## First email");
    expect(md).toContain("- How are chargebacks trending?");
  });

  it("still builds a PDF and slides with outreach in them", async () => {
    const pdf = await planToPdf(withOutreach(), EMPTY_CHARTS);
    expect(new TextDecoder().decode(pdf.slice(0, 5))).toBe("%PDF-");
    const pptx = await planToPptx(withOutreach(), EMPTY_CHARTS);
    expect([...pptx.slice(0, 2)]).toEqual([0x50, 0x4b]);
    expect(pptx.byteLength).toBeGreaterThan((await planToPptx(makePlan(), EMPTY_CHARTS)).byteLength); // the extra slide
  });
});

describe("what changed in the outreach", () => {
  it("compares contacts item by item, like the other lists", () => {
    const before = withOutreach();
    const after = withOutreach({ version: 2, contacts: ["VP of Risk - owns chargeback losses [2]", "Head of Payments - runs the checkout"] });
    const diff = diffPlans({ plan: before }, { plan: after });
    const contacts = diff.sections.find((s) => s.key === "contacts")!;
    expect(contacts.title).toBe("Who to contact");
    expect(contacts.added).toEqual(["Head of Payments - runs the checkout"]);
    expect(contacts.removed).toEqual(["Jane Doe, CEO - final decision maker"]);
  });
});

describe("cleaning what the model writes", () => {
  it("drops a sign-off and signature placeholder the model added", () => {
    expect(stripSignature("Subject: Hi\n\nHi [First name], worth a call?\n\nBest,\n[Your Name]")).toBe("Subject: Hi\n\nHi [First name], worth a call?");
    expect(stripSignature("Hi [First name], worth a call?\nThanks!\n[Your name], [Your title]\n")).toBe("Hi [First name], worth a call?");
  });

  it("leaves an email without a signature, and one that only mentions thanks mid-text, alone", () => {
    expect(stripSignature("Hi [First name], worth a call?")).toBe("Hi [First name], worth a call?");
    expect(stripSignature("Hi [First name],\nThanks for the reply last week.\nWorth a call?")).toBe("Hi [First name],\nThanks for the reply last week.\nWorth a call?");
  });

  it("shortens a long product label at a word, not mid-word", () => {
    const label = profileLabel(SellerProfileSchema.parse({ company: "Sift", product: "A fraud detection API that scores every online payment and account signup in real time." }));
    expect(label).toBe("Sift: A fraud detection API that scores every online payment and account signup in…");
  });
});