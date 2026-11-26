import { describe, expect, it } from "vitest";
import { CSV_COLUMNS, csvCell, neutralise, planToCsv, planToJson } from "@/lib/export/csv";
import { EMPTY_CHARTS, makePlan } from "./fixtures";

/** A small independent RFC 4180 parser, so the test does not trust the code that wrote the file. */
function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
      else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") { row.push(cell); cell = ""; }
    else if (ch === "\r" && text[i + 1] === "\n") { row.push(cell); rows.push(row); row = []; cell = ""; i++; }
    else cell += ch;
  }
  if (cell || row.length) { row.push(cell); rows.push(row); }
  return rows;
}

describe("CSV formula-injection protection", () => {
  it.each([
    "=1+1",
    "=HYPERLINK(\"http://evil.example\",\"click\")",
    "@SUM(A1:A9)",
    "+cmd|' /C calc'!A0",
    "-2+3",
    "=cmd|' /C calc'!A0",
    "\t=1+1",
    "\r=1+1",
  ])("neutralises %j", (payload) => {
    expect(neutralise(payload)).toBe(`'${payload}`);
    // After parsing the quoted cell back, the value starts with an apostrophe, never with a formula character.
    const [[cell]] = parseCsv(csvCell(payload) + "\r\n");
    expect(cell.startsWith("'")).toBe(true);
    expect(/^[=+\-@\t\r]/.test(cell)).toBe(false);
  });

  it.each(["Revenue grew 18%", "A=B in the middle", "Salesforce, Inc.", "12.5", "(parenthetical)", "", "email a@b.c"])("leaves ordinary text %j alone", (value) => {
    expect(neutralise(value)).toBe(value);
  });

  it("neutralises hostile text coming from the plan itself", () => {
    const csv = planToCsv(makePlan({ company: "=SUM(1,1)", company_overview: "@import evil", pain_points: ["+1 attack", "-dash start"], goal: '=HYPERLINK("http://x","y")' }));
    const [header, data] = parseCsv(csv.replace(/^\uFEFF/, ""));
    const get = (name: string) => data[header.indexOf(name)];
    expect(get("Company")).toBe("'=SUM(1,1)");
    expect(get("Sales goal")).toBe("'=HYPERLINK(\"http://x\",\"y\")");
    expect(get("Company overview")).toBe("'@import evil");
    // Items are joined into one cell, so only the cell's first character matters.
    expect(get("Pain points")).toBe("'+1 attack | -dash start");
  });
});

describe("CSV structure", () => {
  const csv = planToCsv(makePlan());
  const [header, data] = parseCsv(csv.replace(/^\uFEFF/, ""));

  it("starts with a UTF-8 byte order mark so Excel reads accents and symbols correctly", () => {
    expect(csv.charCodeAt(0)).toBe(0xfeff);
  });

  it("has a header and exactly one account row with matching column counts", () => {
    expect(parseCsv(csv.replace(/^\uFEFF/, ""))).toHaveLength(2);
    expect(header).toEqual([...CSV_COLUMNS]);
    expect(data).toHaveLength(header.length);
  });

  it("uses CRLF line endings", () => {
    expect(csv).toMatch(/\r\n$/);
    expect(csv.replace(/\r\n/g, "")).not.toMatch(/\r|\n(?![^"]*"(?:[^"]*"[^"]*")*[^"]*$)/); // no bare newlines outside quoted cells
  });

  it("maps fields into the right columns", () => {
    const get = (name: string) => data[header.indexOf(name)];
    expect(get("Company")).toBe("Acme");
    expect(get("Publicly traded")).toBe("No");
    expect(get("Competitors")).toBe("Rival One: Cheaper, fewer features | Rival Two: Stronger in Europe | Rival Three: Focus on SMB");
    expect(get("Key executives")).toBe("Jane Doe (CEO) - Final decision maker");
    expect(get("Action plan")).toBe("Meet the VP of Risk in Q1 | Run a 14-day shadow POC | Present ROI to the CFO");
    expect(get("Data confidence")).toBe("1 high, 2 medium, 0 low");
    expect(get("Sources")).toBe("[1] Acme overview - https://acme.example/about | [2] Acme raises - https://news.example/acme");
    expect(get("Plan version")).toBe("1");
  });

  it("round-trips awkward text: commas, quotes, newlines, unicode", () => {
    const awkward = 'He said "growth, fast"\nsecond line \u20b9100 \u201csmart quotes\u201d \u65e5\u672c';
    const [h, d] = parseCsv(planToCsv(makePlan({ company_overview: awkward })).replace(/^\uFEFF/, ""));
    expect(d[h.indexOf("Company overview")]).toBe(awkward);
  });

  it("flattens the multi-line verified financial snapshot into one line", () => {
    const [h, d] = parseCsv(planToCsv(makePlan({ financial_snapshot: "Revenue: $1B\nProse line two" })).replace(/^\uFEFF/, ""));
    expect(d[h.indexOf("Financial snapshot")]).toBe("Revenue: $1B Prose line two");
  });

  it("copes with a nearly empty plan", () => {
    const sparse = makePlan({ company_overview: "", competitors: [], key_executives: [], sources: [], warnings: [], confidence: {}, ticker: null });
    const [h, d] = parseCsv(planToCsv(sparse).replace(/^\uFEFF/, ""));
    expect(d).toHaveLength(h.length);
    expect(d[h.indexOf("Competitors")]).toBe("");
    expect(d[h.indexOf("Data confidence")]).toBe("0 high, 0 medium, 0 low");
  });
});

describe("JSON export", () => {
  it("contains the full plan and chart data with a schema version", () => {
    const out = JSON.parse(planToJson(makePlan(), EMPTY_CHARTS));
    expect(out.schemaVersion).toBe(1);
    expect(out.plan.company).toBe("Acme");
    expect(out.plan.sources).toHaveLength(2);
    expect(out.charts.confidence.counts.MEDIUM).toBe(2);
    expect(Date.parse(out.exportedAt)).not.toBeNaN();
  });
});
