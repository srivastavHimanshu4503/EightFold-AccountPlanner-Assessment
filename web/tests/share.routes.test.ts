/** Share links: the owner's API, and what an anonymous reader of a link can get. The page itself is covered end to end. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { DELETE, GET, POST } from "@/app/api/plans/[id]/share/route";
import { GET as sharedPdf } from "@/app/s/[token]/pdf/route";
import { GET as exportPlan } from "@/app/api/export/[id]/route";
import { GET as listPlans } from "@/app/api/plans/route";
import { planStore, savePlan } from "@/lib/db";
import { isSharePath, isShareToken } from "@/lib/share";
import { EMPTY_CHARTS, makePlan } from "./fixtures";
import { browser, type Browser } from "./browser";

beforeEach(() => {
  (globalThis as unknown as { __rate?: Map<string, number[]> }).__rate?.clear();
});
afterEach(() => vi.unstubAllEnvs());

let n = 0;
/** A browser that owns one saved plan. The anonymous reader of a link is a bare request with no cookies (pdfFor). */
async function owner(): Promise<{ b: Browser; id: string }> {
  const b = browser();
  await b.call(listPlans, "/api/plans"); // becomes a guest, with an owner id
  const ownerId = (b.cookie("ap_uid") ?? "").split(".")[0];
  const id = `70000000-0000-4000-8000-${String(++n).padStart(12, "0")}`;
  await savePlan(makePlan({ id, company: "Shared Co" }), EMPTY_CHARTS, ownerId, "sess");
  return { b, id };
}
const make = (b: Browser, id: string) => b.call(POST, `/api/plans/${id}/share`, { method: "POST", id, body: {} });
const read = (b: Browser, id: string) => b.call(GET, `/api/plans/${id}/share`, { id });
const end = (b: Browser, id: string) => b.call(DELETE, `/api/plans/${id}/share`, { method: "DELETE", id });
const tokenOf = (path: string) => path.split("/").pop()!;

async function pdfFor(token: string) {
  const res = await sharedPdf(new Request(`http://localhost/s/${token}/pdf`), { params: Promise.resolve({ token }) } as never);
  return { status: res.status, headers: res.headers, bytes: new Uint8Array(await res.arrayBuffer()) };
}

describe("making and ending a link", () => {
  it("starts with none, makes one with a 256-bit token, and reports it back", async () => {
    const { b, id } = await owner();
    expect((await read(b, id)).body).toEqual({ share: null, enabled: true });
    const r = await make(b, id);
    expect(r.status).toBe(201);
    const { path, createdAt, expiresAt } = r.body!.share;
    expect(isSharePath(path)).toBe(true);
    expect(isShareToken(tokenOf(path))).toBe(true);
    expect(Date.parse(expiresAt) - Date.parse(createdAt)).toBe(30 * 86_400_000);
    expect((await read(b, id)).body!.share.path).toBe(path);
  });

  it("gives every link a different token, and a new one ends the old one", async () => {
    const { b, id } = await owner();
    const first = tokenOf((await make(b, id)).body!.share.path);
    const second = tokenOf((await make(b, id)).body!.share.path);
    expect(second).not.toBe(first);
    expect((await pdfFor(first)).status).toBe(404);
    expect((await pdfFor(second)).status).toBe(200);
  });

  it("ends a link at once", async () => {
    const { b, id } = await owner();
    const token = tokenOf((await make(b, id)).body!.share.path);
    expect((await end(b, id)).status).toBe(200);
    expect((await read(b, id)).body!.share).toBeNull();
    expect((await pdfFor(token)).status).toBe(404);
  });

  it("answers 404 for someone else's plan, and never shows or ends their link", async () => {
    const alice = await owner();
    const token = tokenOf((await make(alice.b, alice.id)).body!.share.path);
    const mallory = browser();
    expect((await read(mallory, alice.id)).status).toBe(404);
    expect((await make(mallory, alice.id)).status).toBe(404);
    await end(mallory, alice.id);
    expect((await pdfFor(token)).status).toBe(200); // still working
  });

  it("refuses a cross-site request", async () => {
    const { b, id } = await owner();
    expect((await b.call(POST, `/api/plans/${id}/share`, { method: "POST", id, body: {}, origin: "https://evil.example" })).status).toBe(403);
    expect((await read(b, id)).body!.share).toBeNull();
  });

  it("rejects an id that is not a plan id", async () => {
    const { b } = await owner();
    expect((await make(b, "not-a-uuid")).status).toBe(400);
  });
});

describe("ALLOW_SHARING=false", () => {
  it("refuses new links, hides existing ones, and stops existing links opening", async () => {
    const { b, id } = await owner();
    const token = tokenOf((await make(b, id)).body!.share.path);
    vi.stubEnv("ALLOW_SHARING", "false");
    expect((await make(b, id)).status).toBe(403);
    expect((await read(b, id)).body).toEqual({ share: null, enabled: false });
    expect((await pdfFor(token)).status).toBe(404);
    vi.unstubAllEnvs();
    expect((await pdfFor(token)).status).toBe(200); // switched back on, the link works again until it expires
  });
});

describe("what a link opens", () => {
  it("gives anyone with the link the one-page brief as a PDF, marked not to be cached or indexed", async () => {
    const { b, id } = await owner();
    const token = tokenOf((await make(b, id)).body!.share.path);
    const r = await pdfFor(token);
    expect(r.status).toBe(200);
    expect(new TextDecoder().decode(r.bytes.slice(0, 5))).toBe("%PDF-");
    expect(r.headers.get("content-disposition")).toMatch(/Shared_Co_Meeting_Brief\.pdf/);
    expect(r.headers.get("cache-control")).toBe("private, no-store");
    expect(r.headers.get("x-robots-tag")).toBe("noindex");
    expect(r.headers.get("referrer-policy")).toBe("no-referrer");
  });

  it.each(["A".repeat(43), "short", "' OR '1'='1", "A".repeat(44)])("answers 404 for a token that does not open anything: %s", async (token) => {
    expect((await pdfFor(token)).status).toBe(404);
  });

  it("stops working when the plan is deleted", async () => {
    const { b, id } = await owner();
    const token = tokenOf((await make(b, id)).body!.share.path);
    const ownerId = (b.cookie("ap_uid") ?? "").split(".")[0];
    await (await planStore()).deletePlan(id, ownerId);
    expect((await pdfFor(token)).status).toBe(404);
  });
});

describe("the brief export for the owner", () => {
  it("downloads as its own PDF file, next to the full report", async () => {
    const { b, id } = await owner();
    const res = await b.call(exportPlan, `/api/export/${id}?format=brief`, { id });
    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toBe("application/pdf");
    expect(res.headers.get("content-disposition")).toBe('attachment; filename="Shared_Co_Meeting_Brief.pdf"');
  });
});
