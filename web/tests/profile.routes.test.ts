/** The seller profile API: validation, ownership, and carrying a guest's profile into a new account. */
import { beforeEach, describe, expect, it } from "vitest";
import { DELETE, GET, PUT } from "@/app/api/profile/route";
import { POST as logout } from "@/app/api/auth/logout/route";
import { POST as register } from "@/app/api/auth/register/route";
import { PROFILE_LIMITS, profileForPrompt, profileLabel, SellerProfileSchema } from "@/lib/profile";
import { STRONG, browser, freshEmail, type Browser } from "./browser";

beforeEach(() => {
  (globalThis as unknown as { __rate?: Map<string, number[]> }).__rate?.clear();
});

const SIFT = {
  company: "Sift",
  product: "A fraud detection API that scores every payment in real time.",
  idealCustomer: "Online marketplaces with more than $100M GMV",
  problems: ["Chargebacks", "Account takeover"],
  differentiators: ["Real-time scoring under 100 ms"],
  competitors: ["Riskified", "Forter"],
  proof: ["Cut chargebacks 40% at a travel marketplace"],
};

const put = (b: Browser, body: unknown) => b.call(PUT, "/api/profile", { method: "PUT", body });
const get = (b: Browser) => b.call(GET, "/api/profile");

describe("saving and reading a profile", () => {
  it("starts empty, saves, and reads back what was saved", async () => {
    const b = browser();
    expect((await get(b)).body).toEqual({ profile: null, updatedAt: null });
    const r = await put(b, SIFT);
    expect(r.status, JSON.stringify(r.body)).toBe(200);
    expect(r.body!.profile).toEqual(SIFT);
    const back = await get(b);
    expect(back.body!.profile).toEqual(SIFT);
    expect(back.body!.updatedAt).toMatch(/^\d{4}-\d\d-\d\dT/);
  });

  it("needs only the product; everything else defaults to empty", async () => {
    const b = browser();
    const r = await put(b, { product: "Payroll software for restaurants" });
    expect(r.status).toBe(200);
    expect(r.body!.profile).toEqual({ company: "", product: "Payroll software for restaurants", idealCustomer: "", problems: [], differentiators: [], competitors: [], proof: [] });
  });

  it("trims text, drops empty and duplicate list items", async () => {
    const r = await put(browser(), { product: "  Payroll software for restaurants  ", competitors: ["Gusto", "", " Gusto ", "Toast"] });
    expect(r.body!.profile.product).toBe("Payroll software for restaurants");
    expect(r.body!.profile.competitors).toEqual(["Gusto", "Toast"]);
  });

  it.each([
    ["no product", { company: "X" }, "product"],
    ["a product that is too short", { product: "API" }, "product"],
    ["a product that is too long", { product: "x".repeat(PROFILE_LIMITS.product + 1) }, "product"],
    ["too many competitors", { product: SIFT.product, competitors: Array.from({ length: 9 }, (_, i) => `Vendor ${i}`) }, "competitors"],
    ["a list item that is too long", { product: SIFT.product, problems: ["x".repeat(201)] }, "problems.0"],
    ["a list that is not a list", { product: SIFT.product, problems: "Chargebacks" }, "problems"],
  ])("rejects %s and says which field", async (_name, body, field) => {
    const b = browser();
    const r = await put(b, body);
    expect(r.status).toBe(400);
    expect(r.body!.field).toBe(field);
    expect((await get(b)).body!.profile).toBeNull(); // nothing was saved
  });

  it("rejects malformed JSON", async () => {
    expect((await browser().call(PUT, "/api/profile", { method: "PUT", raw: "{not json" })).status).toBe(400);
  });

  it("ignores fields it does not know", async () => {
    const r = await put(browser(), { ...SIFT, ownerId: "someone-else", admin: true });
    expect(r.status).toBe(200);
    expect(Object.keys(r.body!.profile).sort()).toEqual(Object.keys(SIFT).sort());
  });

  it("deletes the profile", async () => {
    const b = browser();
    await put(b, SIFT);
    expect((await b.call(DELETE, "/api/profile", { method: "DELETE" })).status).toBe(200);
    expect((await get(b)).body!.profile).toBeNull();
  });

  it("blocks a cross-site save", async () => {
    const b = browser();
    const r = await b.call(PUT, "/api/profile", { method: "PUT", body: SIFT, origin: "https://evil.example" });
    expect(r.status).toBe(403);
    expect((await get(b)).body!.profile).toBeNull();
  });
});

describe("whose profile it is", () => {
  it("keeps every browser's profile to itself", async () => {
    const alice = browser();
    const bob = browser();
    await put(alice, SIFT);
    expect((await get(bob)).body!.profile).toBeNull();
    await bob.call(DELETE, "/api/profile", { method: "DELETE" });
    expect((await get(alice)).body!.profile).toEqual(SIFT);
  });

  it("carries a guest's profile into the account they create, and not into a signed-out browser", async () => {
    const b = browser();
    await put(b, SIFT);
    const reg = await b.call(register, "/api/auth/register", { body: { email: freshEmail(), password: STRONG } });
    expect(reg.status).toBe(201);
    expect((await get(b)).body!.profile).toEqual(SIFT);

    await b.call(logout, "/api/auth/logout", { body: {} });
    expect((await get(b)).body!.profile).toBeNull(); // a fresh guest, not the account
  });
});

describe("profile helpers", () => {
  it("labels a profile by company and the first sentence of the product", () => {
    const p = SellerProfileSchema.parse(SIFT);
    expect(profileLabel(p)).toBe("Sift: A fraud detection API that scores every payment in real time");
    expect(profileLabel(SellerProfileSchema.parse({ product: "Payroll for restaurants. Also tips." }))).toBe("Payroll for restaurants");
  });

  it("writes only the fields that are set into the prompt", () => {
    const text = profileForPrompt(SellerProfileSchema.parse({ product: "Payroll for restaurants", competitors: ["Gusto"] }));
    expect(text).toBe("What they sell: Payroll for restaurants\nCompeting vendors: Gusto");
  });
});
