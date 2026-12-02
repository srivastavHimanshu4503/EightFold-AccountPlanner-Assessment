/** Email: the settings rules, sending over real SMTP, the alert's content, and the Account page's test endpoint. */
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from "vitest";
import { GET as emailStatus, POST as sendTest } from "@/app/api/account/email/route";
import { POST as register } from "@/app/api/auth/register/route";
import { alertEmail, planLink } from "@/lib/alerts";
import type { PlanDiff } from "@/lib/diff";
import { appUrl, readMailConfig, sendMail } from "@/lib/mail";
import { makePlan } from "./fixtures";
import { STRONG, browser, freshEmail } from "./browser";
import { SMTP_PASS, startInbox, type Inbox } from "./smtp";

let inbox: Inbox;
beforeAll(async () => {
  inbox = await startInbox();
});
afterAll(() => inbox.close());
beforeEach(() => {
  inbox.messages.length = 0;
  (globalThis as unknown as { __rate?: Map<string, number[]> }).__rate?.clear();
});
afterEach(() => vi.unstubAllEnvs());

const brevo = { SMTP_HOST: "smtp-relay.brevo.com", SMTP_USER: "u@x.com", SMTP_PASS: "key", MAIL_FROM: "Account Planner <alerts@example.com>" };

describe("mail settings", () => {
  it("are off until a host and a sender are set", () => {
    expect(readMailConfig({})).toEqual({ ok: false, problem: expect.stringMatching(/not set up/) });
    expect(readMailConfig({ SMTP_HOST: "smtp.example.com" })).toMatchObject({ ok: false, problem: expect.stringMatching(/MAIL_FROM/) });
  });

  it("use STARTTLS on 587 by default and make encryption mandatory for a remote host", () => {
    expect(readMailConfig(brevo)).toEqual({ ok: true, config: { host: "smtp-relay.brevo.com", port: 587, secure: false, requireTLS: true, user: "u@x.com", pass: "key", from: brevo.MAIL_FROM } });
  });

  it("use TLS from the start on 465", () => {
    expect(readMailConfig({ ...brevo, SMTP_PORT: "465" })).toMatchObject({ ok: true, config: { port: 465, secure: true, requireTLS: false } });
  });

  it("allow an unencrypted connection only to this machine (a local mail catcher)", () => {
    for (const host of ["localhost", "127.0.0.1", "::1"]) expect(readMailConfig({ ...brevo, SMTP_HOST: host })).toMatchObject({ ok: true, config: { requireTLS: false } });
    expect(readMailConfig({ ...brevo, SMTP_HOST: "localhost.evil.com" })).toMatchObject({ ok: true, config: { requireTLS: true } });
  });

  it.each([
    ["a sender with a line break (header injection)", { ...brevo, MAIL_FROM: "a@b.com\r\nBcc: victim@x.com" }, /MAIL_FROM/],
    ["a sender that is not an address", { ...brevo, MAIL_FROM: "alerts" }, /MAIL_FROM/],
    ["a bad port", { ...brevo, SMTP_PORT: "99999" }, /SMTP_PORT/],
    ["a login without a password", { ...brevo, SMTP_PASS: "" }, /SMTP_PASSWORD \(or SMTP_PASS\) is empty/],
    ["a password without a login", { ...brevo, SMTP_USER: "" }, /both SMTP_USER and SMTP_PASS/],
    ["a host with a path in it", { ...brevo, SMTP_HOST: "smtp.example.com/x" }, /host name/],
  ])("reject %s", (_n, e, problem) => {
    expect(readMailConfig(e)).toMatchObject({ ok: false, problem: expect.stringMatching(problem) });
  });

  it("accept the other common names: SMTP_USERNAME, SMTP_PASSWORD, EMAIL_FROM, SMTP_SECURITY, EMAIL_PROVIDER", () => {
    const yours = { EMAIL_PROVIDER: "smtp", EMAIL_FROM: "alerts@example.com", SMTP_HOST: "smtp-relay.brevo.com", SMTP_PORT: "587", SMTP_SECURITY: "starttls", SMTP_USERNAME: "c1@smtp-brevo.com", SMTP_PASSWORD: "key" };
    expect(readMailConfig(yours)).toEqual({ ok: true, config: { host: "smtp-relay.brevo.com", port: 587, secure: false, requireTLS: true, user: "c1@smtp-brevo.com", pass: "key", from: "alerts@example.com" } });
    // The password is the one value left to fill in: say exactly that.
    expect(readMailConfig({ ...yours, SMTP_PASSWORD: "" })).toEqual({ ok: false, problem: "SMTP_PASSWORD (or SMTP_PASS) is empty." });
  });

  it("follow SMTP_SECURITY, and allow none only for this machine", () => {
    expect(readMailConfig({ ...brevo, SMTP_SECURITY: "tls" })).toMatchObject({ ok: true, config: { port: 465, secure: true, requireTLS: false } });
    expect(readMailConfig({ ...brevo, SMTP_SECURITY: "SSL", SMTP_PORT: "2465" })).toMatchObject({ ok: true, config: { port: 2465, secure: true } });
    expect(readMailConfig({ ...brevo, SMTP_SECURITY: "starttls", SMTP_HOST: "localhost" })).toMatchObject({ ok: true, config: { requireTLS: true } });
    expect(readMailConfig({ ...brevo, SMTP_SECURITY: "none" })).toMatchObject({ ok: false, problem: expect.stringMatching(/only allowed/) });
    expect(readMailConfig({ ...brevo, SMTP_SECURITY: "none", SMTP_HOST: "127.0.0.1" })).toMatchObject({ ok: true, config: { secure: false, requireTLS: false } });
    expect(readMailConfig({ ...brevo, SMTP_SECURITY: "maybe" })).toMatchObject({ ok: false, problem: expect.stringMatching(/starttls, tls or none/) });
    expect(readMailConfig({ ...brevo, EMAIL_PROVIDER: "sendgrid" })).toMatchObject({ ok: false, problem: expect.stringMatching(/not supported/) });
  });

  it("read APP_URL only when it is an http(s) address, without a trailing slash", () => {
    expect(appUrl({ APP_URL: "https://planner.example.com/" })).toBe("https://planner.example.com");
    expect(appUrl({ APP_URL: "https://example.com/planner/" })).toBe("https://example.com/planner");
    expect(appUrl({ APP_URL: "javascript:alert(1)" })).toBe("");
    expect(appUrl({ APP_URL: "planner.example.com" })).toBe("");
    expect(appUrl({})).toBe("");
  });
});

describe("sending over SMTP", () => {
  it("logs in and delivers the message", async () => {
    inbox.use();
    await sendMail({ to: "rep@example.com", subject: "Hello", text: "Body text" });
    expect(inbox.messages).toHaveLength(1);
    const m = inbox.messages[0];
    expect(m.from?.value[0]).toMatchObject({ name: "Account Planner", address: "alerts@planner.example" });
    expect(m.to && !Array.isArray(m.to) ? m.to.text : "").toBe("rep@example.com");
    expect(m.subject).toBe("Hello");
    expect(m.text?.trim()).toBe("Body text");
  });

  it("explains a refused login without repeating the password", async () => {
    inbox.use({ SMTP_PASS: "wrong-key-value" });
    const err = await sendMail({ to: "rep@example.com", subject: "x", text: "x" }).catch((e: Error) => e);
    expect(err).toBeInstanceOf(Error);
    expect((err as Error).message).toMatch(/refused/);
    expect((err as Error).message).not.toContain("wrong-key-value");
    expect(inbox.messages).toHaveLength(0);
  });

  it("puts a subject on one line, whatever the text", async () => {
    inbox.use();
    await sendMail({ to: "rep@example.com", subject: "Acme\r\nBcc: victim@example.com", text: "x" });
    expect(inbox.messages[0].subject).toBe("Acme Bcc: victim@example.com");
    expect(inbox.messages[0].bcc).toBeUndefined();
  });
});

const diff = (over: Partial<PlanDiff> = {}): PlanDiff => ({
  sections: [],
  numbers: [],
  scores: [],
  sources: { added: [], removed: [] },
  warnings: { added: [], removed: [], updated: [] },
  total: 0,
  evidence: 0,
  ...over,
});

describe("the alert email", () => {
  const plan = makePlan({ id: "11111111-1111-4111-8111-111111111111", company: "Acme", version: 3 });

  it("says what is new: figures, sources, new contacts, and links to the plan", () => {
    const e = alertEmail(
      plan,
      diff({
        evidence: 3,
        numbers: [{ label: "Market cap", before: "$9.0B", after: "$10.2B" }],
        sources: { added: [{ id: 4, title: "Acme opens Paris office [4]", url: "https://news.example/paris", domain: "news.example", kind: "news" }], removed: [] },
        sections: [
          { key: "contacts", title: "Who to contact", added: ["New VP of Risk, Sam Lee - hired in May [4]"], removed: [], updated: [] },
          { key: "company_overview", title: "Company overview", added: [], removed: [], updated: [{ before: "a", after: "b" }] },
        ],
      }),
      "https://planner.example.com",
    );
    expect(e.subject).toBe("Acme: 3 new findings from your scheduled research");
    expect(e.text).toContain("Market cap: $9.0B \u2192 $10.2B");
    expect(e.text).toContain("Acme opens Paris office (news.example)"); // citation markers removed
    expect(e.text).toContain("Who to contact\n- New VP of Risk, Sam Lee - hired in May");
    expect(e.text).toContain("Also changed: Company overview.");
    expect(e.text).toContain("https://planner.example.com/?plan=11111111-1111-4111-8111-111111111111");
    expect(e.html).toContain('href="https://planner.example.com/?plan=11111111-1111-4111-8111-111111111111"');
    expect(e.text).toMatch(/turn off "Email me"/);
  });

  it("escapes everything that came from the web, and links only to http(s) addresses", () => {
    const e = alertEmail(
      makePlan({ company: '<img src=x onerror="alert(1)">' }),
      diff({
        evidence: 2,
        sources: {
          added: [
            { id: 1, title: "<script>steal()</script>", url: "javascript:alert(1)", domain: "evil.example", kind: "other" },
            { id: 2, title: "<b onmouseover=x>Linked</b>", url: "https://news.example/a?x=\"><script>", domain: "news.example", kind: "news" },
          ],
          removed: [],
        },
      }),
      "",
    );
    expect(e.html).not.toMatch(/<script|<img|<b |javascript:/i);
    expect(e.html).toContain("&lt;b onmouseover=x&gt;Linked&lt;/b&gt;");
    expect(e.html).toContain('href="https://news.example/a?x=&quot;&gt;&lt;script&gt;"');
    expect(e.html).toContain("&lt;script&gt;");
    expect(e.text).not.toContain("javascript:");
  });

  it("says where to look when APP_URL is not set, instead of a broken link", () => {
    const e = alertEmail(plan, diff({ evidence: 1 }), "");
    expect(e.text).toContain("Open Acme in Account Planner and see the Changes tab.");
    expect(e.html).not.toContain("href=");
    expect(planLink("", plan.id)).toBe("");
  });

  it("uses the singular for one finding", () => {
    expect(alertEmail(plan, diff({ evidence: 1 }), "").subject).toBe("Acme: 1 new finding from your scheduled research");
  });
});

describe("the Account page's test email", () => {
  async function account() {
    const b = browser();
    const email = freshEmail("alerts");
    expect((await b.call(register, "/api/auth/register", { body: { email, password: STRONG } })).status).toBe(201);
    return { b, email };
  }

  it("reports that email is not set up, and refuses to send", async () => {
    const { b } = await account();
    expect((await b.call(emailStatus, "/api/account/email")).body).toMatchObject({ configured: false, problem: expect.stringMatching(/not set up/) });
    expect((await b.call(sendTest, "/api/account/email", { body: {} })).status).toBe(409);
  });

  it("sends a test to the account's own address, never to one in the request", async () => {
    inbox.use({ APP_URL: "https://planner.example.com" });
    const { b, email } = await account();
    expect((await b.call(emailStatus, "/api/account/email")).body).toEqual({ configured: true, to: email, linksTo: "https://planner.example.com" });
    const r = await b.call(sendTest, "/api/account/email", { body: { to: "someone-else@example.com" } });
    expect(r.status, JSON.stringify(r.body)).toBe(200);
    expect(inbox.messages).toHaveLength(1);
    expect(inbox.messages[0].to && !Array.isArray(inbox.messages[0].to) ? inbox.messages[0].to.text : "").toBe(email);
    expect(inbox.messages[0].text).toContain("https://planner.example.com");
  });

  it("allows 3 tests an hour", async () => {
    inbox.use();
    const { b } = await account();
    for (let i = 0; i < 3; i++) expect((await b.call(sendTest, "/api/account/email", { body: {} })).status).toBe(200);
    const fourth = await b.call(sendTest, "/api/account/email", { body: {} });
    expect(fourth.status).toBe(429);
    expect(inbox.messages).toHaveLength(3);
  });

  it("passes on the server's refusal, without the password", async () => {
    inbox.use({ SMTP_PASS: "definitely-wrong" });
    const { b } = await account();
    const r = await b.call(sendTest, "/api/account/email", { body: {} });
    expect(r.status).toBe(502);
    expect(r.body!.error).toMatch(/refused/);
    expect(JSON.stringify(r.body)).not.toContain("definitely-wrong");
    expect(JSON.stringify(r.body)).not.toContain(SMTP_PASS);
  });

  it("blocks a cross-site request", async () => {
    inbox.use();
    const { b } = await account();
    expect((await b.call(sendTest, "/api/account/email", { body: {}, origin: "https://evil.example" })).status).toBe(403);
    expect(inbox.messages).toHaveLength(0);
  });
});

