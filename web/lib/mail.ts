/**
 * Outgoing email over SMTP (Nodemailer). Any SMTP provider works: Brevo, Gmail, Amazon SES, Resend, or a local catcher
 * such as Mailpit. Nothing here is provider-specific.
 *
 *   SMTP_HOST   smtp-relay.brevo.com
 *   SMTP_PORT   587 (STARTTLS, the default) or 465 (TLS from the first byte)
 *   SMTP_USER   the SMTP login your provider gives you
 *   SMTP_PASS   the SMTP key or password (never the account password if the provider offers keys)
 *   MAIL_FROM   "Account Planner <alerts@yourdomain.com>": an address the provider has verified
 *
 * Encryption is required for every host except this machine (localhost), so a typo cannot send a password in clear.
 */
import nodemailer, { type Transporter } from "nodemailer";

export interface MailConfig {
  host: string;
  port: number;
  /** TLS from the start (port 465). Otherwise STARTTLS, which `requireTLS` makes mandatory. */
  secure: boolean;
  requireTLS: boolean;
  user: string;
  pass: string;
  from: string;
}

export interface MailMessage {
  to: string;
  subject: string;
  text: string;
  html?: string;
}

const clean = (v: string | undefined) => (v ?? "").trim();
const LOOPBACK = new Set(["localhost", "127.0.0.1", "::1", "[::1]"]);
/** A bare address, or "Name <address>". No line breaks, which would let a value add mail headers. */
const FROM = /^(?:[^<>\r\n]{0,80}<[^\s<>@]+@[^\s<>@]+\.[^\s<>@]+>|[^\s<>@]+@[^\s<>@]+\.[^\s<>@]+)$/;

/** The SMTP settings, or why they are not usable. Pure, so the rules are tested without a server. */
export function readMailConfig(e: Record<string, string | undefined> = process.env): { ok: true; config: MailConfig } | { ok: false; problem: string } {
  const host = clean(e.SMTP_HOST);
  const from = clean(e.MAIL_FROM);
  if (!host && !from) return { ok: false, problem: "Email is not set up (SMTP_HOST and MAIL_FROM are empty)." };
  if (!host) return { ok: false, problem: "SMTP_HOST is empty." };
  if (!/^[A-Za-z0-9.-]+$|^\[?[0-9a-fA-F:.]+\]?$/.test(host)) return { ok: false, problem: "SMTP_HOST is not a host name." };
  if (!from || !FROM.test(from)) return { ok: false, problem: 'MAIL_FROM must be an address, or "Name <address>".' };

  const rawPort = clean(e.SMTP_PORT);
  const port = rawPort ? Number(rawPort) : 587;
  if (!Number.isInteger(port) || port < 1 || port > 65535) return { ok: false, problem: "SMTP_PORT must be a port number." };

  const user = clean(e.SMTP_USER);
  const pass = clean(e.SMTP_PASS);
  if (!!user !== !!pass) return { ok: false, problem: "Set both SMTP_USER and SMTP_PASS, or neither." };

  const local = LOOPBACK.has(host.toLowerCase());
  const secure = port === 465;
  return { ok: true, config: { host, port, secure, requireTLS: !secure && !local, user, pass, from } };
}

export const mailConfigured = () => readMailConfig().ok;

/**
 * The public address of this app, for links in emails (a scheduled run has no browser request to take it from).
 * APP_URL=https://planner.example.com. Empty when unset or not an http(s) URL; emails then say where to look instead.
 */
export function appUrl(e: Record<string, string | undefined> = process.env): string {
  const raw = clean(e.APP_URL).replace(/\/+$/, "");
  try {
    const u = new URL(raw);
    return u.protocol === "https:" || u.protocol === "http:" ? `${u.origin}${u.pathname.replace(/\/+$/, "")}` : "";
  } catch {
    return "";
  }
}

const g = globalThis as unknown as { __mail?: { key: string; transport: Transporter } };

function transport(c: MailConfig): Transporter {
  const key = JSON.stringify(c);
  if (g.__mail?.key === key) return g.__mail.transport;
  g.__mail?.transport.close();
  const t = nodemailer.createTransport({
    host: c.host,
    port: c.port,
    secure: c.secure,
    requireTLS: c.requireTLS,
    ...(c.user ? { auth: { user: c.user, pass: c.pass } } : {}),
    // A scheduler run must not hang on a mail server that does not answer.
    connectionTimeout: 10_000,
    greetingTimeout: 10_000,
    socketTimeout: 20_000,
  });
  g.__mail = { key, transport: t };
  return t;
}

/** Removes line breaks from a header value: model or web text must not be able to start a new mail header. */
export const oneLine = (s: string, max = 160) => s.replace(/[\r\n\t]+/g, " ").replace(/\s{2,}/g, " ").trim().slice(0, max);

/** Sends one message. Throws with a short, secret-free reason when it cannot. */
export async function sendMail(msg: MailMessage): Promise<{ id: string }> {
  const read = readMailConfig();
  if (!read.ok) throw new Error(read.problem);
  try {
    const info = await transport(read.config).sendMail({
      from: read.config.from,
      to: msg.to,
      subject: oneLine(msg.subject),
      text: msg.text,
      ...(msg.html ? { html: msg.html } : {}),
    });
    return { id: String(info.messageId ?? "") };
  } catch (err) {
    // Nodemailer errors carry the server's reply ("535 Authentication failed"), which is useful and holds no password.
    const text = err instanceof Error ? err.message : String(err);
    throw new Error(`The mail server refused the message: ${oneLine(text, 200)}`);
  }
}
