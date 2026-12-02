/**
 * A real SMTP server on 127.0.0.1 for the tests, so email is checked end to end (connection, login, message) without a
 * provider account or a real inbox. It requires a login like a provider does, and rejects a wrong password.
 */
import type { AddressInfo } from "node:net";
import { simpleParser, type ParsedMail } from "mailparser";
import { SMTPServer } from "smtp-server";
import { vi } from "vitest";

export const SMTP_USER = "test-login";
export const SMTP_PASS = "test-smtp-key-not-real";
export const FROM = "Account Planner <alerts@planner.example>";

export interface Inbox {
  port: number;
  messages: ParsedMail[];
  /** Points the app's SMTP settings at this server (vi.stubEnv, undone by vi.unstubAllEnvs). */
  use(over?: Record<string, string>): void;
  close(): Promise<void>;
}

export async function startInbox(): Promise<Inbox> {
  const messages: ParsedMail[] = [];
  const server = new SMTPServer({
    // Plain connection on loopback only, which is the one case the app allows without encryption.
    disabledCommands: ["STARTTLS"],
    allowInsecureAuth: true,
    authMethods: ["PLAIN", "LOGIN"],
    logger: false,
    onAuth(auth, _session, cb) {
      if (auth.username === SMTP_USER && auth.password === SMTP_PASS) return cb(null, { user: auth.username });
      return cb(new Error("535 Authentication failed"));
    },
    onData(stream, _session, cb) {
      simpleParser(stream)
        .then((m) => {
          messages.push(m);
          cb();
        })
        .catch(cb);
    },
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const port = (server.server.address() as AddressInfo).port;
  return {
    port,
    messages,
    use(over = {}) {
      const values: Record<string, string> = { SMTP_HOST: "127.0.0.1", SMTP_PORT: String(port), SMTP_USER, SMTP_PASS, MAIL_FROM: FROM, ...over };
      for (const [k, v] of Object.entries(values)) vi.stubEnv(k, v);
    },
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}
