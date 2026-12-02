/**
 * Runs before every test file. Points all runtime storage at a throwaway directory and removes any
 * real credentials from the environment, so a test can never touch your data or call a paid API.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import pg from "pg";
import { afterAll } from "vitest";

process.env.DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "planner-test-"));
process.env.AUTH_SECRET = "test-secret-test-secret-test-secret";

// Tests use SQLite unless asked otherwise. TEST_BACKEND=postgres (with TEST_DATABASE_URL) runs the whole suite on Postgres.
delete process.env.DATABASE_URL;
delete process.env.DATABASE_URL_UNPOOLED;
delete process.env.VERCEL;
if (process.env.TEST_BACKEND === "postgres") {
  if (!process.env.TEST_DATABASE_URL) throw new Error("TEST_BACKEND=postgres needs TEST_DATABASE_URL.");
  // Test files run in parallel and some change global state (for example "the only administrator"), so each file
  // gets its own schema in the database, dropped when the file finishes.
  const schema = `t_${process.pid}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
  const admin = new pg.Client({ connectionString: process.env.TEST_DATABASE_URL });
  await admin.connect();
  await admin.query(`CREATE SCHEMA ${schema}`);
  await admin.end();
  const url = new URL(process.env.TEST_DATABASE_URL);
  url.searchParams.set("options", `-c search_path=${schema}`);
  process.env.DATABASE_URL = url.toString();
  afterAll(async () => {
    const c = new pg.Client({ connectionString: process.env.TEST_DATABASE_URL });
    await c.connect();
    await c.query(`DROP SCHEMA IF EXISTS ${schema} CASCADE`).finally(() => c.end());
  });
}

for (const k of [
  "GROQ_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "NVIDIA_API_KEY", "SERP_API_KEY", "SERPAPI_API_KEY",
  "EXA_API_KEY", "BRAVE_API_KEY", "BRAVE_SEARCH_API_KEY", "SEARCH_PROVIDERS", "TAVILY_API_KEY", "ACCESS_PASSWORD", "REQUIRE_ACCOUNT", "ALLOW_REGISTRATION", "ALLOW_SHARING", "ADMIN_EMAILS", "CRON_SECRET", "CRON_BATCH", "SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASS", "MAIL_FROM", "APP_URL", "SMTP_USERNAME", "SMTP_PASSWORD", "SMTP_SECURITY", "EMAIL_FROM", "EMAIL_PROVIDER", "FAST_ORDER", "DEEP_ORDER", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY",
]) {
  delete process.env[k];
}
process.env.LANGSMITH_TRACING = "false";
process.env.LANGCHAIN_TRACING_V2 = "false";