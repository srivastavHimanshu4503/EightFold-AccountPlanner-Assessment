/** Running on Vercel: which database is used, and a clear refusal instead of writing to a file system that is thrown away. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { env } from "@/lib/env";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.resetModules();
  delete (globalThis as { __planStore?: unknown }).__planStore;
});

describe("which Postgres connection is used", () => {
  it("prefers the direct (unpooled) connection when both are set, because migrations hold a session lock", () => {
    vi.stubEnv("DATABASE_URL", "postgresql://u:p@ep-x-pooler.neon.tech/db");
    vi.stubEnv("DATABASE_URL_UNPOOLED", "postgresql://u:p@ep-x.neon.tech/db");
    expect(env.databaseUrl).toBe("postgresql://u:p@ep-x.neon.tech/db");
  });

  it("uses DATABASE_URL alone, and is empty when neither is set", () => {
    vi.stubEnv("DATABASE_URL", "postgresql://u:p@db.example.com/db");
    expect(env.databaseUrl).toBe("postgresql://u:p@db.example.com/db");
    vi.stubEnv("DATABASE_URL", "");
    expect(env.databaseUrl).toBe("");
  });
});

describe("on Vercel", () => {
  it("refuses to fall back to SQLite files, and says what to set", async () => {
    vi.stubEnv("VERCEL", "1");
    vi.stubEnv("DATABASE_URL", ""); // the whole-suite-on-Postgres run sets these for every file
    vi.stubEnv("DATABASE_URL_UNPOOLED", "");
    const { planStore } = await import("@/lib/db");
    expect(() => planStore()).toThrow(/On Vercel the file system is not kept, so set DATABASE_URL/);
  });

  it("does not refuse anywhere else", async () => {
    const { planStore } = await import("@/lib/db");
    await expect(planStore()).resolves.toBeTruthy();
  });

  it("requires AUTH_SECRET when only the unpooled connection is set, like with DATABASE_URL", async () => {
    vi.stubEnv("DATABASE_URL_UNPOOLED", "postgresql://u:p@ep-x.neon.tech/db");
    vi.stubEnv("AUTH_SECRET", "");
    const { hmac } = await import("@/lib/identity");
    delete (globalThis as { __authSecret?: unknown }).__authSecret;
    expect(() => hmac("x")).toThrow(/AUTH_SECRET/);
  });
});
