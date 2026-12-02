/**
 * Starts the real, built Next.js server as a child process for black-box tests over HTTP.
 *
 * Needs a production build (`npm run build`). It runs against its own temporary data directory, with every API key
 * blanked, so it can never spend money or touch real data: Next would otherwise load web/.env.local into the child.
 */
import { spawn, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import pg from "pg";

const ROOT = path.resolve(__dirname, "..", "..");

/** Variables that must not reach the server under test: credentials, and anything that changes who may do what. */
const BLANKED = [
  "GROQ_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "NVIDIA_API_KEY", "SERP_API_KEY", "SERPAPI_API_KEY", "EXA_API_KEY",
  "BRAVE_API_KEY", "BRAVE_SEARCH_API_KEY", "TAVILY_API_KEY", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY", "ACCESS_PASSWORD",
  "REQUIRE_ACCOUNT", "ALLOW_REGISTRATION", "ALLOW_SHARING", "ADMIN_EMAILS", "CRON_SECRET", "CRON_BATCH", "SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASS", "MAIL_FROM", "APP_URL", "SMTP_USERNAME", "SMTP_PASSWORD", "SMTP_SECURITY", "EMAIL_FROM", "EMAIL_PROVIDER", "DATABASE_URL", "DATABASE_URL_UNPOOLED", "VERCEL", "SEARCH_PROVIDERS",
];

async function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const s = net.createServer();
    s.once("error", reject);
    s.listen(0, "127.0.0.1", () => {
      const { port } = s.address() as net.AddressInfo;
      s.close(() => resolve(port));
    });
  });
}

export interface RunningServer {
  /** Set when the server runs on Postgres (E2E_DATABASE_URL): its own schema in that database. */
  databaseUrl?: string;
  url: string;
  port: number;
  dataDir: string;
  /** Stops it and starts a new process on the same data directory (and port). */
  restart(): Promise<void>;
  stop(): Promise<void>;
  /** What the server printed to stderr, for diagnosing a failure. */
  logs(): string;
  /** Stops it and deletes its data: the temporary directory and, on Postgres, its schema. */
  cleanup(): Promise<void>;
}

export async function startServer(env: Record<string, string> = {}, opts: { dataDir?: string } = {}): Promise<RunningServer> {
  if (!fs.existsSync(path.join(ROOT, ".next", "BUILD_ID"))) {
    throw new Error("No production build found. Run `npm run build` first (or use `npm run test:e2e`, which builds).");
  }
  const dataDir = opts.dataDir ?? fs.mkdtempSync(path.join(os.tmpdir(), "planner-e2e-"));

  // E2E_DATABASE_URL runs the same tests against Postgres. Each server gets its own schema, so they cannot see each other.
  const base = process.env.E2E_DATABASE_URL?.trim();
  let schema: string | undefined;
  let databaseUrl: string | undefined;
  if (base) {
    schema = `e2e_${process.pid}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
    const admin = new pg.Client({ connectionString: base });
    await admin.connect();
    await admin.query(`CREATE SCHEMA ${schema}`);
    await admin.end();
    const u = new URL(base);
    u.searchParams.set("options", `-c search_path=${schema}`);
    databaseUrl = u.toString();
  }
  const port = await freePort();
  let child: ChildProcess | null = null;
  let stderr = "";

  const launch = async () => {
    const blanked = Object.fromEntries(BLANKED.map((k) => [k, ""]));
    child = spawn(process.execPath, [path.join(ROOT, "node_modules", "next", "dist", "bin", "next"), "start", "-p", String(port), "-H", "127.0.0.1"], {
      cwd: ROOT,
      env: {
        ...process.env,
        ...blanked,
        NODE_ENV: "production",
        NEXT_TELEMETRY_DISABLED: "1",
        DATA_DIR: dataDir,
        AUTH_SECRET: "e2e-signing-secret-0123456789abcdef",
        ...(databaseUrl ? { DATABASE_URL: databaseUrl } : {}),
        ...env,
      },
      stdio: ["ignore", "ignore", "pipe"],
    });
    child.stderr?.on("data", (d) => {
      stderr += String(d);
      if (stderr.length > 20_000) stderr = stderr.slice(-20_000);
    });
    const deadline = Date.now() + 90_000;
    for (;;) {
      if (child.exitCode !== null) throw new Error(`The server exited early (${child.exitCode}).\n${stderr}`);
      try {
        const res = await fetch(`http://127.0.0.1:${port}/api/healthz`);
        if (res.ok) return;
      } catch {
        /* not up yet */
      }
      if (Date.now() > deadline) throw new Error(`The server did not start within 90 s.\n${stderr}`);
      await new Promise((r) => setTimeout(r, 250));
    }
  };

  const halt = async () => {
    const c = child;
    if (!c || c.exitCode !== null) return;
    await new Promise<void>((resolve) => {
      c.once("exit", () => resolve());
      c.kill();
      setTimeout(() => {
        if (c.exitCode === null) c.kill("SIGKILL");
      }, 5000).unref();
    });
  };

  await launch();
  return {
    url: `http://127.0.0.1:${port}`,
    port,
    dataDir,
    restart: async () => {
      await halt();
      await launch();
    },
    stop: halt,
    logs: () => stderr,
    databaseUrl,
    cleanup: async () => {
      await halt();
      removeDir(dataDir);
      if (base && schema) {
        const c = new pg.Client({ connectionString: base });
        await c.connect();
        await c.query(`DROP SCHEMA IF EXISTS ${schema} CASCADE`).finally(() => c.end());
      }
    },
  };
}

export const removeDir = (dir: string) => fs.rmSync(dir, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
