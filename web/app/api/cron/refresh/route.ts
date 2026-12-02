import crypto from "node:crypto";
import { env } from "@/lib/env";
import { clientIp, json, rateLimit } from "@/lib/http";
import { refreshRunning, runDueRefreshes } from "@/lib/refresh";

export const runtime = "nodejs";
// A refresh runs the whole research agent (usually under 2 minutes). 300 s is the most Vercel's Hobby plan allows, and
// the run itself gives up at 4 minutes (lib/refresh.ts), so it ends cleanly before the platform stops it.
export const maxDuration = 300;

const sha256 = (s: string) => crypto.createHash("sha256").update(s).digest();

/**
 * POST /api/cron/refresh
 *
 * Called by a scheduler, not a browser, so it is exempt from the password gate (see proxy.ts) and authenticates
 * with its own secret instead:  Authorization: Bearer <CRON_SECRET>
 *
 * Re-researches up to CRON_BATCH plans that are due. A plan whose run fails is recorded as failed and tried again
 * a full interval later, so a broken provider cannot make the scheduler spend quota in a loop.
 */
export async function POST(req: Request) {
  const secret = env.cronSecret;
  if (!secret) return json({ error: "Scheduled refresh is not configured. Set CRON_SECRET (16+ characters)." }, 503);

  const given = /^Bearer\s+(.+)$/i.exec(req.headers.get("authorization") ?? "")?.[1]?.trim() ?? "";
  // Hash first so neither the length nor the content of the real secret leaks through timing.
  if (!crypto.timingSafeEqual(sha256(given), sha256(secret))) {
    // Only failed attempts count toward the limit, so a legitimate scheduler is never throttled by its own calls.
    const limited = rateLimit(`cron-auth:${clientIp(req)}`, 10);
    if (!limited.ok) return json({ error: "Too many attempts." }, 429, { "Retry-After": String(limited.retryAfter) });
    return json({ error: "Unauthorized." }, 401, { "WWW-Authenticate": "Bearer" });
  }

  if (refreshRunning()) return json({ error: "A refresh is already running on this instance.", running: true }, 409);

  const results = await runDueRefreshes(env.cronBatch);
  return json({
    claimed: results.length,
    refreshed: results.filter((r) => r.ok).length,
    failed: results.filter((r) => !r.ok).length,
    results,
  });
}
