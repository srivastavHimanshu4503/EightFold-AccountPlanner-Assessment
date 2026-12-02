import { guard } from "@/lib/auth/guard";
import { testEmail } from "@/lib/alerts";
import { json, rateLimit } from "@/lib/http";
import { appUrl, readMailConfig, sendMail } from "@/lib/mail";

export const runtime = "nodejs";

/** Test messages per account per hour. Each one is a real email through the operator's provider quota. */
const TESTS_PER_HOUR = 3;

/** GET /api/account/email. Whether alerts can be emailed, and to which address. Never shows the settings themselves. */
export async function GET(req: Request) {
  const g = await guard(req, "account:email");
  if (!g.ok) return g.res;
  const read = readMailConfig();
  return json({ configured: read.ok, ...(read.ok ? {} : { problem: read.problem }), to: g.owner.user!.email, linksTo: appUrl() || null });
}

/** POST /api/account/email. Sends a test message to the signed-in account's own address (never to one in the request). */
export async function POST(req: Request) {
  const g = await guard(req, "account:email", { mutating: true });
  if (!g.ok) return g.res;
  const user = g.owner.user!;
  const read = readMailConfig();
  if (!read.ok) return json({ error: read.problem }, 409);

  const limit = rateLimit(`test-email:${user.id}`, TESTS_PER_HOUR, 60 * 60_000);
  if (!limit.ok) return json({ error: `You can send ${TESTS_PER_HOUR} test emails an hour. Try again in ${Math.ceil(limit.retryAfter / 60)} min.` }, 429, { "Retry-After": String(limit.retryAfter) });

  try {
    await sendMail({ to: user.email, ...testEmail(user.email, appUrl()) });
    return json({ ok: true, to: user.email });
  } catch (err) {
    return json({ error: err instanceof Error ? err.message : "Could not send the email." }, 502);
  }
}
