import { z } from "zod";
import { guard } from "@/lib/auth/guard";
import { withOwnerCookie, type Owner } from "@/lib/auth/principal";
import { getWatch, planStore } from "@/lib/db";
import { env } from "@/lib/env";
import { UUID, json } from "@/lib/http";
import { mailConfigured } from "@/lib/mail";
import { MAX_WATCHES, WATCH_INTERVALS } from "@/lib/store/types";

export const runtime = "nodejs";

// Like every plan route: someone else's plan answers exactly like one that does not exist.

const Interval = z.union([z.null(), z.literal(WATCH_INTERVALS[0]), z.literal(WATCH_INTERVALS[1]), z.literal(WATCH_INTERVALS[2])]);
const Body = z
  .object({ everyHours: Interval.optional(), notify: z.boolean().optional() })
  .refine((b) => b.everyHours !== undefined || b.notify !== undefined, { message: "Nothing to change." });

/**
 * `available` is false when no scheduler is configured (CRON_SECRET unset): nothing would ever run the refresh.
 * `alerts` says whether "Email me" can be offered: it needs email set up on the server and a signed-in account.
 */
const info = (owner: Owner) => ({
  available: !!env.cronSecret,
  intervals: WATCH_INTERVALS,
  max: MAX_WATCHES,
  alerts: { available: mailConfigured(), signedIn: !!owner.user, ...(owner.user ? { to: owner.user.email } : {}) },
});

export async function GET(req: Request, ctx: RouteContext<"/api/plans/[id]/watch">) {
  const g = await guard(req, "plan:read");
  if (!g.ok) return g.res;
  const owner = g.owner;
  const { id } = await ctx.params;
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);
  return withOwnerCookie(json({ watch: await getWatch(id, owner.id), ...info(owner) }), owner);
}

/** PUT /api/plans/:id/watch  { everyHours?: 24 | 168 | 720 | null, notify?: boolean } */
export async function PUT(req: Request, ctx: RouteContext<"/api/plans/[id]/watch">) {
  const g = await guard(req, "plan:schedule", { mutating: true });
  if (!g.ok) return g.res;
  const owner = g.owner;
  const { id } = await ctx.params;
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);

  const parsed = Body.safeParse(await req.json().catch(() => null));
  if (!parsed.success) {
    return json({ error: `Send everyHours (null for off, or one of ${WATCH_INTERVALS.join(", ")}) and/or notify (true or false).` }, 400);
  }
  const { everyHours, notify } = parsed.data;
  if (everyHours !== undefined && everyHours !== null && !env.cronSecret) {
    return json({ error: "Scheduled re-research is not set up on this server (CRON_SECRET is not set)." }, 409);
  }
  if (notify === true && !owner.user) return withOwnerCookie(json({ error: "Sign in to get email alerts: a guest has no email address." }, 403), owner);
  if (notify === true && !mailConfigured()) return json({ error: "Email is not set up on this server (SMTP_HOST and MAIL_FROM)." }, 409);

  const store = await planStore();
  let watch = await store.getWatch(id, owner.id);
  if (everyHours !== undefined) {
    const res = await store.setWatch(id, owner.id, everyHours);
    if (!res.ok) {
      return withOwnerCookie(
        res.reason === "limit" ? json({ error: `You can schedule up to ${MAX_WATCHES} plans. Turn one off first.` }, 409) : json({ error: "Plan not found." }, 404),
        owner,
      );
    }
    watch = res.watch;
  }
  if (notify !== undefined) {
    if (!(await store.getPlan(id, owner.id))) return withOwnerCookie(json({ error: "Plan not found." }, 404), owner);
    if (!watch) {
      // Nothing to alert about without a schedule. Turning alerts off on an unscheduled plan is a harmless no-op.
      if (notify) return withOwnerCookie(json({ error: "Turn on re-research first: alerts are sent when a scheduled run finds something new." }, 409), owner);
    } else {
      watch = await store.setWatchNotify(id, owner.id, notify);
    }
  }
  return withOwnerCookie(json({ watch, ...info(owner) }), owner);
}
