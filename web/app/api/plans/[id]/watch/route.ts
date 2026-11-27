import { z } from "zod";
import { requireAccess } from "@/lib/access";
import { getWatch, planStore } from "@/lib/db";
import { env } from "@/lib/env";
import { UUID, json, sameOrigin } from "@/lib/http";
import { resolveOwner, withOwnerCookie } from "@/lib/identity";
import { MAX_WATCHES, WATCH_INTERVALS } from "@/lib/store/types";

export const runtime = "nodejs";

// Like every plan route: someone else's plan answers exactly like one that does not exist.

const Body = z.object({ everyHours: z.union([z.null(), z.literal(WATCH_INTERVALS[0]), z.literal(WATCH_INTERVALS[1]), z.literal(WATCH_INTERVALS[2])]) });

/** `available` is false when no scheduler is configured (CRON_SECRET unset): nothing would ever run the refresh. */
const info = () => ({ available: !!env.cronSecret, intervals: WATCH_INTERVALS, max: MAX_WATCHES });

export async function GET(req: Request, ctx: RouteContext<"/api/plans/[id]/watch">) {
  const denied = requireAccess(req);
  if (denied) return denied;
  const { id } = await ctx.params;
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);
  const owner = resolveOwner(req);
  return withOwnerCookie(json({ watch: await getWatch(id, owner.id), ...info() }), owner);
}

export async function PUT(req: Request, ctx: RouteContext<"/api/plans/[id]/watch">) {
  const denied = requireAccess(req);
  if (denied) return denied;
  if (!sameOrigin(req)) return json({ error: "Cross-site request blocked." }, 403);
  const { id } = await ctx.params;
  if (!UUID.test(id)) return json({ error: "Invalid id." }, 400);

  const parsed = Body.safeParse(await req.json().catch(() => null));
  if (!parsed.success) return json({ error: `everyHours must be null (off) or one of ${WATCH_INTERVALS.join(", ")}.` }, 400);
  const { everyHours } = parsed.data;
  if (everyHours !== null && !env.cronSecret) {
    return json({ error: "Scheduled re-research is not set up on this server (CRON_SECRET is not set)." }, 409);
  }

  const owner = resolveOwner(req);
  const res = await (await planStore()).setWatch(id, owner.id, everyHours);
  if (!res.ok) {
    return withOwnerCookie(
      res.reason === "limit"
        ? json({ error: `You can schedule up to ${MAX_WATCHES} plans. Turn one off first.` }, 409)
        : json({ error: "Plan not found." }, 404),
      owner,
    );
  }
  return withOwnerCookie(json({ watch: res.watch, ...info() }), owner);
}
