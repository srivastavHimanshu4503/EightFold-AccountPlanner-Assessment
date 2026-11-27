import { NextResponse } from "next/server";
import type { NextRequest } from "next/server";
import { accessRequired, hasAccess } from "@/lib/access";

/**
 * Optimistic gate: sends signed-out visitors to /login and answers API calls with 401 before any
 * route code runs. It is not the only check. Every API handler calls requireAccess() as well, so
 * the gate still holds if this file is ever skipped.
 */
export function proxy(req: NextRequest) {
  if (!accessRequired()) return NextResponse.next();

  const { pathname, search } = req.nextUrl;
  // /api/cron/* is called by a scheduler, which has no browser cookie. Those routes check their own secret.
  const open = pathname === "/login" || pathname === "/api/login" || pathname === "/api/healthz" || pathname.startsWith("/api/cron/");
  if (open || hasAccess(req)) return NextResponse.next();

  if (pathname.startsWith("/api/")) {
    return NextResponse.json({ error: "Sign in required.", signIn: true }, { status: 401, headers: { "Cache-Control": "no-store" } });
  }
  // Next requires an absolute Location. Build it from the host the client used (honouring a reverse
  // proxy's forwarded headers) rather than req.url, which can carry an internal bind address in Docker.
  const host = req.headers.get("x-forwarded-host") ?? req.headers.get("host") ?? req.nextUrl.host;
  const proto = req.headers.get("x-forwarded-proto")?.split(",")[0].trim() ?? req.nextUrl.protocol.replace(":", "");
  const target = new URL(`${proto}://${host}/login`);
  target.searchParams.set("next", `${pathname}${search}`);
  return NextResponse.redirect(target, { status: 307, headers: { "Cache-Control": "no-store" } });
}

export const config = {
  matcher: ["/((?!_next/static|_next/image|favicon.ico|.*\\.(?:svg|png|jpg|jpeg|gif|webp|ico)$).*)"],
};
