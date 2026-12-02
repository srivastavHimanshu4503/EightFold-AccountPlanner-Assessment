import { NextResponse } from "next/server";
import type { NextRequest } from "next/server";
import { accessRequired, hasAccess } from "@/lib/access";
import { readSessionToken } from "@/lib/auth/session";
import { env } from "@/lib/env";
import { isSharePath } from "@/lib/share";

/**
 * Optimistic gates: send visitors to the right sign-in page and answer API calls with 401 before any route code runs.
 * They are not the only check. Every API handler goes through lib/auth/guard, which verifies the session against the
 * database, so the app stays protected if this file is ever skipped. (This one deliberately never touches the database.)
 *
 *  1. ACCESS_PASSWORD (optional shared password)  -> /login
 *  2. REQUIRE_ACCOUNT (optional, no guest mode)   -> /signin, judged by whether a session cookie is present
 */

function redirectTo(req: NextRequest, path: string) {
  const { pathname, search } = req.nextUrl;
  // Next requires an absolute Location. Build it from the host the client used (honouring a reverse
  // proxy's forwarded headers) rather than req.url, which can carry an internal bind address in Docker.
  const host = req.headers.get("x-forwarded-host") ?? req.headers.get("host") ?? req.nextUrl.host;
  const proto = req.headers.get("x-forwarded-proto")?.split(",")[0].trim() ?? req.nextUrl.protocol.replace(":", "");
  const target = new URL(`${proto}://${host}${path}`);
  target.searchParams.set("next", `${pathname}${search}`);
  return NextResponse.redirect(target, { status: 307, headers: { "Cache-Control": "no-store" } });
}

/**
 * Reachable without the shared password. /api/cron/* is called by a scheduler, which has no browser cookie and checks
 * its own secret. A share link (/s/<token>) carries its own credential; ALLOW_SHARING=false turns those off entirely.
 */
const isPasswordGateOpen = (p: string) => p === "/login" || p === "/api/login" || p === "/api/healthz" || p.startsWith("/api/cron/") || isSharePath(p);

/** Reachable without an account when REQUIRE_ACCOUNT is on: the pages and endpoints needed to sign in, plus the probes. */
const isAccountGateOpen = (p: string) =>
  isPasswordGateOpen(p) || p === "/signin" || p === "/api/logout" || ["/api/auth/login", "/api/auth/register", "/api/auth/me", "/api/auth/logout"].includes(p);

export function proxy(req: NextRequest) {
  const { pathname } = req.nextUrl;
  const isApi = pathname.startsWith("/api/");

  if (accessRequired() && !isPasswordGateOpen(pathname) && !hasAccess(req)) {
    if (isApi) return NextResponse.json({ error: "Sign in required.", signIn: true }, { status: 401, headers: { "Cache-Control": "no-store" } });
    return redirectTo(req, "/login");
  }

  if (env.requireAccount && !isAccountGateOpen(pathname) && !readSessionToken(req)) {
    if (isApi) return NextResponse.json({ error: "Sign in required.", signIn: true, accountRequired: true }, { status: 401, headers: { "Cache-Control": "no-store" } });
    return redirectTo(req, "/signin");
  }

  return NextResponse.next();
}

export const config = {
  matcher: ["/((?!_next/static|_next/image|favicon.ico|.*\\.(?:svg|png|jpg|jpeg|gif|webp|ico)$).*)"],
};
