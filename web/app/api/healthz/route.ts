/** Liveness probe for Docker and load balancers. Intentionally open and reveals nothing. */
export const runtime = "nodejs";

export function GET() {
  return new Response(JSON.stringify({ ok: true }), { headers: { "Content-Type": "application/json", "Cache-Control": "no-store" } });
}
