/** Small helpers for the sign-in, account and admin pages. Browser-side. */

/** Only same-site relative paths are allowed, so a crafted ?next= cannot bounce users to another site. */
export function safeNext(raw: string | null | undefined): string {
  if (!raw || !raw.startsWith("/") || raw.startsWith("//") || raw.startsWith("/\\") || raw.startsWith("/login") || raw.startsWith("/signin")) return "/";
  return raw;
}

export interface Me {
  user: { id: string; email: string; role: "admin" | "member"; createdAt: string; lastLoginAt?: string } | null;
  requireAccount: boolean;
  registrationOpen: boolean;
}

export async function fetchMe(): Promise<Me | null> {
  try {
    const res = await fetch("/api/auth/me", { cache: "no-store" });
    return res.ok ? ((await res.json()) as Me) : null;
  } catch {
    return null;
  }
}

/** POSTs JSON and returns the status with the parsed body; network failures become a readable error. */
export async function postJson<T = Record<string, unknown>>(url: string, body: unknown, method = "POST"): Promise<{ ok: boolean; status: number; data: T & { error?: string } }> {
  try {
    const res = await fetch(url, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const data = (await res.json().catch(() => ({}))) as T & { error?: string };
    return { ok: res.ok, status: res.status, data };
  } catch {
    return { ok: false, status: 0, data: { error: "Could not reach the server. Check your connection and try again." } as T & { error?: string } };
  }
}

export async function signOut(requireAccount: boolean): Promise<void> {
  await fetch("/api/auth/logout", { method: "POST" }).catch(() => undefined);
  window.location.replace(requireAccount ? "/signin" : "/");
}
