/** A browser-like HTTP client for the end-to-end tests: real requests, real cookies, no redirects followed by surprise. */

export interface Response2 {
  status: number;
  headers: Headers;
  setCookies: string[];
  text: string;
  json: Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
  bytes: Uint8Array;
  location: string | null;
}

export class Client {
  private jar = new Map<string, string>();

  constructor(private base: string, /** Sent as X-Forwarded-For, so each client has its own rate-limit bucket. */ private ip: string) {}

  cookie(name: string) {
    return this.jar.get(name);
  }
  setCookie(name: string, value: string) {
    this.jar.set(name, value);
  }
  clear() {
    this.jar.clear();
  }

  async request(path: string, init: { method?: string; body?: unknown; headers?: Record<string, string>; origin?: string | null; cookies?: boolean } = {}): Promise<Response2> {
    const headers: Record<string, string> = { "x-forwarded-for": this.ip, ...init.headers };
    if (init.cookies !== false && this.jar.size) headers.cookie = [...this.jar].map(([k, v]) => `${k}=${v}`).join("; ");
    // A browser sends Origin on every state-changing request. Pass null to leave it off, or another site's to attack.
    if (init.origin !== null) headers.origin = init.origin ?? this.base;
    let body: string | undefined;
    if (init.body !== undefined) {
      body = JSON.stringify(init.body);
      headers["content-type"] = "application/json";
    }
    const res = await fetch(`${this.base}${path}`, { method: init.method ?? (body ? "POST" : "GET"), headers, body, redirect: "manual" });
    const bytes = new Uint8Array(await res.arrayBuffer());
    const text = new TextDecoder().decode(bytes);

    const setCookies = res.headers.getSetCookie();
    for (const sc of setCookies) {
      const [pair, ...attrs] = sc.split(";").map((s) => s.trim());
      const eq = pair.indexOf("=");
      const [name, value] = [pair.slice(0, eq), pair.slice(eq + 1)];
      if (attrs.some((a) => /^max-age=0$/i.test(a)) || value === "") this.jar.delete(name);
      else this.jar.set(name, value);
    }
    let json: Response2["json"] = {};
    try {
      json = text ? JSON.parse(text) : {};
    } catch {
      /* not JSON */
    }
    return { status: res.status, headers: res.headers, setCookies, text, json, bytes, location: res.headers.get("location") };
  }

  get = (path: string, init: Parameters<Client["request"]>[1] = {}) => this.request(path, { ...init, method: "GET" });
  post = (path: string, body?: unknown, init: Parameters<Client["request"]>[1] = {}) => this.request(path, { ...init, method: "POST", body: body ?? {} });
  put = (path: string, body: unknown, init: Parameters<Client["request"]>[1] = {}) => this.request(path, { ...init, method: "PUT", body });
  patch = (path: string, body: unknown, init: Parameters<Client["request"]>[1] = {}) => this.request(path, { ...init, method: "PATCH", body });
  del = (path: string, init: Parameters<Client["request"]>[1] = {}) => this.request(path, { ...init, method: "DELETE" });
}

let n = 0;
export const clientFor = (base: string) => new Client(base, `172.16.${Math.floor(++n / 250)}.${(n % 250) + 1}`);

export const STRONG = "a long passphrase to sign in with";
let e = 0;
export const email = (name = "user") => `${name}${++e}-${Date.now().toString(36)}@example.com`;

/** Reads a server-sent-events body into its events. */
export function parseSse(text: string): { event: string; data: Record<string, unknown> }[] {
  return text
    .split("\n\n")
    .map((frame) => frame.trim())
    .filter((f) => f && !f.startsWith(":"))
    .map((frame) => {
      const event = /^event: (.+)$/m.exec(frame)?.[1] ?? "";
      const data = /^data: (.+)$/m.exec(frame)?.[1];
      return { event, data: data ? (JSON.parse(data) as Record<string, unknown>) : {} };
    });
}
