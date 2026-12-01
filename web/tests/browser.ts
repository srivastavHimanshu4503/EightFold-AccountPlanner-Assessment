/**
 * A tiny stand-in for a browser: it keeps cookies between requests and calls route handlers directly.
 * Each one gets its own address, so per-address rate limits in one test do not leak into another.
 */
let ipCounter = 0;
export const nextIp = () => `10.20.${Math.floor(++ipCounter / 250)}.${(ipCounter % 250) + 1}`;

// Route handlers take a framework-typed context (or none); the tests pass a plain { params } object.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type Handler = (req: Request, ctx?: any) => Response | Promise<Response>;

export interface Reply {
  status: number;
  /** Parsed JSON body, or null. */
  body: Record<string, any> | null; // eslint-disable-line @typescript-eslint/no-explicit-any
  headers: Headers;
  /** The raw Set-Cookie header values of this response. */
  setCookies: string[];
}

export interface CallOptions {
  method?: string;
  body?: unknown;
  /** Send this exact text as the body (for malformed JSON). */
  raw?: string;
  headers?: Record<string, string>;
  /** A cross-site Origin, to test CSRF handling. */
  origin?: string;
  /** Do not send cookies. */
  anonymous?: boolean;
  id?: string;
}

export function browser(ip = nextIp()) {
  const jar = new Map<string, string>();

  const cookieHeader = () => [...jar].map(([k, v]) => `${k}=${v}`).join("; ");

  async function call(handler: Handler, path: string, opts: CallOptions = {}): Promise<Reply> {
    const headers: Record<string, string> = { "x-forwarded-for": ip, ...opts.headers };
    const cookies = opts.anonymous ? "" : cookieHeader();
    if (cookies) headers.cookie = cookies;
    if (opts.origin) {
      headers.origin = opts.origin;
      headers.host = "localhost";
    }
    let body: string | undefined;
    if (opts.raw !== undefined) body = opts.raw;
    else if (opts.body !== undefined) body = JSON.stringify(opts.body);
    if (body !== undefined) headers["content-type"] = "application/json";
    const req = new Request(`http://localhost${path}`, { method: opts.method ?? (body !== undefined ? "POST" : "GET"), headers, body });
    const ctx = opts.id !== undefined ? { params: Promise.resolve({ id: opts.id }) } : undefined;
    const res = await handler(req, ctx);

    const setCookies = res.headers.getSetCookie();
    for (const sc of setCookies) {
      const [pair, ...attrs] = sc.split(";").map((s) => s.trim());
      const eq = pair.indexOf("=");
      const name = pair.slice(0, eq);
      const value = pair.slice(eq + 1);
      const expired = attrs.some((a) => /^max-age=0$/i.test(a)) || value === "";
      if (expired) jar.delete(name);
      else jar.set(name, value);
    }
    const text = await res.text();
    let parsed: Reply["body"] = null;
    try {
      parsed = text ? JSON.parse(text) : null;
    } catch {
      /* not JSON (a file download) */
    }
    return { status: res.status, body: parsed, headers: res.headers, setCookies };
  }

  return {
    ip,
    call,
    cookie: (name: string) => jar.get(name),
    setCookie: (name: string, value: string) => void jar.set(name, value),
    deleteCookie: (name: string) => void jar.delete(name),
    /** Copies another browser's cookies, e.g. a stolen session. */
    cloneJarFrom(other: { cookies(): Map<string, string> }) {
      for (const [k, v] of other.cookies()) jar.set(k, v);
    },
    cookies: () => new Map(jar),
  };
}

export type Browser = ReturnType<typeof browser>;

let emailCounter = 0;
/** An address no other test has used, so tests can share one database. */
export const freshEmail = (name = "user") => `${name}${++emailCounter}-${Date.now().toString(36)}@example.com`;
export const STRONG = "a long passphrase to sign in with";
