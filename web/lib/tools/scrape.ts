/**
 * Fetch a web page and extract readable text.
 *
 * Hardened against SSRF: only http(s), no credentials in the URL, hostnames are resolved and
 * rejected when they point at loopback / private / link-local ranges, redirects are followed
 * manually and each hop is re-checked, and the body size is capped.
 */
import { lookup } from "node:dns/promises";
import net from "node:net";
import { Readability } from "@mozilla/readability";
import { parseHTML } from "linkedom";

const MAX_BYTES = 1_500_000;
const MAX_REDIRECTS = 3;
const UA = "Mozilla/5.0 (compatible; AccountPlanner/1.0; +research-agent)";

function isPrivateV4([a, b, c]: number[]): boolean {
  return (
    a === 0 ||
    a === 10 ||
    a === 127 ||
    (a === 100 && b >= 64 && b <= 127) || // carrier-grade NAT
    (a === 169 && b === 254) || // link-local, including cloud metadata
    (a === 172 && b >= 16 && b <= 31) ||
    (a === 192 && b === 168) ||
    (a === 192 && b === 0 && c === 0) || // IETF protocol assignments
    (a === 198 && (b === 18 || b === 19)) || // benchmarking
    a >= 224 // multicast and reserved
  );
}

/** Expands an IPv6 literal to eight 16-bit groups. Returns null if it is not a valid address. */
function parseV6(raw: string): number[] | null {
  let ip = raw.split("%")[0]; // drop a zone id such as fe80::1%eth0
  // A trailing dotted IPv4 (::ffff:1.2.3.4) is two groups.
  const dotted = ip.match(/^(.*:)(\d+\.\d+\.\d+\.\d+)$/);
  if (dotted) {
    const o = dotted[2].split(".").map(Number);
    if (o.length !== 4 || o.some((n) => !(n >= 0 && n <= 255))) return null;
    ip = `${dotted[1]}${((o[0] << 8) | o[1]).toString(16)}:${((o[2] << 8) | o[3]).toString(16)}`;
  }
  const halves = ip.split("::");
  if (halves.length > 2) return null;
  const head = halves[0] ? halves[0].split(":") : [];
  const tail = halves.length === 2 && halves[1] ? halves[1].split(":") : [];
  const fill = halves.length === 2 ? 8 - head.length - tail.length : 0;
  if (fill < 0 || (halves.length === 1 && head.length !== 8)) return null;
  const groups = [...head, ...Array<string>(fill).fill("0"), ...tail].map((g) => parseInt(g, 16));
  return groups.length === 8 && groups.every((g) => Number.isInteger(g) && g >= 0 && g <= 0xffff) ? groups : null;
}

const v4From = (hi: number, lo: number) => [hi >> 8, hi & 255, lo >> 8, lo & 255];

/** True for any address that must never be fetched on a user's behalf. Unknown formats count as unsafe. */
export function isPrivateIp(ip: string): boolean {
  if (net.isIPv4(ip)) return isPrivateV4(ip.split(".").map(Number));
  if (!net.isIPv6(ip)) return true;
  const g = parseV6(ip);
  if (!g) return true;

  const zeros = (from: number, to: number) => g.slice(from, to).every((x) => x === 0);
  if (zeros(0, 8) || (zeros(0, 7) && g[7] === 1)) return true; // :: and ::1
  if (zeros(0, 5) && g[5] === 0xffff) return isPrivateV4(v4From(g[6], g[7])); // IPv4-mapped, in any notation
  if (zeros(0, 6)) return true; // deprecated IPv4-compatible (::a.b.c.d)
  if (g[0] === 0x64 && g[1] === 0xff9b) return g[2] === 1 || isPrivateV4(v4From(g[6], g[7])); // NAT64
  if (g[0] === 0x2002) return isPrivateV4(v4From(g[1], g[2])); // 6to4 embeds the IPv4 address
  if (g[0] === 0x2001 && g[1] === 0) return true; // Teredo
  if (g[0] === 0x2001 && g[1] === 0x0db8) return true; // documentation
  if ((g[0] & 0xfe00) === 0xfc00) return true; // unique local fc00::/7
  if ((g[0] & 0xffc0) === 0xfe80 || (g[0] & 0xffc0) === 0xfec0) return true; // link-local and site-local
  if ((g[0] & 0xff00) === 0xff00) return true; // multicast
  return false;
}
export async function assertPublicUrl(raw: string): Promise<URL> {
  const url = new URL(raw);
  if (url.protocol !== "http:" && url.protocol !== "https:") throw new Error("Only http(s) URLs are allowed.");
  if (url.username || url.password) throw new Error("URLs with credentials are not allowed.");
  const host = url.hostname.replace(/^\[|\]$/g, "");
  if (host === "localhost" || host.endsWith(".local") || host.endsWith(".internal")) {
    throw new Error("Private hostnames are not allowed.");
  }
  const addrs = net.isIP(host) ? [{ address: host }] : await lookup(host, { all: true });
  if (!addrs.length || addrs.some((a) => isPrivateIp(a.address))) {
    throw new Error("URL resolves to a private address.");
  }
  return url;
}

export interface PageDoc {
  url: string;
  title: string;
  text: string;
}

async function readCapped(res: Response): Promise<string> {
  const reader = res.body?.getReader();
  if (!reader) return "";
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (total < MAX_BYTES) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    total += value.length;
  }
  await reader.cancel().catch(() => undefined);
  return new TextDecoder("utf-8", { fatal: false }).decode(Buffer.concat(chunks));
}

export async function readPage(rawUrl: string, maxChars = 6000, timeoutMs = 9000): Promise<PageDoc> {
  let url = await assertPublicUrl(rawUrl);
  let res: Response | undefined;
  for (let hop = 0; hop <= MAX_REDIRECTS; hop++) {
    res = await fetch(url, {
      redirect: "manual",
      headers: { "User-Agent": UA, Accept: "text/html,application/xhtml+xml" },
      signal: AbortSignal.timeout(timeoutMs),
      cache: "no-store",
    });
    if (res.status >= 300 && res.status < 400 && res.headers.get("location")) {
      url = await assertPublicUrl(new URL(res.headers.get("location")!, url).toString());
      continue;
    }
    break;
  }
  if (!res || !res.ok) throw new Error(`HTTP ${res?.status ?? "?"}`);
  const type = res.headers.get("content-type") ?? "";
  if (!/text\/html|application\/xhtml/i.test(type)) throw new Error(`Unsupported content type: ${type || "unknown"}`);

  const html = await readCapped(res);
  const { document } = parseHTML(html);
  let title = "";
  let text = "";
  try {
    const article = new Readability(document as unknown as Document).parse();
    title = article?.title?.trim() ?? "";
    text = (article?.textContent ?? "").replace(/\s+/g, " ").trim();
  } catch {
    /* Readability can choke on unusual markup; fall back to plain text below. */
  }
  if (text.length < 200) {
    document.querySelectorAll("script, style, noscript, nav, footer, header, svg, iframe").forEach((el: Element) => el.remove());
    text = (document.body?.textContent ?? "").replace(/\s+/g, " ").trim();
    title = title || document.title?.trim() || "";
  }
  if (text.length < 200) throw new Error("Page has too little readable text.");
  return { url: url.toString(), title: title || url.hostname, text: text.slice(0, maxChars) };
}
