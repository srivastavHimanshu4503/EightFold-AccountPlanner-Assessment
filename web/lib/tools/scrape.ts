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

function isPrivateIp(ip: string): boolean {
  if (net.isIPv4(ip)) {
    const [a, b] = ip.split(".").map(Number);
    return (
      a === 10 ||
      a === 127 ||
      a === 0 ||
      (a === 169 && b === 254) ||
      (a === 172 && b >= 16 && b <= 31) ||
      (a === 192 && b === 168) ||
      (a === 100 && b >= 64 && b <= 127) ||
      a >= 224
    );
  }
  const v6 = ip.toLowerCase();
  if (v6 === "::1" || v6 === "::") return true;
  if (v6.startsWith("fe80") || v6.startsWith("fc") || v6.startsWith("fd")) return true;
  const mapped = v6.match(/^::ffff:(\d+\.\d+\.\d+\.\d+)$/);
  return mapped ? isPrivateIp(mapped[1]) : false;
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
