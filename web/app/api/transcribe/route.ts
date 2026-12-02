import { guard } from "@/lib/auth/guard";
import { env } from "@/lib/env";
import { clientIp, json, rateLimit } from "@/lib/http";

export const runtime = "nodejs";
export const maxDuration = 60;

// Vercel refuses request bodies over 4.5 MB. A 60-second recording (the client's limit) is well under 1 MB.
const MAX_BYTES = 4 * 1024 * 1024;
const MIN_BYTES = 1500; // a real recording is bigger than this even at 0.5 s
// Whisper tends to hallucinate these on silence or noise.
const JUNK = new Set(["", ".", "you", "bye", "bye.", "thank you.", "thank you", "thanks for watching!", "thanks for watching.", "okay.", "uh", "um", "mm-hmm."]);

export async function POST(req: Request) {
  const g = await guard(req, "voice:transcribe", { mutating: true });
  if (!g.ok) return g.res;
  if (!env.groqKey) return json({ error: "Voice input needs GROQ_API_KEY (Whisper)." }, 503);
  const limit = rateLimit(`stt:${clientIp(req)}`, 20);
  if (!limit.ok) return json({ error: `Too many requests. Try again in ${limit.retryAfter}s.` }, 429);

  const form = await req.formData().catch(() => null);
  const file = form?.get("audio");
  if (!(file instanceof File)) return json({ error: "No audio received." }, 400);
  if (file.size < MIN_BYTES) return json({ text: "", reason: "too_short" });
  if (file.size > MAX_BYTES) return json({ error: "Recording is too long." }, 413);

  const upstream = new FormData();
  upstream.set("file", file, file.name || "voice.webm");
  upstream.set("model", "whisper-large-v3-turbo");
  upstream.set("response_format", "json");
  upstream.set("language", "en");
  upstream.set("temperature", "0");
  upstream.set("prompt", "Enterprise sales research. Company names, account plan, competitors, pain points, CFO, revenue.");

  try {
    const res = await fetch("https://api.groq.com/openai/v1/audio/transcriptions", {
      method: "POST",
      headers: { Authorization: `Bearer ${env.groqKey}` },
      body: upstream,
      signal: AbortSignal.timeout(30_000),
    });
    if (!res.ok) {
      console.error("[transcribe] upstream", res.status, (await res.text()).slice(0, 200));
      return json({ error: res.status === 429 ? "Speech service is busy. Try again in a moment." : "Transcription failed." }, 502);
    }
    const data = (await res.json()) as { text?: string };
    const text = (data.text ?? "").trim();
    if (JUNK.has(text.toLowerCase())) return json({ text: "", reason: "no_speech" });
    return json({ text });
  } catch (err) {
    console.error("[transcribe]", err);
    return json({ error: "Transcription failed." }, 502);
  }
}
