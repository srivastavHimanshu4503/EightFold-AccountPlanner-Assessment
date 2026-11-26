"use client";

import { useCallback, useEffect, useRef, useState } from "react";

export type VoiceState = "idle" | "recording" | "transcribing";

const MIN_MS = 700; // shorter clips are usually an accidental click
const MIN_LEVEL = 0.02; // peak RMS (0..1) below this is silence or a muted mic
const MAX_MS = 60_000;

function pickMime(): string | undefined {
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];
  return candidates.find((m) => typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(m));
}

export function useVoice(onText: (text: string) => void) {
  const [state, setState] = useState<VoiceState>("idle");
  const [level, setLevel] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const recorder = useRef<MediaRecorder | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const ctx = useRef<AudioContext | null>(null);
  const raf = useRef<number | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const chunks = useRef<Blob[]>([]);
  const peak = useRef(0);
  const startedAt = useRef(0);
  const cancelled = useRef(false);

  const cleanup = useCallback(() => {
    if (raf.current) cancelAnimationFrame(raf.current);
    if (timer.current) clearTimeout(timer.current);
    raf.current = null;
    timer.current = null;
    stream.current?.getTracks().forEach((t) => t.stop());
    stream.current = null;
    void ctx.current?.close().catch(() => undefined);
    ctx.current = null;
    setLevel(0);
  }, []);

  useEffect(() => cleanup, [cleanup]);

  const finish = useCallback(
    async (mime: string) => {
      const duration = Date.now() - startedAt.current;
      const blob = new Blob(chunks.current, { type: mime });
      chunks.current = [];
      cleanup();
      if (cancelled.current) {
        setState("idle");
        return;
      }
      if (duration < MIN_MS) {
        setError("That was too short. Click the mic, speak, then click again.");
        setState("idle");
        return;
      }
      if (peak.current < MIN_LEVEL) {
        setError("I couldn't hear anything. Check that the right microphone is selected and not muted.");
        setState("idle");
        return;
      }
      setState("transcribing");
      try {
        const form = new FormData();
        form.set("audio", blob, `voice.${mime.includes("mp4") ? "m4a" : mime.includes("ogg") ? "ogg" : "webm"}`);
        const res = await fetch("/api/transcribe", { method: "POST", body: form });
        const data = (await res.json()) as { text?: string; error?: string; reason?: string };
        if (!res.ok) throw new Error(data.error ?? "Transcription failed.");
        if (!data.text) setError("I didn't catch any words. Try again a little closer to the mic.");
        else onText(data.text);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Transcription failed.");
      } finally {
        setState("idle");
      }
    },
    [cleanup, onText],
  );

  const start = useCallback(async () => {
    setError(null);
    cancelled.current = false;
    if (!window.isSecureContext) {
      setError("The microphone only works on HTTPS or http://localhost. Open the app from one of those addresses.");
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setError("This browser does not support audio recording.");
      return;
    }
    try {
      const media = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
      stream.current = media;

      // Level meter, also used to reject silent recordings before they cost an API call.
      const AC = window.AudioContext ?? (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const audioCtx = new AC();
      ctx.current = audioCtx;
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 1024;
      audioCtx.createMediaStreamSource(media).connect(analyser);
      const buf = new Uint8Array(analyser.fftSize);
      peak.current = 0;
      const tick = () => {
        analyser.getByteTimeDomainData(buf);
        let sum = 0;
        for (const v of buf) sum += ((v - 128) / 128) ** 2;
        const rms = Math.sqrt(sum / buf.length);
        peak.current = Math.max(peak.current, rms);
        setLevel(Math.min(1, rms * 6));
        raf.current = requestAnimationFrame(tick);
      };
      tick();

      const mime = pickMime();
      const rec = new MediaRecorder(media, mime ? { mimeType: mime } : undefined);
      recorder.current = rec;
      chunks.current = [];
      rec.ondataavailable = (e) => e.data.size && chunks.current.push(e.data);
      rec.onstop = () => void finish(rec.mimeType || mime || "audio/webm");
      startedAt.current = Date.now();
      rec.start(250);
      setState("recording");
      timer.current = setTimeout(() => rec.state === "recording" && rec.stop(), MAX_MS);
    } catch (err) {
      cleanup();
      const name = err instanceof DOMException ? err.name : "";
      setError(
        name === "NotAllowedError" || name === "SecurityError"
          ? "Microphone permission was denied. Allow it from the lock icon in the address bar, then try again."
          : name === "NotFoundError"
            ? "No microphone was found on this device."
            : "Could not start the microphone.",
      );
      setState("idle");
    }
  }, [cleanup, finish]);

  const stop = useCallback(() => {
    if (recorder.current?.state === "recording") recorder.current.stop();
  }, []);

  const cancel = useCallback(() => {
    cancelled.current = true;
    if (recorder.current?.state === "recording") recorder.current.stop();
    else cleanup();
    setState("idle");
  }, [cleanup]);

  return { state, level, error, clearError: () => setError(null), start, stop, cancel };
}
