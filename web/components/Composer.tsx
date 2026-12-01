"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowUp, Loader2, Mic, Square, X } from "lucide-react";
import { useVoice } from "@/lib/client/useVoice";
import { Button, cn } from "./ui";

export function Composer({
  busy,
  onSend,
  onStop,
  voiceEnabled,
  hasPlan,
}: {
  busy: boolean;
  onSend: (text: string, voice?: boolean) => void;
  onStop: () => void;
  voiceEnabled: boolean;
  /** Once a plan is open the box is for follow-ups and refinements. */
  hasPlan: boolean;
}) {
  const [text, setText] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);

  const onVoiceText = useCallback((t: string) => onSend(t, true), [onSend]);
  const voice = useVoice(onVoiceText);
  const recording = voice.state === "recording";
  const transcribing = voice.state === "transcribing";

  // Auto-grow up to ~6 lines. Also re-measure when the box is resized or the placeholder changes, since a long
  // placeholder wraps differently at different widths.
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const fit = () => {
      el.style.height = "auto";
      el.style.height = `${Math.min(el.scrollHeight, 150)}px`;
    };
    fit();
    const ro = new ResizeObserver(fit);
    ro.observe(el);
    return () => ro.disconnect();
  }, [text, hasPlan, recording]);

  const submit = () => {
    const t = text.trim();
    if (!t || busy) return;
    onSend(t);
    setText("");
  };

  return (
    <div className="space-y-2">
      {voice.error && (
        <div role="alert" className="flex items-start gap-2 rounded-lg border border-warning/40 bg-warning/10 px-3 py-2 text-xs">
          <span className="flex-1">{voice.error}</span>
          <button type="button" onClick={voice.clearError} aria-label="Dismiss" className="text-muted-foreground hover:text-foreground">
            <X className="size-3.5" />
          </button>
        </div>
      )}
      <div className={cn("flex items-end gap-2 rounded-xl border bg-card p-3 shadow-surface transition-colors focus-within:border-primary", recording && "border-danger")}>
        {recording ? (
          <div className="flex min-h-9 flex-1 items-center gap-3 px-1 text-sm" role="status" aria-live="polite">
            <span className="pulse-dot size-2.5 rounded-full bg-danger" aria-hidden />
            <span>Listening… click the square to finish</span>
            <span className="ml-auto h-1.5 w-24 overflow-hidden rounded-full bg-muted" aria-hidden>
              <span className="block h-full rounded-full bg-primary transition-[width] duration-75" style={{ width: `${Math.round(voice.level * 100)}%` }} />
            </span>
          </div>
        ) : (
          <textarea
            ref={ref}
            value={text}
            rows={1}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                submit();
              }
            }}
            maxLength={2000}
            placeholder={transcribing ? "Transcribing…" : hasPlan ? "Ask a follow-up or refine the research…" : "Research a company, compare two, or ask a question"}
            aria-label="Message"
            disabled={transcribing}
            className="max-h-[150px] min-h-9 flex-1 resize-none bg-transparent px-1 py-2 text-sm text-foreground outline-none placeholder:text-muted-foreground"
          />
        )}

        {voiceEnabled && (
          <>
            {recording && (
              <Button variant="ghost" size="icon" onClick={voice.cancel} aria-label="Cancel recording" title="Cancel">
                <X className="size-4" />
              </Button>
            )}
            <Button
              variant={recording ? "danger" : "ghost"}
              size="icon"
              onClick={recording ? voice.stop : voice.start}
              disabled={busy || transcribing}
              aria-label={recording ? "Stop recording" : "Start voice input"}
              title={recording ? "Stop and send" : "Speak your request"}
            >
              {transcribing ? <Loader2 className="size-4 animate-spin" /> : recording ? <Square className="size-4 fill-current" /> : <Mic className="size-4" />}
            </Button>
          </>
        )}

        {busy ? (
          <Button variant="secondary" size="icon" onClick={onStop} aria-label="Stop the agent" title="Stop">
            <Square className="size-4 fill-current" />
          </Button>
        ) : (
          <Button variant="primary" size="icon" onClick={submit} disabled={!text.trim() || recording || transcribing} aria-label="Send message" title="Send (Enter)">
            <ArrowUp className="size-4" />
          </Button>
        )}
      </div>
    </div>
  );
}
