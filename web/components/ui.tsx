"use client";

import clsx, { type ClassValue } from "clsx";
import { Loader2 } from "lucide-react";
import type { ButtonHTMLAttributes, HTMLAttributes, ReactNode } from "react";

export const cn = (...v: ClassValue[]) => clsx(v);

type Variant = "primary" | "secondary" | "ghost" | "danger";
type Size = "sm" | "md" | "icon";

/** Flat controls: no glow, no gradient. Cobalt is reserved for the primary action. */
export function Button({
  variant = "secondary",
  size = "md",
  loading,
  className,
  children,
  disabled,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: Size; loading?: boolean }) {
  return (
    <button
      {...rest}
      disabled={disabled || loading}
      className={cn(
        "inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg text-sm font-medium transition-colors",
        "disabled:cursor-not-allowed disabled:opacity-50",
        size === "sm" && "h-8 px-3",
        size === "md" && "h-9 px-4",
        size === "icon" && "size-9",
        variant === "primary" && "bg-primary text-primary-foreground hover:bg-cobalt-hover",
        variant === "secondary" && "border bg-card text-foreground hover:bg-muted",
        variant === "ghost" && "text-muted-foreground hover:bg-muted hover:text-foreground",
        variant === "danger" && "border border-danger/40 text-danger hover:bg-danger/10",
        className,
      )}
    >
      {loading ? <Loader2 className="size-4 animate-spin" aria-hidden /> : null}
      {children}
    </button>
  );
}

/** The bordered white surface that the workspace is built from. Do not nest one inside another; use Panel. */
export function Card({ className, children, ...rest }: HTMLAttributes<HTMLDivElement>) {
  return (
    <div {...rest} className={cn("rounded-xl border bg-card text-card-foreground shadow-surface", className)}>
      {children}
    </div>
  );
}

/** A section inside a card: separated by a hairline, not boxed. */
export function Panel({ className, children, ...rest }: HTMLAttributes<HTMLDivElement>) {
  return (
    <div {...rest} className={cn("border-t pt-5", className)}>
      {children}
    </div>
  );
}

export function Badge({
  tone = "neutral",
  children,
  className,
  title,
}: {
  tone?: "neutral" | "success" | "warning" | "danger" | "primary";
  children: ReactNode;
  className?: string;
  title?: string;
}) {
  return (
    <span
      title={title}
      className={cn(
        "inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium leading-4 tabular-nums",
        tone === "neutral" && "bg-muted text-[#475569]",
        tone === "primary" && "bg-accent text-accent-foreground",
        tone === "success" && "bg-edge-bg text-edge",
        tone === "warning" && "bg-[#FEF3C7] text-[#92400E]",
        tone === "danger" && "bg-[#FEE2E2] text-danger",
        className,
      )}
    >
      {children}
    </span>
  );
}

/** Green is kept for Edge and positive deltas, so confidence reads high = cobalt, medium = slate, low = red. */
export const levelTone = (l: "HIGH" | "MEDIUM" | "LOW") => (l === "HIGH" ? "primary" : l === "MEDIUM" ? "neutral" : "danger");

export function Spinner({ className }: { className?: string }) {
  return <Loader2 className={cn("size-4 animate-spin", className)} aria-label="Loading" />;
}
