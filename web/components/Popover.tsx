"use client";

import { useCallback, useEffect, useId, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { ChevronDown } from "lucide-react";
import { cn } from "./ui";

/**
 * A button that opens a floating panel. Closes on Escape, outside click, or choosing an item, and returns focus to
 * the button. With `menu`, the panel is a real menu: items are `role="menuitem"` and arrow keys move between them.
 */
export function Popover({
  label,
  leading,
  children,
  menu = false,
  align = "end",
  up = false,
  disabled = false,
  title,
  className,
  panelClassName,
  icon,
  triggerClassName,
}: {
  /** Visible label on the button. */
  label?: ReactNode;
  leading?: ReactNode;
  /** Receives `close` so an item can dismiss the panel. */
  children: (api: { close: () => void }) => ReactNode;
  menu?: boolean;
  align?: "start" | "end";
  /** Open above the button (for the bottom of the sidebar). */
  up?: boolean;
  disabled?: boolean;
  title?: string;
  className?: string;
  panelClassName?: string;
  /** Show an icon-only button (with `title` as its name) instead of the bordered "label ▾" button. */
  icon?: ReactNode;
  triggerClassName?: string;
}) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const id = useId();

  // Closing by keyboard or by choosing an item hands focus back to the button; an outside click does not.
  const [restoreFocus, setRestoreFocus] = useState(0);
  const close = useCallback(() => {
    setOpen(false);
    setRestoreFocus((n) => n + 1);
  }, []);
  useEffect(() => {
    if (restoreFocus > 0) button.current?.focus();
  }, [restoreFocus]);

  useEffect(() => {
    if (!open) return;
    const onDown = (e: MouseEvent | TouchEvent) => {
      if (root.current && !root.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("touchstart", onDown);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("touchstart", onDown);
    };
  }, [open]);

  // Move focus into a menu when it opens.
  useEffect(() => {
    if (open && menu) panel.current?.querySelector<HTMLElement>('[role="menuitem"]:not([disabled])')?.focus();
  }, [open, menu]);

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key === "Escape" && open) {
      e.stopPropagation();
      close();
      return;
    }
    if (!menu || !open) return;
    const items = [...(panel.current?.querySelectorAll<HTMLElement>('[role="menuitem"]:not([disabled])') ?? [])];
    const i = items.indexOf(document.activeElement as HTMLElement);
    const go = (n: number) => {
      e.preventDefault();
      items[(n + items.length) % items.length]?.focus();
    };
    if (e.key === "ArrowDown") go(i + 1);
    else if (e.key === "ArrowUp") go(i - 1);
    else if (e.key === "Home") go(0);
    else if (e.key === "End") go(items.length - 1);
    else if (e.key === "Tab") setOpen(false);
  };

  return (
    <div ref={root} className={cn("relative", className)} onKeyDown={onKeyDown}>
      <button
        type="button"
        ref={button}
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        aria-haspopup={menu ? "menu" : "dialog"}
        aria-controls={open ? id : undefined}
        aria-label={icon ? title : undefined}
        title={title}
        disabled={disabled}
        className={
          triggerClassName ??
          "inline-flex h-9 items-center gap-2 rounded-lg border bg-card px-3 text-sm font-medium text-foreground transition-colors hover:bg-muted disabled:cursor-not-allowed disabled:opacity-50"
        }
      >
        {icon ?? (
          <>
            {leading}
            {label}
            <ChevronDown className={cn("size-4 text-muted-foreground transition-transform", open && "rotate-180")} aria-hidden />
          </>
        )}
      </button>
      {open && (
        <div
          ref={panel}
          id={id}
          role={menu ? "menu" : "dialog"}
          aria-label={menu && typeof label === "string" ? label : title}
          className={cn(
            "absolute z-50 min-w-48 rounded-lg border bg-card p-1 text-sm text-card-foreground shadow-pop",
            up ? "bottom-full mb-2" : "top-full mt-2",
            align === "end" ? "right-0" : "left-0",
            panelClassName,
          )}
        >
          {children({ close })}
        </div>
      )}
    </div>
  );
}
