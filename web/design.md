# Account Planner — Design System & UI Specification (`design.md`)

> **Theme:** Crisp Slate & Cobalt Executive (Option 3 — PitchBook / Ramp / Linear Inspired)
> **Visual Source of Truth:** Approved Option 3 Crisp Slate & Cobalt Executive mockup.
> **Anti-Slop Policy:** Strictly **no** neon gradients, **no** aurora/wave background graphics, **no** glowing buttons or heavy colored shadows, **no** sparkle (`✨`) icons, and **no** decorative icon boxes inside table rows.

---

## 1. Design Philosophy

1. **Disciplined Tonal Contrast:** Anchor navigation in a slim `#0F172A` deep-slate rail while keeping the research and reading workspace on a bright, low-fatigue `#F8FAFC` canvas with `#FFFFFF` elevated cards.
2. **Restrained Executive Color Grading:** Reserve `#2563EB` cobalt for primary actions (`+ New research`, active tab underline, recommendation left border) and `#047857` emerald strictly for `Edge` / positive delta indicators.
3. **Reduced Header & Action Noise:** Consolidate the 5 separate export buttons (`PDF`, `Slides`, `Markdown`, `CSV`, `JSON`) into one **`Export ▾`** menu and the 3-model pill strip into one **`Groq ▾`** model selector.
4. **Tabular Financial Precision:** Use `font-variant-numeric: tabular-nums` on all revenue, volume, valuation, and delta columns so comparisons scan cleanly down the page.

---

## 2. Design Tokens

```css
:root {
  /* Surfaces */
  --bg-canvas: #F8FAFC;            /* Cool executive workspace canvas */
  --bg-surface: #FFFFFF;           /* Primary cards & panels */
  --bg-surface-subtle: #F1F5F9;    /* Table headers & hover states */
  --bg-sidebar: #0F172A;           /* Slim deep-slate navigation rail */
  --bg-sidebar-active: #1E293B;    /* Active saved plan highlight */

  /* Borders & Elevation */
  --border-default: #E2E8F0;       /* Crisp 1px card & divider hairline */
  --border-subtle: #F1F5F9;        /* Table row separators */
  --shadow-card: 0 1px 2px rgba(15, 23, 42, 0.04);
  --shadow-popover: 0 8px 24px rgba(15, 23, 42, 0.08);

  /* Typography */
  --text-primary: #0F172A;
  --text-secondary: #334155;
  --text-muted: #64748B;
  --text-sidebar: #CBD5E1;
  --text-sidebar-muted: #94A3B8;

  /* Brand & Semantic Accents */
  --brand-cobalt: #2563EB;         /* + New research, active tab, callout bar */
  --brand-cobalt-hover: #1D4ED8;
  --brand-cobalt-tint: #EFF6FF;    /* Recommendation callout background */
  --edge-text: #047857;            /* Edge badge & positive YoY delta */
  --edge-bg: #D1FAE5;
  --negative-text: #B91C1C;        /* Negative bps / risk delta */

  /* Radii & Layout */
  --radius-card: 12px;
  --radius-control: 8px;
  --radius-pill: 9999px;
  --sidebar-width: 216px;
}
```

### Typography
- **UI Sans:** `Inter` (`400`, `500`, `600`, `700`)
- **Numeric / Metadata Mono:** `JetBrains Mono` (optional for `v1`, step timings, and numeric tables with `tabular-nums`)
- **Scale:**
  - Workspace Title (`Stripe · v1`): `20px–22px`, `font-weight: 700`, `tracking: -0.02em`
  - Comparison / Section H2 (`Stripe vs PayPal`): `18px`, `font-weight: 700`
  - Panel Header (`Agent Thread`, `Analysis Canvas`): `13px–14px`, `font-weight: 600`
  - Body & Brief Prose: `14px`, `line-height: 1.6`, `#334155`
  - Table Cells: `13.5px`, `line-height: 1.5`
  - Badges / Table Headers / Meta: `12px`, `font-weight: 500–600`

---

## 3. Restructured 3-Zone Layout Architecture

### Zone 1: Slim Deep-Slate Sidebar (`w-[216px] shrink-0 h-screen bg-[#0F172A] flex flex-col justify-between p-4`)
- **Top:** Clean `Account Planner` geometric mark + wordmark.
- **Primary Action:** Solid `#2563EB` **`+ New research`** button (`h-9 rounded-lg font-medium text-white`, flat — no glow).
- **Saved Plans List:** Muted `Saved Plans` section label (`11px uppercase tracking-wider text-[#94A3B8]`), vertical list (`Stripe` active with `#1E293B` highlight, `PayPal`, `Adyen`, `Klarna`, etc.).
- **Bottom Utility Bar:** Subtle top border (`#1E293B`) with 3 clean icon actions (`Settings`, `History`, `Profile`) — no "Upgrade to Pro" promotional clutter.

### Zone 2: Unified Workspace Header (`h-14 bg-white border-b border-[#E2E8F0] px-6 flex items-center justify-between`)
- **Left:** Active account title (`Stripe · v1`) + clean muted pill (`12 sources`, `bg-[#F1F5F9] text-[#475569]`).
- **Right:**
  - **Model Switcher Dropdown (`Groq ▾`):** Compact bordered button (`bg-white border border-[#E2E8F0] rounded-lg px-3 py-1.5 text-sm`) opening a clean menu for `Gemini`, `DeepSeek · NVIDIA`, and `Groq` (showing active green status dot).
  - **Consolidated Export Menu (`Export ▾`):** Single bordered dropdown button housing `PDF`, `Slides`, `Markdown`, `CSV`, and `JSON` exports cleanly in one popover.
  - Optional theme toggle icon if light/dark switching is supported.

### Zone 3: 2-Column Workspace Body (`flex-1 min-h-0 grid grid-cols-1 lg:grid-cols-12 gap-5 p-5 overflow-hidden`)

#### A. Left Column — `Agent Thread` (`lg:col-span-4 flex flex-col gap-4 h-full min-h-0`)
- **Top Collapsible Card (`bg-white rounded-xl border border-[#E2E8F0] flex-1 min-h-0 flex flex-col`):**
  - Header: `Agent Thread` + collapse chevron (`▾`) and run summary (`10 steps · 68.4s · Groq`).
  - Body (`overflow-y-auto p-4`): Clean vertical step timeline with thin `#E2E8F0` connector line, subtle `#334155` / `#2563EB` status dots, concise step summaries, and user prompt bubbles (`bg-[#F1F5F9] rounded-lg p-3 text-sm`).
- **Bottom Follow-Up Composer (`bg-white rounded-xl border border-[#E2E8F0] p-3`):**
  - Clean borderless textarea (`Ask follow-up or refine research...`), attachment/mic icon if needed, and crisp `#2563EB` send arrow button.

#### B. Right Column — `Analysis Canvas` (`lg:col-span-8 bg-white rounded-xl border border-[#E2E8F0] flex flex-col h-full min-h-0 overflow-hidden`)
- **Tab Strip (`px-6 border-b border-[#E2E8F0] flex items-center justify-between h-12 shrink-0`):**
  - Left label: `Analysis Canvas` (muted `13px font-medium text-[#64748B]`).
  - Right underline tabs: `Plan`, `Charts`, `Compare` (active tab uses `#2563EB` text and `2px` `#2563EB` bottom border).
- **Scrollable Content Body (`flex-1 overflow-y-auto p-6 space-y-6`):**
  1. **Title & Executive Brief:** Bold `Stripe vs PayPal` H2 + concise, readable 3–4 line summary (`max-w-[75ch]`).
  2. **Recommendation Callout (`bg-[#EFF6FF] border-l-4 border-[#2563EB] rounded-r-lg p-4`):** Clean cobalt-tinted verdict block (`Recommendation: ...`) with zero trophy/sparkle icons.
  3. **Structured Comparison Table:**
     - Columns: `Dimension` (or `Metric`), `Stripe (Est.)`, `PayPal`, and optional `Growth / Diff` delta column.
     - Header: Subtle `#F8FAFC` / `#FFFFFF` bottom border (`1px solid #E2E8F0`), `12px font-semibold text-[#475569]`.
     - Cells: Clean `14px` text, `tabular-nums` on figures, subtle `#D1FAE5` / `#047857` **`Edge`** pill inline beside the winning metric, and muted green (`+25% YoY`) / muted red (`-30 bps`) deltas.
     - **Zero** decorative icons in table rows.

---

## 4. Mobile & Tablet Responsive Rules (`< 1024px`)

- **Sidebar:** Collapse `#0F172A` rail into a `56px` dark top bar with hamburger drawer trigger.
- **Workspace Switcher:** Add a sticky 2-tab toggle (`Analysis` | `Agent Thread`) below the header on `< 1024px` so mobile users can read the full report first and switch to the agent chat with one tap.
- **Comparison Table:** Wrap in `overflow-x-auto` with sticky first `Dimension` column (or convert rows to clean stacked `Stripe` vs `PayPal` comparison cards on `< 640px`).

---

## 5. Implementation notes (added during the build)

- The tokens above are defined verbatim in `app/globals.css`. The Tailwind semantic names the components use (`bg-card`, `border`, `text-muted-foreground`, `bg-primary`, `bg-accent`, `text-success`, `text-danger`) alias them, so a colour changes in one place.
- The `Groq ▾` menu is a status menu: routing between Gemini, DeepSeek · NVIDIA and Groq is automatic, with fallback. It shows which provider wrote the open plan.
- The comparison table's `Diff` column is computed from the two companies' numbers (A relative to B). Text rows show `n/a`.
- Light theme only. No dark palette is defined by this spec.
