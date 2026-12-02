# Product

<!-- impeccable:product-schema 1 -->

<!-- Facts below were inferred from the codebase and the redesign brief (no interview round was available). They are marked "inferred" where the user did not state them. -->

## Platform

web

## Stack

Existing codebase: Next.js (App Router), React, Tailwind CSS v4, TypeScript. Recharts for charts. Fonts through `next/font`.

## Users

Inferred: enterprise sales and account-executive teams preparing for a named account. They work at a desk, usually in a browser at 1280px or wider, and need to read a research plan quickly, trust where its numbers came from, and hand it on as a document.

## Product Purpose

Account Planner is a LangGraph research agent. Given a company and the seller's goal it plans queries, searches the web, pulls market data, writes a nine-section account plan, reviews its own work, and builds charts. Success is a plan the seller can use in a meeting and export (PDF, slides, Markdown, CSV, JSON), with each section's confidence and sources visible.

## Positioning

Every claim in a plan carries a confidence level and linked sources, market figures for listed companies come from market data rather than the model, and the agent's steps are shown while it works.

## Operating Context

Operate surface. A conversation with the agent on one side, the resulting plan, charts, comparison, and change history on the other. Plans are private to their owner: a guest browser, or an account (email and password; members and administrators) so plans follow the person across devices. Several model providers (Gemini, DeepSeek on NVIDIA, Groq) are routed automatically with fallback. Optional scheduled re-research.

## Capabilities and Constraints

- Views: Plan, Outreach (fit, who to contact, discovery questions, first email, call opener, objections), Charts, Compare, and Changes (what changed since the previous version).
- Email alerts: "Email me" on a scheduled plan sends one email when a check finds new evidence (any SMTP provider; Brevo suggested).
- Meeting brief (Brief tab): one page, as a PDF or a read-only share link that needs no account. Run stats are measured, never estimated.
- Seller profile ("What you sell"): every plan and its outreach are written for the user's own product. Target user for this direction: a solo sales rep preparing for a meeting.
- Exports: PDF, Slides (PPTX), Markdown, CSV, JSON.
- Live streaming of plan sections and of agent steps; saved-plan switching; follow-up chat; voice input.
- Provider routing is automatic. There is no per-request provider choice.
- Accounts: sign-in at /signin, account page (change password), and an administrator page to add, disable and change the role of users. There is no email service, so no verification or password-reset mail.
- Light theme only after the redesign (the approved token set defines no dark palette).

## Brand Commitments

The approved "Crisp Slate & Cobalt Executive" system in `design.md`, with its anti-slop policy: no neon gradients, aurora graphics, glow, heavy coloured shadows, sparkle icons, upgrade cards, or decorative icon boxes in table rows.

## Evidence on Hand

Approved comp: Option 3 mockup supplied with the redesign brief (Stripe vs PayPal compare view). Its body text is garbled by the image generator; the layout, colours and component shapes are the contract, not the copy.

## Product Principles

- Show where numbers come from, and say when something is unconfirmed.
- Consolidate controls (one export menu, one provider menu) instead of surfacing every option at once.
- Numbers align and scan: tabular figures in every financial column.
- Never invent product facts or promotional content in the UI.

## Accessibility & Inclusion

Keyboard operable menus and tabs, visible focus, text contrast at least 4.5:1, no reliance on colour alone for Edge/risk, no horizontal page overflow on phones.
