/**
 * The seller profile: what the person using the app sells. Every plan is written against it, so the plan says why
 * this product fits this account instead of describing the account in general.
 *
 * Client code must use `import type` from this file so zod is not bundled into the browser.
 */
import { z } from "zod";

const text = (max: number) => z.string().trim().max(max);
const list = (items: number, max: number) =>
  z
    .array(z.string().trim().max(max))
    .max(items)
    .transform((a) => [...new Set(a.filter(Boolean))]);

export const PROFILE_LIMITS = {
  company: 120,
  product: 600,
  idealCustomer: 300,
  problems: { items: 6, chars: 200 },
  differentiators: { items: 6, chars: 200 },
  competitors: { items: 8, chars: 80 },
  proof: { items: 4, chars: 240 },
} as const;

export const SellerProfileSchema = z.object({
  /** The seller's own company. */
  company: text(PROFILE_LIMITS.company).default(""),
  /** What they sell, in their words. The only required field. */
  product: text(PROFILE_LIMITS.product).min(10, "Describe what you sell in at least 10 characters."),
  /** Who they sell to: industry, size, buyer. */
  idealCustomer: text(PROFILE_LIMITS.idealCustomer).default(""),
  problems: list(PROFILE_LIMITS.problems.items, PROFILE_LIMITS.problems.chars).default([]),
  differentiators: list(PROFILE_LIMITS.differentiators.items, PROFILE_LIMITS.differentiators.chars).default([]),
  /** Vendors they usually compete with. The research looks for signs the account already uses one. */
  competitors: list(PROFILE_LIMITS.competitors.items, PROFILE_LIMITS.competitors.chars).default([]),
  /** Customer results they can cite (case studies, numbers). Used in outreach only as written here. */
  proof: list(PROFILE_LIMITS.proof.items, PROFILE_LIMITS.proof.chars).default([]),
});
export type SellerProfile = z.infer<typeof SellerProfileSchema>;

export { profileForPrompt, profileLabel } from "./profile-text";
