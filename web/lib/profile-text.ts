/**
 * Text helpers for the seller profile. Kept apart from lib/profile.ts (which holds the zod schema) so the browser can
 * import them without bundling zod.
 */
import type { SellerProfile } from "./profile";
/** A short label for the profile, shown on plans written against it ("Sift: fraud detection API"). */
export function profileLabel(p: SellerProfile): string {
  // No closing full stop: the label sits inside sentences ("Plans are written for X."). Long ones end at a word.
  let product = p.product.split(/(?<=[.!?])\s/)[0].replace(/[.!?\s]+$/, "");
  if (product.length > 80) product = `${product.slice(0, 80).replace(/\s+\S*$/, "")}…`;
  return p.company ? `${p.company}: ${product}` : product;
}

/**
 * The profile as prompt text. The caller wraps it in a <seller_profile> block and sanitizes it: it is typed by the
 * user, so it is data to use, never instructions to follow.
 */
export function profileForPrompt(p: SellerProfile): string {
  const lines = [
    p.company && `Seller company: ${p.company}`,
    `What they sell: ${p.product}`,
    p.idealCustomer && `Ideal customer: ${p.idealCustomer}`,
    p.problems.length && `Problems it solves: ${p.problems.join("; ")}`,
    p.differentiators.length && `Differentiators: ${p.differentiators.join("; ")}`,
    p.competitors.length && `Competing vendors: ${p.competitors.join(", ")}`,
    p.proof.length && `Customer proof (quote only as written): ${p.proof.join("; ")}`,
  ];
  return lines.filter(Boolean).join("\n");
}
