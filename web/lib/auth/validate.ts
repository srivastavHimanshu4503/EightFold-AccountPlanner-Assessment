/** Input rules for sign-up and sign-in. Pure, so the exact rules are easy to test. */

export const PASSWORD_MIN = 10;
export const PASSWORD_MAX = 128;

/** Lowercased and trimmed, or null when it is not a plausible address. Accounts are looked up by this form. */
export function normalizeEmail(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const email = raw.trim().toLowerCase();
  if (email.length < 6 || email.length > 254) return null;
  const at = email.indexOf("@");
  if (at < 1 || at !== email.lastIndexOf("@")) return null;
  const [local, domain] = [email.slice(0, at), email.slice(at + 1)];
  if (local.length > 64 || !domain.includes(".")) return null;
  // No whitespace, control characters, quotes, angle brackets or commas anywhere.
  if (/[\s\u0000-\u001f\u007f"'<>(),;:\\]/.test(email)) return null;
  if (domain.startsWith(".") || domain.endsWith(".") || domain.includes("..") || domain.startsWith("-")) return null;
  if (domain.split(".").some((label) => label.length === 0 || label.length > 63)) return null;
  return email;
}

/** Passwords people actually use that are long enough to pass the length rule. */
const COMMON = new Set([
  "password12", "password123", "password1234", "passw0rd123", "1234567890", "12345678910", "123456789012",
  "qwertyuiop", "qwerty12345", "qwerty123456", "1q2w3e4r5t", "abcdefghij", "abcd123456", "iloveyou12",
  "iloveyou123", "welcome123", "welcome1234", "letmein1234", "administrator", "changeme123", "admin12345",
  "admin123456", "monkey12345", "dragon12345", "football123", "baseball123", "trustno1234", "0123456789",
]);

/** A message for the person, or null when the password is acceptable. */
export function passwordProblem(password: unknown, email?: string): string | null {
  if (typeof password !== "string") return "Enter a password.";
  if (password.length < PASSWORD_MIN) return `Use at least ${PASSWORD_MIN} characters.`;
  if (password.length > PASSWORD_MAX) return `Use at most ${PASSWORD_MAX} characters.`;
  const lower = password.toLowerCase();
  if (COMMON.has(lower)) return "That password is too common. Choose something less guessable.";
  if (/^(.)\1+$/.test(password)) return "That password is too repetitive. Choose something less guessable.";
  if (email) {
    const local = email.split("@")[0].toLowerCase();
    if (lower === email.toLowerCase() || (local.length >= 4 && lower === local)) return "The password should not be your email address.";
  }
  return null;
}
