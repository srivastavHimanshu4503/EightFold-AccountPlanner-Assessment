/**
 * Password hashing with scrypt (built into Node, memory-hard, no native module).
 *
 * A stored hash looks like  scrypt$N$r$p$salt$hash  and carries its own cost, so the cost can be raised later and
 * old hashes still verify.
 */
import crypto from "node:crypto";

const KEYLEN = 64;
const R = 8;
const P = 1;
const SALT_BYTES = 16;

/** 2^15 uses about 32 MB and roughly 60 ms. The tests use a much lower cost so the suite stays fast. */
const currentCost = () => (process.env.NODE_ENV === "test" ? 2 ** 10 : 2 ** 15);

const scryptAsync = (password: string, salt: Buffer, N: number, r: number, p: number): Promise<Buffer> =>
  new Promise((resolve, reject) => {
    crypto.scrypt(password, salt, KEYLEN, { N, r, p, maxmem: 256 * N * r }, (err, key) => (err ? reject(err) : resolve(key)));
  });

/** Unicode-equivalent spellings of the same password must hash the same. */
const normalise = (password: string) => password.normalize("NFKC");

export async function hashPassword(password: string): Promise<string> {
  const salt = crypto.randomBytes(SALT_BYTES);
  const N = currentCost();
  const key = await scryptAsync(normalise(password), salt, N, R, P);
  return `scrypt$${N}$${R}$${P}$${salt.toString("base64")}$${key.toString("base64")}`;
}

interface Parsed {
  N: number;
  r: number;
  p: number;
  salt: Buffer;
  key: Buffer;
}

function parse(stored: string): Parsed | null {
  const parts = stored.split("$");
  if (parts.length !== 6 || parts[0] !== "scrypt") return null;
  const [N, r, p] = [Number(parts[1]), Number(parts[2]), Number(parts[3])];
  // A hash comes from our own database, but bound the cost anyway so a corrupted value cannot exhaust memory.
  const power = Number.isInteger(N) && N >= 2 ** 10 && N <= 2 ** 20 && (N & (N - 1)) === 0;
  if (!power || !Number.isInteger(r) || r < 1 || r > 16 || !Number.isInteger(p) || p < 1 || p > 4) return null;
  const salt = Buffer.from(parts[4], "base64");
  const key = Buffer.from(parts[5], "base64");
  if (salt.length < 8 || key.length !== KEYLEN) return null;
  return { N, r, p, salt, key };
}

/** True when `password` matches `stored`. A malformed stored value is a mismatch, never an exception. */
export async function verifyPassword(password: string, stored: string): Promise<boolean> {
  const h = parse(stored);
  if (!h) return false;
  const key = await scryptAsync(normalise(password), h.salt, h.N, h.r, h.p);
  return key.length === h.key.length && crypto.timingSafeEqual(key, h.key);
}

let dummy: Promise<string> | undefined;
/**
 * Does the same work as a real check against a throwaway hash. Sign-in calls it for an unknown email, so the
 * response time does not reveal whether an account exists.
 */
export async function burnPasswordCheck(password: string): Promise<void> {
  dummy ??= hashPassword("not-a-real-account-password");
  await verifyPassword(password, await dummy);
}
