/** Share links. Kept apart from the routes so the page, the PDF route and the proxy agree on what a token looks like. */

/** 32 random bytes, base64url: 43 characters. Anything else is not a token and is never looked up. */
export const isShareToken = (s: string) => /^[A-Za-z0-9_-]{43}$/.test(s);

/** Paths a share link opens. They are reachable without the shared password or an account: the token is the credential. */
export const isSharePath = (p: string) => /^\/s\/[A-Za-z0-9_-]{43}(?:\/pdf)?$/.test(p);
