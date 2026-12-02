/**
 * Who may do what. One pure function, so the whole authorization model can be read, and tested, in one place.
 *
 * Two kinds of principal: a guest (a browser with no account) and a user (signed in, as a member or an admin).
 *
 * What this decides is the ACTION. Which plan an action applies to is decided by the database: every plan query is
 * scoped to the caller's owner id, so a plan that is not yours answers exactly like one that does not exist. An
 * administrator manages accounts but has no special access to other people's plans.
 */
import type { Role } from "@/lib/store/types";

export type Action =
  | "app:use" // read-only app status
  | "agent:run" // chat with the research agent (spends model quota)
  | "voice:transcribe"
  | "plan:list"
  | "plan:read"
  | "plan:write"
  | "plan:delete"
  | "plan:export"
  | "plan:schedule"
  | "plan:share" // make or end a read-only link to one of your plans
  | "profile:read" // what this visitor sells (guests have one too, like plans)
  | "profile:write"
  | "account:update" // change own password
  | "account:email" // see whether alerts can be emailed, and send yourself a test message
  | "admin:users:read"
  | "admin:users:write";

export interface Principal {
  kind: "guest" | "user";
  id: string;
  role?: Role;
}

export type Decision = { allow: true } | { allow: false; status: 401 | 403; error: string; signIn: boolean };

const ADMIN_ONLY: ReadonlySet<Action> = new Set(["admin:users:read", "admin:users:write"]);
const USER_ONLY: ReadonlySet<Action> = new Set(["account:update", "account:email", "admin:users:read", "admin:users:write"]);

export function authorize(p: Principal, action: Action, config: { requireAccount: boolean }): Decision {
  const signIn = { allow: false, status: 401, error: "Sign in required.", signIn: true } as const;

  if (p.kind === "guest" && (config.requireAccount || USER_ONLY.has(action))) return signIn;
  if (ADMIN_ONLY.has(action) && p.role !== "admin") {
    return { allow: false, status: 403, error: "You do not have permission to do that.", signIn: false };
  }
  return { allow: true };
}

/** Every action, for tests that walk the whole table. */
export const ACTIONS: readonly Action[] = [
  "app:use", "agent:run", "voice:transcribe", "plan:list", "plan:read", "plan:write", "plan:delete", "plan:export", "plan:schedule", "plan:share",
  "profile:read", "profile:write", "account:update", "account:email", "admin:users:read", "admin:users:write",
];
