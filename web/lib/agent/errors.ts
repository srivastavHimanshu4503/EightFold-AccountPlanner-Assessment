/**
 * An error whose message is written for the end user and is safe to show as-is, as opposed to an
 * internal failure (provider outage, bug) which the API replaces with a generic message.
 */
export class UserFacingError extends Error {
  readonly userFacing = true;
  constructor(message: string) {
    super(message);
    this.name = "UserFacingError";
  }
}

export const isUserFacing = (err: unknown): err is UserFacingError =>
  !!err && typeof err === "object" && (err as { userFacing?: unknown }).userFacing === true;