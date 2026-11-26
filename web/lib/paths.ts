import path from "node:path";

/** Where runtime files live (SQLite databases, the signing key). Mount this as a volume in Docker. */
export const DATA_DIR = process.env.DATA_DIR?.trim() || path.join(process.cwd(), "data");