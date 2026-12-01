import path from "node:path";
import { defineConfig } from "vitest/config";

/**
 * End-to-end tests: the real built server, driven over HTTP. Run with `npm run test:e2e` (builds first).
 * Kept apart from the default config because they need `next build` output and take longer.
 */
export default defineConfig({
  resolve: { alias: { "@": path.resolve(__dirname) } },
  test: {
    environment: "node",
    include: ["tests/e2e/**/*.e2e.ts"],
    // Each file starts its own server on its own port and data directory, so files can run side by side.
    testTimeout: 60_000,
    hookTimeout: 120_000,
  },
});
