import path from "node:path";
import { defineConfig } from "vitest/config";

export default defineConfig({
  resolve: { alias: { "@": path.resolve(__dirname) } },
  test: {
    environment: "node",
    include: ["tests/**/*.test.ts"],
    setupFiles: ["tests/setup.ts"],
    // Each test file gets its own module registry, so per-file temp data directories stay isolated.
    isolate: true,
    testTimeout: 20_000,
    coverage: {
      provider: "v8",
      include: ["lib/**/*.ts", "app/api/**/*.ts", "proxy.ts"],
      reporter: ["text-summary", "text", "html"],
      reportsDirectory: "coverage",
      // A floor, not a goal: it fails the run if coverage drops well below where it is now (78% / 73%).
      // The Postgres store is only exercised when TEST_DATABASE_URL is set, so it counts as 0% in a plain run.
      thresholds: {
        statements: 70,
        branches: 65,
        functions: 70,
        lines: 70,
        "lib/auth/**": { statements: 95, branches: 90, functions: 95, lines: 95 },
      },
    },
  },
});

