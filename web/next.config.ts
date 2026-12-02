import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // The Docker build sets BUILD_STANDALONE=1 to emit a minimal self-contained server. It is off by
  // default so `npm start` keeps working (Next warns that `next start` and standalone do not mix).
  ...(process.env.BUILD_STANDALONE === "1" ? { output: "standalone" as const } : {}),
  // Native / filesystem-heavy packages must not be bundled into route handlers.
  serverExternalPackages: [
    "better-sqlite3",
    "pg",
    "@langchain/langgraph-checkpoint-postgres",
    "pdfkit",
    "fontkit",
    "pptxgenjs",
    "yahoo-finance2",
    "linkedom",
  ],
  // A share link's token is its only credential: keep it out of shared caches, search engines and the Referer header
  // sent when a reader clicks through to a source.
  async headers() {
    return [
      {
        source: "/s/:path*",
        headers: [
          { key: "Referrer-Policy", value: "no-referrer" },
          { key: "X-Robots-Tag", value: "noindex, nofollow" },
          { key: "Cache-Control", value: "private, no-store" },
        ],
      },
    ];
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
