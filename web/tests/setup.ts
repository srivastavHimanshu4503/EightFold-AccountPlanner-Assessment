/**
 * Runs before every test file. Points all runtime storage at a throwaway directory and removes any
 * real credentials from the environment, so a test can never touch your data or call a paid API.
 */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";

process.env.DATA_DIR = fs.mkdtempSync(path.join(os.tmpdir(), "planner-test-"));
process.env.AUTH_SECRET = "test-secret-test-secret-test-secret";

for (const k of [
  "GROQ_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "NVIDIA_API_KEY", "SERP_API_KEY", "SERPAPI_API_KEY",
  "EXA_API_KEY", "BRAVE_API_KEY", "BRAVE_SEARCH_API_KEY", "SEARCH_PROVIDERS", "TAVILY_API_KEY", "ACCESS_PASSWORD", "FAST_ORDER", "DEEP_ORDER", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY",
]) {
  delete process.env[k];
}
process.env.LANGSMITH_TRACING = "false";
process.env.LANGCHAIN_TRACING_V2 = "false";