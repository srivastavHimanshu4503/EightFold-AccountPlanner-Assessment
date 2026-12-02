/** LangChain tools exposed to the follow-up agent. Results are wrapped as untrusted data. */
import { tool } from "@langchain/core/tools";
import { z } from "zod";
import { SECTION_KEYS, type AccountPlan } from "@/lib/schemas";
import { webSearch } from "@/lib/tools/search";
import { readPage } from "@/lib/tools/scrape";
import { financialFacts, getFinancials } from "@/lib/tools/finance";
import { sanitize } from "./sanitize";

const wrap = (body: string) => `<tool_result>\n${sanitize(body, 3500)}\n</tool_result>`;

export function makeTools(plan: AccountPlan | null) {
  const webSearchTool = tool(
    async ({ query, news }) => {
      const { hits, error } = await webSearch(query, { news });
      if (!hits.length) return wrap(`No results. ${error ?? ""}`);
      return wrap(
        hits
          .slice(0, 5)
          .map((h, i) => `${i + 1}. ${h.title}\n   ${h.url}\n   ${h.snippet}${h.date ? ` (${h.date})` : ""}`)
          .join("\n"),
      );
    },
    {
      name: "web_search",
      description: "Search the web for current information. Use for recent news, people, products, funding, or anything not in the plan.",
      schema: z.object({
        query: z.string().describe("Specific search query"),
        news: z.boolean().optional().describe("Set true to search recent news"),
      }),
    },
  );

  const readPageTool = tool(
    async ({ url }) => {
      try {
        const page = await readPage(url, 3000);
        return wrap(`${page.title}\n${page.url}\n\n${page.text}`);
      } catch (err) {
        return wrap(`Could not read page: ${err instanceof Error ? err.message : String(err)}`);
      }
    },
    {
      name: "read_page",
      description: "Fetch and read the text of a public web page URL returned by web_search.",
      schema: z.object({ url: z.string().describe("Absolute http(s) URL") }),
    },
  );

  const financialsTool = tool(
    async ({ company }) => {
      const fin = await getFinancials(company);
      return wrap(financialFacts(fin));
    },
    {
      name: "get_financials",
      description: "Get verified market data (market cap, revenue, growth, margins, employees) for a publicly traded company.",
      schema: z.object({ company: z.string().describe("Company name") }),
    },
  );

  const planSectionTool = tool(
    async ({ section }) => {
      if (!plan) return wrap("There is no account plan yet.");
      const key = SECTION_KEYS.find((k) => k === section);
      if (!key) return wrap(`Unknown section. Valid: ${SECTION_KEYS.join(", ")}`);
      return wrap(JSON.stringify({ [key]: plan[key], confidence: plan.confidence?.[key] }, null, 1));
    },
    {
      name: "get_plan_section",
      description: "Read one section of the current account plan.",
      schema: z.object({ section: z.enum(SECTION_KEYS) }),
    },
  );

  return [webSearchTool, readPageTool, financialsTool, planSectionTool];
}
