# Account Planner (Next.js + LangGraph)

A single Next.js app (no separate backend, no CORS) with a **LangGraph.js research agent**, live charts and PDF / PowerPoint / Markdown export. It replaces the Chainlit UI in the parent folder; that app is untouched.

## Run it

```bash
cd web
npm install
cp .env.example .env.local     # then add at least one LLM key
npm run dev                    # http://localhost:3000
```

Production without Docker: `npm run build && npm start`. Requires Node 22+ (the SQLite driver needs it).

## Run with Docker

```bash
cp .env.example .env.local          # add your keys; also set ACCESS_PASSWORD (see below)
docker compose up --build           # http://localhost:3000
```

- The image is a multi-stage build that runs as the unprivileged `node` user. Secrets are never baked in: they come from `.env.local` at run time.
- Saved plans, agent memory and the cookie-signing key live in the `/data` volume (`planner-data` in the compose file), so they survive restarts and rebuilds. Back that volume up if the plans matter.
- `GET /api/healthz` is the open liveness probe the image's `HEALTHCHECK` uses. It returns `{"ok":true}` and nothing else.
- The build installs Python and a C++ toolchain in a throwaway stage only, because `better-sqlite3` is compiled when no prebuilt binary matches. The final image does not contain them.
- With the default SQLite storage, run one container per volume: SQLite does not support several servers writing to the same files. To run several instances, use Postgres (next section).
- Behind a reverse proxy, forward `Host`/`X-Forwarded-Host` and `X-Forwarded-Proto` so redirects and the `Secure` cookie flag are right, and terminate TLS there (the microphone needs HTTPS).

## Run on Postgres (several instances)

By default plans and the agent's conversation memory are SQLite files under `DATA_DIR`. Set `DATABASE_URL` and both move to Postgres, so any number of instances can serve the same users.

```bash
POSTGRES_PASSWORD=<letters and digits> AUTH_SECRET=<20+ random characters> \
  docker compose -f docker-compose.yml -f docker-compose.postgres.yml up --build
```

Without Docker, set `DATABASE_URL=postgresql://user:pass@host:5432/db` (add `?sslmode=require` for a hosted database) and `AUTH_SECRET` in `.env.local`. Tables are created on first start, and instances starting together do not race (a Postgres advisory lock serialises setup). `PG_POOL_MAX` (default 10) sets connections per instance, so keep instances × `PG_POOL_MAX` below the server's `max_connections`.

- **`AUTH_SECRET` is required with Postgres and must be the same on every instance.** It signs the cookie that identifies each browser. With a key file per instance, a cookie issued by one instance would be rejected by another, and the app refuses to start without it.
- **Existing SQLite data is not migrated.** Switching starts with an empty plan list. Your SQLite files are untouched, so you can switch back. Plan ownership is tied to the cookie signing key, which would not carry over, so a copy would not make the old plans reachable.
- **Still per instance:** the chat rate limiter, the sign-in throttle, and the circuit breakers that skip a failing model or search provider. With N instances the effective rate limit is N times higher.
- `GET /api/health?probe=1` reports `storage: { backend, reachable }` and never includes the connection string.
- The same contract tests run against both backends. `TEST_DATABASE_URL=postgresql://... npm test` adds the Postgres store tests, and `TEST_BACKEND=postgres` as well runs the whole suite, including the agent graph, on Postgres. Use a database you do not mind writing to.

## Configure models

Set whichever keys you have. The agent skips providers that are not configured.

| Role | Used for | Default order | Env vars |
|------|----------|---------------|----------|
| **fast** | intent routing, query planning, critic, follow-up agent | Gemini, Groq, NVIDIA | `GOOGLE_API_KEY`, `GEMINI_MODEL` |
| **deep** | plan synthesis, section refinement, comparisons | NVIDIA (DeepSeek), Groq, Gemini | `NVIDIA_API_KEY`, `NVIDIA_MODEL`, `NVIDIA_BASE_URL` |
| fallback + speech | everything when others fail, Whisper voice input | Groq | `GROQ_API_KEY`, `GROQ_MODEL` |

Override the order with `FAST_ORDER` / `DEEP_ORDER` (for example `DEEP_ORDER=groq,nvidia`).

**Check your setup:** open `/api/health` for configuration, or `/api/health?probe=1` to send a tiny request to each provider. For NVIDIA the probe also lists the DeepSeek model IDs your key can call. Copy one into `NVIDIA_MODEL` if the default is not available to you.

**Two things to know**

- **Gemini 2.5 Flash is retired by Google on 2026-12-01** and requests are rerouted to `gemini-3.5-flash-lite`. It is the default because it was requested; set `GEMINI_MODEL` to a current model such as `gemini-3.5-flash-lite` to avoid the silent switch.
- **Groq's free tier allows about 8,000 tokens per minute.** The agent waits out short rate limits and falls back to another provider when it can, but with Groq as the only provider a full research run can pause for several seconds. Adding a second provider removes this.

### Web search

| Provider | Key | Notes |
| --- | --- | --- |
| Exa (default) | `EXA_API_KEY` | Free $10/month with no card. Returns page text with each result, so the scraper often skips a fetch. Uses `type: "lite"`. Exa's older `fast` and `instant` types are deprecated aliases. |
| Brave Search | `BRAVE_API_KEY` | Paid, about $5 per 1000 requests, no free tier. |
| SerpAPI (legacy) | `SERP_API_KEY` | Used only if set, so existing keys keep working. |
| DuckDuckGo | none | Always the last resort. Slower and rate limited. |

Providers run in the order `exa, brave, serpapi, duckduckgo`, skipping any without a key. A provider that fails repeatedly is skipped for a while (circuit breaker). Change the order with `SEARCH_PROVIDERS=brave,exa`. `/api/health` shows the order and each provider's state.

Why Exa first: in AIMultiple's independent search API benchmark (10 Nov 2026) it had the best accuracy among the providers tested (82.6%) at about 0.47 s median latency, and Tavily scored lowest, which is why Tavily was removed. Exa and Brave are tested here against local stubs of their documented APIs. They have not been run against the live services.

## Why this confidence?

Click a section's confidence badge to see the model's reasoning and the evidence behind it: the cited sources with their kinds, and how many distinct sites they come from. A warning icon on the badge means the evidence looks thin for the level, for example HIGH resting on one site or a rating with no cited sources. The level itself is still the model's judgement. A public company's financial snapshot is shown as verified market data.

## What changed since the last plan

When a plan has an earlier version, a **Changes** tab appears next to Plan and Charts. Each section update keeps the version it replaces. A plan researched fresh for a company you already have is compared with your most recent earlier plan for that company.

It lists new, removed and changed facts per section, verified figures (revenue, market cap, annual revenue), confidence moves, score moves of a point or more, new or dropped sources, warnings and a changed goal. Items are matched by shared words, and a pair counts as changed only when the wording differs a lot or a number differs, so small rewording is ignored. A larger rewrite still shows up, because the model words the same facts differently from run to run. For that reason the tab leads with **evidence**: new sources plus changed verified figures. That is the number on the tab badge, and the one to trust. The wording differences are listed separately. Citation numbers are ignored because they shift between versions. The comparison runs on request from saved data (`GET /api/plans/:id/changes`), so it costs no model calls. Plans saved before this feature have no history until they are updated once.

## Scheduled re-research

A plan can be re-researched automatically (daily, weekly or monthly, up to 5 plans per browser). A refresh runs the whole agent again and saves the result as the **next version of the same plan**, so the Changes tab shows what moved. It runs on the plan's own conversation, so later follow-ups and section updates build on the refreshed plan.

The server does not run its own timer. That would fire once per instance, and stop when the server stops. Instead an external scheduler calls one endpoint:

```bash
# .env.local:  CRON_SECRET=<16+ random characters>   (CRON_BATCH=1..5, default 1)
curl -X POST https://your-host/api/cron/refresh -H "Authorization: Bearer $CRON_SECRET"
# {"claimed":1,"refreshed":1,"failed":0,"results":[{"planId":"...","company":"Notion","ok":true,"version":2,"changes":3}]}
```

Call it every 15 to 60 minutes (cron, GitHub Actions `schedule`, or your platform's scheduler). Each call refreshes at most `CRON_BATCH` plans that are due, one after another, and a call takes minutes when something is due. Without `CRON_SECRET` the endpoint answers 503 and the schedule control is hidden.

- **Several instances are safe.** A plan being refreshed is leased, so two instances that are called at the same moment never refresh the same plan (Postgres uses `FOR UPDATE SKIP LOCKED`). If a run dies, the plan is picked up again after 30 minutes.
- **Failures do not loop.** A failed refresh is recorded with its reason and tried again one full interval later. A refresh also fails, leaving the plan untouched, when the web search returns nothing, so a plan is never replaced by one written from model memory.
- **Cost.** Every refresh uses model and search quota, as a manual run does. With Groq's free tier (8,000 tokens a minute, 200,000 a day) keep `CRON_BATCH=1` and few scheduled plans.
- **The password gate.** `ACCESS_PASSWORD` protects the whole app, but `/api/cron/*` is exempt because a scheduler has no browser cookie. That route is guarded by `CRON_SECRET` alone, and failed attempts are rate limited per IP. Use a long random secret and HTTPS.
- A schedule needs the plan's conversation. It refreshes on the same thread, so avoid chatting about that plan while a refresh is running.

## How the agent works

```
START → route ─┬─ NEW_COMPANY / SECTION_UPDATE → plan_queries ─┬→ search → scrape ─┐
               │                                               └→ financials ──────┤  (parallel)
               │              synthesize ← ────────────────────────────────────────┘
               │                  ↓
               │               critic ─┬─ weak sections → refine ─┐
               │                       └──────────────────────────┴→ visualize → finalize → END
               ├─ FOLLOWUP ──→ agent ⇄ tools (web_search, read_page, get_financials, get_plan_section) → END
               ├─ COMPARE  ──→ compare → END
               └─ OTHER    ──→ reply → END
```

- **State and memory:** `lib/agent/state.ts`. Conversation memory and the current plan persist per session in a checkpointer, so follow-ups and section updates survive a server restart: a SQLite file (`data/checkpoints.db`) by default, Postgres when `DATABASE_URL` is set.
- **Streaming:** nodes emit progress through `config.writer`; `/api/chat` forwards it as server-sent events, so the UI shows each step, its duration and which model ran it.
- **Verified numbers:** for listed companies, revenue, market cap, growth, margins and price history come from Yahoo Finance, not from the model. For private companies the plan says so, caps financial confidence at MEDIUM, and omits price and revenue charts.
- **Namesake listings are checked, not trusted.** Market data is looked up by company name, and unrelated companies share names (the software company Notion is private; "Notion VTec Berhad" is a Malaysian electronics maker). The closest listing name wins. If its name has extra words ("vtec", "berhad"), the data is kept only when the research confirms it: the sources use those words, the listing's website is one of the pages found, or one fast-model call judges that the listing's business matches what the sources describe. Anything unclear is treated as "not listed", because wrong figures shown as verified are worse than none. The run log says when market data was kept or ignored. The cost is that a real public company the sources describe too thinly can be shown as private, and a private company sharing its name with a tiny listing whose name has no extra words cannot be told apart.
- **Self-review:** a rule-based plus LLM critic flags vague or unsupported sections, and one refine pass rewrites them.
- **Charts** (`lib/charts/build.ts`, `components/Charts.tsx`): share price, revenue and net income, competitor radar (model estimates, labelled as such), market-cap comparison (real quotes), data confidence, source mix.

## Tracing with LangSmith (optional)

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` (see `.env.example`) and every agent run appears in LangSmith, with each model call, tool call, prompt, reply and timing. No code changes are needed; runs are named `account-planner` and tagged for filtering.

**Privacy:** a trace contains the visitor's message, scraped web text and the model's replies, and LangSmith stores it. Add `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true` to keep only structure and timings. Run metadata never includes the visitor's identity. This was not tested against a live LangSmith account (none was available); the setup follows the LangSmith documentation.

## Tests

```bash
npm test          # 370+ tests, about 5 seconds, no network or API keys needed (Postgres tests are skipped unless TEST_DATABASE_URL is set)
```

The suite runs the real LangGraph agent (routing, parallel research, synthesis, critic and refine, follow-up tools, compare) with only the model replies, web search and market data replaced. Provider fallback is tested against local servers that speak the OpenAI protocol. It also covers the cookie and password gate, owner scoping in SQLite, the SSRF guard, schema tolerance for messy model output, and PDF/PowerPoint/Markdown export with hostile text. Tests use a temporary data directory and strip real credentials from the environment, so they never touch your plans or spend money.

## Interface

The look follows `design.md` (Crisp Slate & Cobalt Executive): a slim dark rail for saved plans, a white top bar, the Agent Thread on the left and the Analysis Canvas on the right. The design tokens are the CSS variables at the top of `app/globals.css`; components use aliases of them, so a colour is changed in one place.

- **One Export menu** holds PDF, Slides, Markdown, CSV and JSON. It exports the saved plan, so it is disabled until there is one.
- **The model menu (`Groq ▾`) is a status menu.** Routing between Gemini, DeepSeek on NVIDIA and Groq is automatic, with fallback, so it shows which provider wrote the open plan, each provider's state, and where fast and deep tasks are going now. It does not switch providers.
- **System status** (gear at the bottom of the rail) shows the web search providers in order, storage, whether scheduled re-research is on, and the password gate. Sign out appears next to it when the gate is on.
- **Run steps** are shown while the agent works and hidden afterwards. The chevron in the Agent Thread header shows or hides them.
- **Comparisons** show key metrics with an Edge pill on the leading side and a Diff column (relative for money, percentage points for percentages), then a text comparison. Wide canvases show tables; narrow ones, including phones, show stacked cards.
- **Below 1024px** the rail becomes a drawer behind a 56px top bar, and an Analysis | Agent Thread switch replaces the two columns.
- The interface is light only. The design system defines one palette and no dark one.

## Project layout

```
app/                 pages and API routes (chat, plans, export, transcribe, health)
components/          React UI (workspace, thread, plan, charts, compare, menus)
design.md            the design system the UI follows (tokens, layout, anti-slop rules)
PRODUCT.md           what the product is for and who uses it
lib/agent/           LangGraph state, nodes, tools, graph
lib/llm/             multi-provider model layer with fallback and circuit breaker
lib/tools/           search, hardened page reader, Yahoo Finance
lib/export/          PDF (pdfkit), PPTX (pptxgenjs, native charts), Markdown
lib/charts/          chart data builders
assets/fonts/        DejaVu fonts so PDFs render curly quotes, €, ₹, → and similar
lib/identity.ts      per-browser owner cookie (signed)
lib/access.ts        optional shared-password gate (used by proxy.ts and every API route)
proxy.ts             redirects signed-out visitors to /login when the gate is on
Dockerfile           multi-stage image; docker-compose.yml runs it with a data volume
tests/               Vitest suite (agent graph, providers, security, storage, exports)
data/                SQLite files and secret.key, created at runtime (gitignored)
```

## Live plan streaming

While the model writes a new plan, each section appears in the results panel as soon as it is finished, instead of everything appearing at the end. The model's JSON reply is read incrementally (`lib/llm/partial-json.ts`); a section is shown only once its value is complete and can no longer change. Each section is cleaned exactly like the final plan (same schema, same citation normalisation, and the verified market-data line for listed companies) before it is sent.

- The draft is display-only. Nothing is saved, and export, refresh and save controls stay off, until the finished plan has been validated and stored.
- If the model provider fails partway, the browser is told to discard the draft and the next provider starts from scratch (`partial_reset`).
- Stopping a run, an error, or a lost connection always clears the draft.
- Only the first full plan streams. Updating one section replaces text already on screen, so it is applied in one step.
- Streaming is a display feature; the final plan is validated as a whole, so a streamed section can still change if the final check repairs it.

On a typical run the first section appears about a second into the model's answer, several seconds before it finishes.

## Exports

| Format | For | Notes |
|--------|-----|-------|
| PDF | Reading and sharing | Unicode-safe, with charts and clickable sources |
| PowerPoint | Presenting | Native, editable charts |
| Markdown | Docs and wikis | Tables, confidence, linked sources |
| CSV | Google Sheets, Excel, HubSpot, Salesforce import | One row per account, one column per plan field. Items inside a cell are separated by ` | `. UTF-8 with a byte order mark so Excel shows symbols correctly |
| JSON | Scripts and integrations | The full plan and chart data, with a `schemaVersion` |

Every plan value comes from a model or a scraped web page, so CSV cells that start with `=`, `+`, `-`, `@`, a tab or a carriage return get a leading apostrophe. That stops a spreadsheet from running them as formulas, at the cost of a visible apostrophe on the rare cell that genuinely starts with one of those characters. There is no direct Google Sheets or CRM push: that needs OAuth against your own account, so import the CSV instead.

## Security notes

- API keys are read only on the server and are never sent to the browser. `/api/health` returns booleans and model names only.
- Web pages and tool output are untrusted: they are wrapped in delimited data blocks, delimiter tags are stripped, and the system prompt tells the model not to follow instructions found in them.
- The page reader blocks non-http(s) URLs, credentials in URLs, localhost, private and link-local addresses (including cloud metadata), re-checks every redirect, and caps the response size.
- Chat input is validated (length, session id format) and rate limited per IP (`RATE_LIMIT_PER_MINUTE`, default 12). The limiter is in memory, so it applies per server instance.
- **Saved plans are private per browser.** Each browser gets a random owner id in a signed, httpOnly, SameSite=Lax cookie (`ap_uid`). Plans, exports and the agent's conversation memory are scoped to it, and another owner's plan answers `404` exactly like a missing one. Cross-site POST/DELETE requests are rejected. The signing key is generated on first run and stored in `data/secret.key`; set `AUTH_SECRET` (16+ characters) to use your own. It is required when running several server instances, and always required with `DATABASE_URL`.
- **Access password (recommended for any shared or public deployment).** Set `ACCESS_PASSWORD` and the whole app, pages and API, requires signing in. Unset, there is no gate, which suits local development. Sign-in sets a signed httpOnly cookie valid for 7 days; changing the password signs everyone out. Failed attempts are slowed and throttled (8 per minute per client and 60 per 15 minutes overall), and the `next` redirect only accepts same-site paths. The gate is enforced twice: by `proxy.ts` before routing and again inside every API handler, so it still holds if one layer is skipped. Use a long random password: it is one shared secret, not per-user accounts.
- **Per-browser privacy is not login.** Without `ACCESS_PASSWORD`, anyone who can reach the server can still use it and spend your API keys, and clearing cookies orphans that browser's saved plans. This is a shared password, not user accounts: everyone who knows it has the same access to the app and the same API budget, though each browser still sees only its own plans.

## Known limits

- PDF export uses DejaVu, which has no CJK glyphs; those characters become `?`.
- Voice input needs HTTPS or `http://localhost` (a browser rule) and a Groq key for Whisper.
- Competitor radar scores are model estimates, not measured data. The UI says so.
- Only USD-listed competitors appear in the market-cap chart. A competitor is matched to a listing only when the names are the same or differ by one word, so a name written very differently from its listing ("Meta" is fine, "Google" for Alphabet is not) can be missing from that chart.
