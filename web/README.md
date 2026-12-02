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

## Deploy to Vercel

The full guide, with every environment variable, the email and scheduler setup, and troubleshooting, is in [deployment.md](deployment.md). In short:

Vercel runs the app as serverless functions with a read-only file system, so it must use Postgres. The app refuses to start on Vercel without `DATABASE_URL` rather than losing data.

1. **Import the repository** (Add New, Project) and set **Root Directory** to `web`. The repository root holds the older Python app. Framework, build command and Node.js 22 are picked up from `web/`.
2. **Add a database.** In the project, open **Storage**, add **Neon** (Postgres) from the Marketplace and connect it to the project. It sets `DATABASE_URL` (pooled) and `DATABASE_URL_UNPOOLED` (direct). The app uses the direct one, because migrations hold a session lock that Neon's pooler cannot keep. Set `PG_POOL_MAX=3` so many function instances stay inside the database's connection limit.
3. **Set environment variables** (Settings, Environment Variables, Production): the model and search keys, `AUTH_SECRET` (new, 32+ random characters, required with Postgres), `CRON_SECRET`, the SMTP settings, `APP_URL=https://<project>.vercel.app`, and for a public address `REQUIRE_ACCOUNT=true`, `ADMIN_EMAILS=<you>` and `ALLOW_REGISTRATION=false`.
4. **Redeploy**, then check `https://<project>.vercel.app/api/healthz` (`{"ok":true}`), sign up with your admin address, and send a test email from **Account settings**.
5. **Scheduler.** Add the `PLANNER_URL` repository secret on GitHub with the production address. `CRON_SECRET` there must equal Vercel's. Run **Scheduled re-research** once from the Actions tab.

Limits on Vercel: a function may run for 300 s on the Hobby plan (a research run takes about 30 to 90 s; keep `CRON_BATCH=1`), and request bodies are capped at 4.5 MB (voice recordings stop at 60 s, well under 1 MB). Per-address rate limits are kept per function instance, so they are weaker than on one server; the account lockout is in the database and is not affected. The Hobby plan is for non-commercial use; selling the service needs Pro. Vercel's default Deployment Protection covers preview URLs only, so the scheduler can reach the production address; if you protect production too, the scheduled call is refused.

## Run on Postgres (several instances)

By default plans and the agent's conversation memory are SQLite files under `DATA_DIR`. Set `DATABASE_URL` and both move to Postgres, so any number of instances can serve the same users.

```bash
POSTGRES_PASSWORD=<letters and digits> AUTH_SECRET=<20+ random characters> \
  docker compose -f docker-compose.yml -f docker-compose.postgres.yml up --build
```

Without Docker, set `DATABASE_URL=postgresql://user:pass@host:5432/db` (add `?sslmode=require` for a hosted database) and `AUTH_SECRET` in `.env.local`. Tables are created on first start, and instances starting together do not race (a Postgres advisory lock serialises setup). `PG_POOL_MAX` (default 10) sets connections per instance, so keep instances × `PG_POOL_MAX` below the server's `max_connections`.

- **`AUTH_SECRET` is required with Postgres and must be the same on every instance.** It signs the cookie that identifies each browser. With a key file per instance, a cookie issued by one instance would be rejected by another, and the app refuses to start without it.
- **Existing SQLite data is not migrated.** Switching starts with an empty plan list. Your SQLite files are untouched, so you can switch back. Plan ownership is tied to the cookie signing key, which would not carry over, so a copy would not make the old plans reachable. Accounts and sessions are not copied either.
- **Still per instance:** the per-address rate limits (chat, sign-in, sign-up) and the circuit breakers that skip a failing model or search provider. With N instances the effective rate limit is N times higher.
- `GET /api/health?probe=1` reports `storage: { backend, reachable }` and never includes the connection string.
- The same contract tests run against both backends. `TEST_DATABASE_URL=postgresql://... npm test` adds the Postgres store tests, and `TEST_BACKEND=postgres` as well runs the whole suite, including the agent graph, on Postgres. Use a database you do not mind writing to.

## What you sell, and outreach

Open **What you sell** (account menu, or the link on the first screen) and describe your product: one required sentence, plus optional fields for who you sell to, the problems it solves, what sets it apart, the competitors you meet, and customer results you can cite. It is private to you (a guest has one too, and it carries into the account they create).

Every new plan is then written against it, and gets an **Outreach** tab:

- **Fit**: a 0-10 score and the reason, said plainly when the fit is weak.
- **Who to contact**: 3-5 roles with why and the angle. A person is named only when a source says they hold the role.
- **Discovery questions** for the first call, tied to what the research found.
- **First email** and **call opener**, each anchored on a cited fact. Copy removes the source numbers and the app strips any sign-off the model adds.
- **Objections and answers**. The research searches for your competitors' names at the account; when a source shows the account uses one, the first objection is "we already use it".

The model may only repeat what your profile says about your product (it is told to answer an objection with a question rather than invent a feature, a compliance claim or a result). Outreach is written in the same model call as the plan, so it adds no model call; a profile with competitors adds one search (their names at the account). Plans made before this existed show a **Write outreach** button, which runs 3 targeted searches plus the news search and rewrites only the outreach sections. If those searches find nothing, nothing is rewritten. Without a profile, outreach is written for the goal you typed, and the tab says so.

Outreach is also in the Markdown, PDF and CSV exports, and on one slide of the PowerPoint.

## Meeting brief and share links

The **Brief** tab is one page for the five minutes before a call: two sentences on the company, the key numbers (the verified market-data line for a listed company), the fit, their top priorities and pain points, who to contact, four questions, the call opener and two likely objections, with the sources those lines cite. Every line is taken from the plan and only shortened, never rewritten. **Download PDF** (also **Export, Meeting brief**) gives an A4 PDF that is always exactly one page: each block has a height budget and ends in an ellipsis when it runs out, and a test checks the page count. Printing the share page from a browser also fits one page.

**Make a share link** gives a read-only page (`/s/<token>`) with the brief and the full plan, plus its PDF, for a manager or teammate. No account is needed to open it.

- The token is 256 random bits and is the only credential, so the link works through `ACCESS_PASSWORD` and `REQUIRE_ACCOUNT`. Only the plan's owner can make or end one. The rest of the app stays behind the gates.
- It shows the plan as it is now, so it always shows the latest version. It includes who to contact and the call opener (the page says so before you make it). The full first email is not on the share page.
- Each plan has at most one link. **New link** ends the old one, **Stop sharing** ends it at once, and links expire after 30 days or when the plan is deleted. Unknown, ended and expired links all answer the same 404.
- Share pages are sent with `Referrer-Policy: no-referrer` (a reader clicking a source does not leak the token), `X-Robots-Tag: noindex` and `Cache-Control: private, no-store`, and reading a link does not create a guest identity.
- `ALLOW_SHARING=false` turns sharing off: no new links, and existing links stop opening (they work again if it is switched back on, until they expire).

Each plan also records how its latest version was made, measured during the run: "Researched in 26 s from 12 sources (7 searches, 4 pages read)". It is shown on the Plan tab and in the brief. Plans made before this show nothing rather than a guess.
## Accounts, roles and sign-in

People can use the app as a **guest** (the default) or with an **account** (email and password). Accounts add plans that follow you across browsers and devices, sign-out that really ends the session, and an administrator role.

| Setting | Effect |
| --- | --- |
| *(nothing set)* | Guest mode plus optional sign-up. Anyone can use the app as a guest; a guest can create an account at any time. |
| `REQUIRE_ACCOUNT=true` | No guest mode. Pages redirect to `/signin` and the API answers `401` until the visitor signs in. |
| `ALLOW_REGISTRATION=false` | Closes public sign-up. Administrators add people from **Account, Manage users** (they choose a first password and pass it on). |
| `ADMIN_EMAILS=a@x.com,b@x.com` | Whoever registers with one of these addresses becomes an administrator. It is the only way to become one: there is no "first user is admin" rule, which anyone who reached a fresh server first could abuse. |
| `ACCESS_PASSWORD` | The older shared password still works and sits in front of everything, accounts included (share links excepted, see below). |
| `ALLOW_SHARING=false` | No read-only share links. Existing links stop opening. |

**What each role can do**

| | Guest | Member | Administrator |
| --- | --- | --- | --- |
| Research, chat, voice, exports, scheduling for **their own** plans | yes | yes | yes |
| See or open anyone else's plans | no | no | no |
| Change own password | n/a | yes | yes |
| List users, add users, change roles, disable accounts, reset someone's password | no | no | yes |

An administrator has no extra access to other people's plans: every plan query is scoped to its owner in the database layer. The rules live in one table, `lib/auth/policy.ts`, and every API route calls them through `lib/auth/guard.ts`. `tests/authorization.test.ts` checks every route against every kind of visitor and fails if a route is added without a decision.

**How sign-in works**

- Passwords are hashed with scrypt (a unique salt per password, 2^15 cost). They are 10 to 128 characters and must not be the email address (or its part before the @), one repeated character, or on a short list of common passwords. Nothing else is imposed: length matters more than symbols.
- A successful sign-in sets a random 256-bit token in an `HttpOnly`, `SameSite=Lax` cookie (`ap_session`, plus `Secure` on https). **Only the SHA-256 of the token is stored**, so a copy of the database cannot be replayed as cookies. Sessions last 30 days, are extended at most once a day, and end at 180 days regardless. Signing out, changing the password (all other sessions) or disabling the account (all sessions) ends them on the server immediately.
- **Lockout:** 5 wrong passwords in a row lock the account for 15 minutes. The counter is in the database, so it holds across instances. While locked, even the right password is refused and is not checked. An unknown email gets the same answer, and takes the same time, as a wrong password, so the form does not reveal which accounts exist. There are also per-address and global rate limits on sign-in and sign-up.
- **Guest to account:** registering keeps the browser's guest id as the account id, so plans made as a guest and the agent's conversation memory carry over. A guest cookie whose id now belongs to an account is not honoured, so a signed-out browser cannot open that account's plans.
- The last enabled administrator cannot be demoted or disabled. The rule is applied atomically in the database, so two administrators cannot undo each other at the same moment.
- State-changing requests carrying another site's `Origin` are rejected (`403`).

**Not included, on purpose:** email verification, password reset and invitation emails (there is no mail service to send them; an administrator sets a first password, and a user can change theirs), account deletion, social or SSO sign-in, audit log. A forgotten password is recovered by an administrator: **Manage users, Reset password** sets a new one (the same rules as sign-up), signs that person out everywhere and lifts any lockout, and the administrator passes it on. An administrator cannot reset their own password this way (that would let a stolen session take the account over); they use Account, Change password, which asks for the current one. If the only administrator forgets theirs, replace `users.password_hash` in the database with a hash produced by `hashPassword` in `lib/auth/password.ts`.

## Database

**PostgreSQL for production, SQLite for zero-setup development.** The data is relational and the rules that matter are constraints: one account per email, plans belong to exactly one user, a plan's versions and schedule disappear with it, the last administrator survives, an account locks after 5 failures even under concurrent guesses. A SQL database enforces these with foreign keys, unique indexes and transactions. A document store would push each of them into application code, where two instances can race. Nothing here needs a document model or horizontal write scaling.

Both backends sit behind one `PlanStore` interface and pass the same contract tests. Schema changes are numbered migrations (`lib/store/migrations.ts`, recorded in a `schema_migrations` table, run under a Postgres advisory lock so instances starting together do not collide). Databases created by earlier versions of this app are adopted by migration 1, and migration 2 adds users and sessions. **Never edit a migration that has shipped:** add a new one. A test fingerprints the shipped ones and fails if they change.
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

Call it every 1 to 12 hours (cron, GitHub Actions `schedule`, or your platform's scheduler). A plan becomes due 2 hours before its full interval, so with a scheduler that calls every 12 hours a daily plan runs once a day on the same call. Each call refreshes at most `CRON_BATCH` plans that are due, one after another, and a call takes minutes when something is due. Without `CRON_SECRET` the endpoint answers 503 and the schedule control is hidden.

- **Several instances are safe.** A plan being refreshed is leased, so two instances that are called at the same moment never refresh the same plan (Postgres uses `FOR UPDATE SKIP LOCKED`). If a run dies, the plan is picked up again after 30 minutes.
- **Failures do not loop.** A failed refresh is recorded with its reason and tried again one full interval later. A refresh also fails, leaving the plan untouched, when the web search returns nothing, so a plan is never replaced by one written from model memory.
- **Cost.** Every refresh uses model and search quota, as a manual run does. With Groq's free tier (8,000 tokens a minute, 200,000 a day) keep `CRON_BATCH=1` and few scheduled plans.
- **The password gate.** `ACCESS_PASSWORD` protects the whole app, but `/api/cron/*` is exempt because a scheduler has no browser cookie. That route is guarded by `CRON_SECRET` alone, and failed attempts are rate limited per IP. Use a long random secret and HTTPS.
- A schedule needs the plan's conversation. It refreshes on the same thread, so avoid chatting about that plan while a refresh is running.

### Running the schedule with GitHub Actions

`.github/workflows/refresh.yml` calls the endpoint twice a day, at 00:17 and 12:17 UTC. A call with nothing due costs nothing (no model call, no search). A plan is due 2 hours before its full interval, so a daily plan keeps the same slot each day even when GitHub starts the job late, rather than slipping to every 36 hours. It needs the app at a public address: GitHub cannot reach `localhost`. GitHub runs scheduled workflows only from the default branch (`main`).

1. In the repository, open **Settings, Secrets and variables, Actions** and add `PLANNER_URL` (for example `https://planner.example.com`) and `CRON_SECRET` (the same value as on the server).
2. Run it once by hand from the **Actions** tab (**Scheduled re-research, Run workflow**) and check the log line, for example `{"claimed":0,"refreshed":0,"failed":0,"emailed":0,"emailFailed":0}`.

Without the secrets the workflow says "not configured" and stops, so it never fails or calls anything. The log prints counts only, because workflow logs are visible to anyone who can see the repository and a company name or an error can say who you are researching. Each plan's last result is shown in the app next to **Re-research**. On your own machine, Windows Task Scheduler or cron can run the same `curl` command instead.

## Email alerts

With email set up, **Email me** appears next to **Re-research** on a scheduled plan (signed-in accounts only: a guest has no address). When a scheduled check finds new evidence, meaning new sources or changed verified figures (the same count as "N new" in the sidebar), the owner gets one email. It lists the changed figures, the new sources with links, new contacts, pain points and priorities, and which other sections changed, then links to the plan, which opens on the Changes tab. A check that finds nothing new sends nothing. The email is built from the diff between the two versions, so it costs no model call.

Any SMTP provider works (Nodemailer). With [Brevo](https://www.brevo.com) (free plan: 300 emails a day):

1. Create an account, and add and verify the address you will send from (**Senders, domains and dedicated IPs**).
2. Open **SMTP and API, SMTP** and generate an SMTP key.
3. In `.env.local`:

   ```bash
   SMTP_HOST=smtp-relay.brevo.com
   SMTP_PORT=587
   SMTP_USER=<the SMTP login Brevo shows>
   SMTP_PASS=<the SMTP key>
   MAIL_FROM=Account Planner <alerts@yourdomain.com>
   APP_URL=https://planner.example.com   # where the email links point; optional
   ```

   The other common names work too: `SMTP_USERNAME`, `SMTP_PASSWORD`, `EMAIL_FROM`, `SMTP_SECURITY` (`starttls`, `tls`, or `none` for localhost only) and `EMAIL_PROVIDER=smtp`.

4. Restart, open **Account settings** and press **Send a test email**.

- **Encryption is required** (STARTTLS on 587, or TLS on 465) for every host except `localhost`, so a local catcher such as Mailpit works and a mistyped host cannot receive the key in clear text.
- **Deliverability.** Mail from a free address (Gmail, Outlook) sent through Brevo often lands in spam, because that domain does not authorise Brevo to send for it. Authenticate a domain you own in Brevo (it gives you the DNS records) for alerts that reach the inbox.
- **Failures.** A mail error is recorded and shown next to **Email me** ("Last alert not sent: ..."), and never marks the research as failed: the new plan version is still saved. The error text is the mail server's reply and never includes the key.
- The test button sends at most 3 emails an hour per account, always to the signed-in account's own address.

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

Four layers, from fastest to slowest:

```bash
npm test               # 950+ tests, ~6 s: units, route handlers, the agent graph, SQLite stores. No network, no keys.
npm run test:coverage  # the same, with a coverage report and a floor (70% overall, 95% for lib/auth)
npm run test:e2e       # builds the app, starts the real server on a free port, and drives it over HTTP (~20 s)
TEST_DATABASE_URL=postgresql://... npm test                       # adds the Postgres store tests
TEST_DATABASE_URL=postgresql://... TEST_BACKEND=postgres npm test # runs the whole suite on Postgres
```

- **Unit and contract tests** cover password hashing, validation, sessions, the authorization policy, store behaviour (the same contract file runs on SQLite and Postgres), migrations (including adopting an old database) and Postgres concurrency (two administrators demoting each other, parallel wrong passwords).
- **Route tests** call the real handlers with a cookie-jar "browser" (`tests/browser.ts`): register, sign-in, lockout, sign-out, password change, admin API, and an **authorization matrix** that calls every route as a guest, member and administrator and compares with hand-written expectations. `tests/proxy.test.ts` covers the redirect and 401 gates.
- **End-to-end tests** (`tests/e2e/`, 36 tests) start the built server as a child process with every API key blanked and its own temporary data directory, then use real HTTP, real `Set-Cookie` headers and a real restart. They cover cookie flags, sign-out invalidating a copied cookie, two users' isolation (read, export, delete), PDF/PPTX/Markdown/CSV/JSON downloads, cross-site requests, the admin flows, `REQUIRE_ACCOUNT` and `ACCESS_PASSWORD` redirects, the cron endpoint, and persistence across a restart. Plans are put in the database directly, because making one through the agent would need paid model keys. Set `E2E_DATABASE_URL=postgresql://...` to run the same tests with the server on Postgres (each server gets its own schema, dropped afterwards).
- The agent graph tests run the real LangGraph agent with only model replies, web search and market data replaced. Provider fallback is tested against local servers that speak the OpenAI protocol. Tests strip real credentials from the environment and use a temporary data directory, so they never touch your plans or spend money.

`.github/workflows/ci.yml` runs lint, types and coverage on SQLite, the whole suite on a Postgres service, and the build plus end-to-end tests on both SQLite and Postgres.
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
lib/auth/            passwords, sessions, authorization policy, the guard every API route uses
lib/store/           PlanStore: SQLite and Postgres implementations, migrations, accounts
lib/identity.ts      guest owner cookie (signed)
lib/access.ts        optional shared-password gate (used by proxy.ts and every API route)
proxy.ts             optimistic gates: /login (shared password) and /signin (REQUIRE_ACCOUNT)
app/signin, app/account, app/admin/users   sign-in, account and user-management pages
Dockerfile           multi-stage image; docker-compose.yml runs it with a data volume
tests/               Vitest suite (agent graph, providers, security, storage, auth, exports); tests/e2e = real-server tests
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
- **Access password (recommended for any shared or public deployment).** Set `ACCESS_PASSWORD` and the whole app, pages and API, requires signing in. Unset, there is no gate, which suits local development. Sign-in sets a signed httpOnly cookie valid for 7 days; changing the password signs everyone out. Failed attempts are slowed and throttled (8 per minute per client and 60 per 15 minutes overall), and the `next` redirect only accepts same-site paths. The gate is enforced twice: by `proxy.ts` before routing and again inside every API handler, so it still holds if one layer is skipped. Use a long random password: it is one shared secret. Per-person sign-in is provided by accounts (see above), which can be stacked behind it.
- **Guest mode is not login.** Without `ACCESS_PASSWORD` or `REQUIRE_ACCOUNT`, anyone who can reach the server can use it and spend your API keys, and clearing cookies orphans a guest's saved plans (create an account to keep them). For a shared or public deployment set `REQUIRE_ACCOUNT=true` (and `ALLOW_REGISTRATION=false` if you do not want strangers signing up). Accounts do not have per-user API budgets: every signed-in user spends the same keys.

## Known limits

- No email verification, emailed password reset links or account deletion (see "Not included" under Accounts). Sign-up addresses are not confirmed. Password reset is done by an administrator.
- Per-address rate limits for chat, sign-in and sign-up are in memory, so they apply per server instance. The per-account lockout is in the database and does hold across instances.
- Signing in from another browser does not merge that browser's guest plans into an existing account. Only registering a new account adopts a guest's plans.
- Deleting a plan does not delete the agent's stored conversation checkpoints for it.

- PDF export uses DejaVu, which has no CJK glyphs; those characters become `?`.
- Voice input needs HTTPS or `http://localhost` (a browser rule) and a Groq key for Whisper.
- Competitor radar scores and the fit score are model estimates, not measured data. The UI says so for the radar; the fit score carries the confidence of its section.
- Outreach is a draft. Its facts are cited, but read them against the sources before you send anything. The "who to contact" roles are often inferred (low confidence) because public sources rarely name a company's whole buying committee.
- Only USD-listed competitors appear in the market-cap chart. A competitor is matched to a listing only when the names are the same or differ by one word, so a name written very differently from its listing ("Meta" is fine, "Google" for Alphabet is not) can be missing from that chart.
