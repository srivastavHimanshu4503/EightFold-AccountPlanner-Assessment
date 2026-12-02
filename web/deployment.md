# Deploying Account Planner

How to put the app (`web/`) online on Vercel, with Postgres, email alerts and the scheduled re-research. Keep this next to the code: every value it mentions is read by the app as described here.

No secret values are written in this file. Where it says "from `web/.env.local`", copy the value from your local file.

## Contents

1. [What you need](#1-what-you-need)
2. [Before you start](#2-before-you-start)
3. [Deploy on Vercel, step by step](#3-deploy-on-vercel-step-by-step)
4. [Environment variables](#4-environment-variables)
5. [Email alerts (Brevo)](#5-email-alerts-brevo)
6. [Scheduled re-research (GitHub Actions)](#6-scheduled-re-research-github-actions)
7. [Check that it works](#7-check-that-it-works)
8. [Your own domain](#8-your-own-domain)
9. [Limits on Vercel](#9-limits-on-vercel)
10. [Troubleshooting](#10-troubleshooting)
11. [Keeping it safe](#11-keeping-it-safe)

---

## 1. What you need

| Account | What it is for | Cost |
| --- | --- | --- |
| [Vercel](https://vercel.com) | Hosts the app | Hobby is free, for non-commercial use only. Pro ($20 a month) is needed once you charge for the platform. |
| Neon, added from the Vercel Marketplace | The Postgres database | Free plan to start |
| [Brevo](https://www.brevo.com) | Sends the alert emails over SMTP | Free plan: 300 emails a day |
| GitHub (this repository) | Runs the scheduled re-research twice a day | Free |
| Groq, SerpAPI | The model and web search the agent uses | Your existing keys |

Where your values are kept locally:

- `web/.env.local`: the Groq key, the email settings, `CRON_SECRET`.
- The repository root `.env` (used by the old Python app): your newer SerpAPI key, with the full monthly allowance. The one in `web/.env.local` is almost used up. Use the newer one on Vercel.

## 2. Before you start

- **Vercel needs Postgres.** Vercel runs the app as short-lived functions on a read-only disk, so the local SQLite files cannot be used there. The app refuses to start on Vercel without a database, with a message saying so, rather than losing data.
- **Local data does not move.** Plans, accounts and profiles you made locally stay in the local SQLite files. The hosted app starts empty: sign up again and research again.
- **The app lives in `web/`.** The repository root holds the older Python/Chainlit app. Vercel must be told to build `web/` (step 3).
- **Pick the plan now.** Hobby is fine for trying it. Commercial use needs Pro under Vercel's terms.

## 3. Deploy on Vercel, step by step

### 3.1 Import the repository

1. In Vercel, choose **Add New, Project**, then import `srivastavHimanshu4503/EightFold-AccountPlanner-Assessment`.
2. On the configure screen, click **Edit** next to **Root Directory** and choose `web`. **Do not skip this.**
3. Leave the framework (Next.js), build command and output settings as detected. Node.js 22 is pinned in `web/package.json`.
4. Click **Deploy**. The first build succeeds, but the app cannot serve pages until it has a database. That is expected.

### 3.2 Add the database

1. Open the project, go to **Storage**, and add **Neon** (Postgres) from the Marketplace.
2. Connect it to this project, for the **Production** environment at least.
3. If you are asked for a region, choose the one closest to the project's function region (shown under **Settings, Functions**). A database far from the functions makes every request slower.

The integration adds two variables to the project: `DATABASE_URL` (through Neon's connection pooler) and `DATABASE_URL_UNPOOLED` (direct). **The app uses `DATABASE_URL_UNPOOLED`.** At start-up it takes a database lock to apply migrations, and Neon's pooler cannot hold that kind of lock. Leave both variables as the integration set them.

### 3.3 Add the environment variables

Open **Settings, Environment Variables**, choose **Production**, and add the variables from [section 4](#4-environment-variables). You can paste several `NAME=value` lines at once.

Make two secrets on your machine first (each command prints one value):

```bash
# AUTH_SECRET: signs the browser cookies. New value for the hosted app.
node -e "console.log(require('crypto').randomBytes(32).toString('base64url'))"
```

`CRON_SECRET` already exists: use the value in `web/.env.local`, which is also stored as a GitHub secret. They must be the same.

### 3.4 Redeploy

Environment variables only apply to new deployments. Go to **Deployments**, open the latest one, and choose **Redeploy**.

The production address is `https://<project-name>.vercel.app` (shown on the project's overview page). Put it in `APP_URL` (and redeploy again if you set it after the redeploy).

## 4. Environment variables

Set these for **Production**.

### Required

| Variable | Value | Notes |
| --- | --- | --- |
| `DATABASE_URL`, `DATABASE_URL_UNPOOLED` | set by the Neon integration | Do not edit. The app uses the unpooled one. |
| `AUTH_SECRET` | new, from the command in 3.3 | Required with Postgres. Keep it the same from now on (see [troubleshooting](#10-troubleshooting)). |
| `GROQ_API_KEY` | from `web/.env.local` | The model. |
| `SERP_API_KEY` | from the root `.env` (the newer key) | Web search. |

### Strongly recommended on a public address

| Variable | Value | Why |
| --- | --- | --- |
| `REQUIRE_ACCOUNT` | `true` | Without it anyone with the link can use the app as a guest and spend your Groq and SerpAPI quota. |
| `ADMIN_EMAILS` | your email address | Whoever signs up with it becomes the administrator. Sign up yourself right after the first deploy. |
| `ALLOW_REGISTRATION` | `false` | Closes public sign-up. Addresses in `ADMIN_EMAILS` can still sign up, and you can add people from **Manage users**. |
| `PG_POOL_MAX` | `3` | Connections per function instance. Many instances times the default of 10 can exceed the database's limit. |
| `CRON_BATCH` | `1` | Plans refreshed per scheduled call. More than 1 can exceed Hobby's 300-second limit. |

### Email alerts

| Variable | Value |
| --- | --- |
| `EMAIL_PROVIDER` | `smtp` |
| `EMAIL_FROM` | your verified Brevo sender, from `web/.env.local` |
| `SMTP_HOST` | `smtp-relay.brevo.com` |
| `SMTP_PORT` | `587` |
| `SMTP_SECURITY` | `starttls` |
| `SMTP_USERNAME` | the Brevo SMTP login, from `web/.env.local` |
| `SMTP_PASSWORD` | the Brevo SMTP key, from `web/.env.local` |
| `APP_URL` | `https://<project-name>.vercel.app` (links in the emails point here) |

The app also accepts `SMTP_USER`, `SMTP_PASS` and `MAIL_FROM` for the same settings.

### Scheduled re-research

| Variable | Value |
| --- | --- |
| `CRON_SECRET` | the value in `web/.env.local` (the same as the GitHub secret) |

Without it the **Re-research** control is hidden, and so is **Email me**, which only appears on a scheduled plan.

### Optional

| Variable | What it does |
| --- | --- |
| `ALLOW_SHARING` | `false` turns off read-only share links (`/s/...`). On by default. |
| `ACCESS_PASSWORD` | One shared password in front of the whole app, in addition to accounts. Share links still work without it. |
| `EXA_API_KEY`, `BRAVE_API_KEY` | Other search providers (never tested live in this project). |
| `GOOGLE_API_KEY`, `NVIDIA_API_KEY` | Other model providers (never tested live in this project). |
| `RATE_LIMIT_PER_MINUTE` | Research requests per address per minute (default 12). |

## 5. Email alerts (Brevo)

Already done locally:

- The sender address is verified in Brevo.
- The SMTP key is in `web/.env.local`.
- A test email arrived in the inbox.

On Vercel, copy the same values (section 4), then:

1. Sign in on the hosted app and open **Account settings**. The **Email alerts** box says where alerts go. If anything is missing, it names the variable.
2. Press **Send a test email** (at most 3 an hour, always to your own address).
3. On a plan, turn on **Re-research** (Daily, Weekly or Monthly), then tick **Email me**.

You get one email when a scheduled check finds **new sources or changed verified figures**. A check that finds nothing new sends nothing. The email lists what changed and links to the plan, which opens on its Changes tab.

**Deliverability.** Mail from a Gmail address sent through Brevo can land in spam, because Gmail's domain does not authorise Brevo to send for it. If it starts landing in spam, authenticate a domain you own in Brevo (it gives you the DNS records), and send from an address on that domain.

## 6. Scheduled re-research (GitHub Actions)

The workflow `.github/workflows/refresh.yml` calls `POST /api/cron/refresh` at **00:17 and 12:17 UTC** (05:47 and 17:47 in India).

- **A call with nothing due costs nothing.** There is no model call and no search.
- **A plan is due 2 hours before its full interval.** That keeps a daily plan on the same call every day, even when GitHub starts the job late. Without it the plan would slip to every 36 hours.
- **The log shows counts only.** The repository is public and Actions logs are visible to anyone, so no company names or errors are printed. The result for each plan is shown in the app next to **Re-research**.

To turn it on:

1. On GitHub, open **Settings, Secrets and variables, Actions**.
2. Add `PLANNER_URL` = `https://<project-name>.vercel.app` (no trailing path).
3. Check that `CRON_SECRET` is listed. It is already set, and must equal the Vercel value.
4. Open **Actions, Scheduled re-research, Run workflow** and check the log line, for example:

   ```
   HTTP 200
   {"claimed":0,"refreshed":0,"failed":0,"emailed":0,"emailFailed":0}
   ```

GitHub only runs scheduled workflows from `main`. GitHub also pauses them in a public repository with no activity for 60 days; re-enable the workflow from the Actions tab if that happens.

## 7. Check that it works

1. `https://<project-name>.vercel.app/api/healthz` shows `{"ok":true}`.
2. Opening the address sends you to `/signin` (because `REQUIRE_ACCOUNT=true`).
3. Sign up with the address in `ADMIN_EMAILS`. **Account settings** shows you as Administrator.
4. **Account settings, Send a test email** arrives.
5. Fill in **What you sell** (account menu), then research one company. The plan has an Outreach tab and a Brief tab.
6. On the Brief tab, **Download PDF** gives a one-page PDF, and **Make a share link** opens in a private window without signing in.
7. Turn on **Re-research** and **Email me** for that plan, then run the GitHub workflow by hand (section 6).

## 8. Your own domain

1. In Vercel, open **Settings, Domains**, add the domain, and set the DNS records it shows.
2. Change `APP_URL` on Vercel and the `PLANNER_URL` GitHub secret to the new address, then redeploy.
3. Optional: authenticate the same domain in Brevo and send from it, for better inbox placement.

## 9. Limits on Vercel

- **Function time.** 300 seconds on Hobby. One research run usually takes 30 to 90 seconds, and the scheduled refresh gives up at 4 minutes, so it ends cleanly before the limit. Keep `CRON_BATCH=1`.
- **Request size.** Bodies are capped at 4.5 MB. Voice recordings stop at 60 seconds (well under 1 MB) and the app refuses uploads over 4 MB.
- **Rate limits are per instance.** The per-address limits on research and sign-in are kept in each function instance's memory. On serverless there can be several instances, so they are looser than on one server. The account lockout (5 wrong passwords, 15 minutes) is stored in the database and is not affected.
- **Cold starts.** The first request after a quiet period is slower: the function starts and checks the database schema.
- **Deployment Protection.** Vercel's default protection covers preview links only, so the scheduler can reach the production address. If you protect production as well, the scheduled call is refused (see troubleshooting).

## 10. Troubleshooting

| What you see | Cause | Fix |
| --- | --- | --- |
| "On Vercel the file system is not kept, so set DATABASE_URL" | No database connected | Add Neon (3.2) and redeploy |
| "AUTH_SECRET (16+ random characters) is required when DATABASE_URL is set" | `AUTH_SECRET` missing or too short | Set it (3.3) and redeploy |
| Guests lost their plans after a redeploy | `AUTH_SECRET` changed. It signs guest cookies, so old ones stop matching. Account sign-ins are not affected. | Keep `AUTH_SECRET` fixed. Use accounts (`REQUIRE_ACCOUNT=true`) |
| Visitors are not sent to `/signin` | `REQUIRE_ACCOUNT` not set to `true` | Set it and redeploy |
| Cannot sign up: "Sign-up is closed" | `ALLOW_REGISTRATION=false` and the address is not in `ADMIN_EMAILS` | Add the address to `ADMIN_EMAILS`, or create the user from **Manage users** |
| No **Re-research** control on a plan | `CRON_SECRET` not set on Vercel | Set it (the same value as the GitHub secret) and redeploy |
| No **Email me** box | Not signed in, the plan is not scheduled, or email is not set up | Sign in, turn on Re-research, check **Account settings, Email alerts** |
| Test email: "SMTP_PASSWORD (or SMTP_PASS) is empty" (or another named variable) | That variable is missing on Vercel | Add it and redeploy |
| Test email: "The mail server refused the message: ... 535 ..." | Wrong SMTP login or key | Copy both again from Brevo, **SMTP and API** |
| Test email: "The mail server refused the message" with a reply about the sender | `EMAIL_FROM` is not a verified sender in Brevo | Verify it in Brevo, or change `EMAIL_FROM` |
| Mail arrives in spam | Free-mail sender through Brevo | Authenticate your own domain in Brevo (section 5) |
| Workflow log: "Scheduled re-research is not configured" | `PLANNER_URL` or `CRON_SECRET` GitHub secret missing | Add them (section 6) |
| Workflow log: `HTTP 401` with a JSON body | `CRON_SECRET` on GitHub and on Vercel differ | Make them the same |
| Workflow log: `HTTP 401` or `403` with an HTML page | Vercel Deployment Protection is on for production | Turn protection off for production. Vercel's bypass for automation would also need a header added to the workflow |
| Workflow log: `HTTP 503` | `CRON_SECRET` not set on Vercel | Set it and redeploy |
| Workflow log: `HTTP 409` | A refresh was still running | Nothing to do: the next call picks it up |
| Research fails: "All configured AI providers failed" or "rate limiting" | Groq key missing, wrong, or over its free quota | Check `GROQ_API_KEY`. Wait for the quota, or add another provider |
| Research says no sources were found | SerpAPI quota used up | Use the newer key. Check usage in the SerpAPI dashboard |
| `504` timeouts on scheduled refresh | `CRON_BATCH` above 1 on Hobby | Set `CRON_BATCH=1` |
| Database errors about too many connections | Many instances, each with a large pool | Set `PG_POOL_MAX=3` |
| The app hangs at start after you changed `DATABASE_URL` by hand to the pooled address | The migration lock cannot be held through the pooler | Keep `DATABASE_URL_UNPOOLED` set (the app prefers it) |

For more detail, the signed-in health check at `https://<project-name>.vercel.app/api/health?probe=1` shows each model provider, the search providers and whether the database answers. It never shows keys.

## 11. Keeping it safe

- `web/.env.local` and the root `.env` hold your keys and are git-ignored. Never commit them, and do not paste them into issues or chat.
- If a key may have leaked, make a new one at the provider (Groq, SerpAPI, Brevo), update Vercel, and redeploy.
- **Changing `CRON_SECRET`:** update it on Vercel and as the GitHub secret at the same time.
- **Changing `AUTH_SECRET`:** guests lose access to what they made as guests (see troubleshooting), so change it only if it leaked.
- **Share links** (`/s/...`) let anyone with the link read that plan, including who to contact and the call opener, for 30 days or until you choose **Stop sharing**.

---

Other ways to run the app (Docker, a single server with SQLite, Postgres with several instances) are in [README.md](README.md).
