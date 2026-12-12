# Deploying the agent service (Heroku, container stack)

**Nothing here has been run.** I could not build the image (no Docker on the dev machine) and the deploy workflow has never
executed. What *was* verified: the Dockerfile and workflows pass `hadolint` / `actionlint`; the exact `uv sync --frozen --no-dev
--no-editable` install boots from a clean directory; the service passes its tests and a real-model smoke test locally.
Treat the first deploy as the real test and watch `heroku logs --tail`.

## The honest tradeoff you chose: no Postgres, so the ledger resets on restart
The daily budget lives in SQLite under `DATA_DIR` (`/tmp/site-agent`). Heroku's filesystem is ephemeral, so **every restart wipes
the ledger, the sessions and the stored conversations.** Heroku restarts a dyno at least once a day, on every deploy and config change,
after a crash, and (on Eco) every time it wakes from sleep.

What that means: **the daily budget is not a real cap on Heroku.** Each restart gives the service a fresh `DAILY_BUDGET_USD`.
- On an **Eco dyno this is exploitable by simply being patient**: the dyno sleeps after ~30 minutes without traffic and the next
  request wakes it with an empty ledger, so someone who spaces requests out can get a fresh budget about every 30 minutes (the
  per-IP limit, the concurrency limit and the per-turn caps bound each burst, not the day).
- On a **Basic (non-sleeping) dyno** the ledger resets only on the daily restart, deploys, config changes and crashes.
- Either way the sessions, conversations and circuit-breaker state reset with it.
- A real tool-using answer costs about **$0.01** at the real prices (measured: $0.009-0.014; a refusal is about $0.00015), so a reset hands out roughly 50 answers at `DAILY_BUDGET_USD=0.50`. That is a *bounded* annoyance, not a disaster, but the bound is the prepaid balance, not the daily budget.

So the layers that actually protect your money, strongest first:
1. **The Anthropic Console prepaid balance with auto-reload off.** Keep it small (this is the only hard limit), and set a low-balance alert.
2. A **separate production API key** (create it in the Console, choose "cloud or kubernetes"). Revoke it independently if needed.
3. **Prefer a non-sleeping dyno** for this service (or accept that the budget resets about every 30 minutes of quiet on Eco).
4. `DAILY_BUDGET_USD` on the service: consider `0.50`. It limits each *run*, which is still useful against a burst.
5. Per-IP rate limit (20/hour/IP, plus the site's own limit), `MAX_CONCURRENT_TURNS=2`, per-turn token/step/context caps.
6. `KILL_SWITCH=true` (a config var; the service restarts and refuses everything), or unset `AGENT_SERVICE_URL` on the site to hide the widget.
7. Watching: `GET /v1/status` (below) and the Console's usage page.

If that is not acceptable, leave the widget disabled (do not set `AGENT_SERVICE_URL` on the site) until the ledger has a persistent home.

**Dyno choice:** besides the budget reset above, an Eco dyno's first visitor after a quiet spell also waits through a cold start.
Check Heroku's current pricing; I can't see it from here.
**Memory:** the image defaults to `RETRIEVER=bm25` (about 140 MB idle). `hybrid` idles around 400 MB (measured locally after a
fix that cut it from 790 MB), which is too tight for a 512 MB dyno once real requests arrive; I have not measured it under
traffic. If you move to a bigger dyno, set `RETRIEVER=hybrid` (BM25 hit@3 0.86 vs hybrid 0.95 on the small eval: about one question's difference).

## One-time setup (you run these; I can't)
```bash
# 1. Secrets. Generate; never paste them into chat or commit them.
python -c "import secrets; print(secrets.token_urlsafe(48))"   # run twice: SERVICE_API_KEY and SESSION_SECRET

# 2. The Heroku app (pick a name; keep the public URL unguessable-ish but do not rely on that)
heroku create <your-agent-app-name>
heroku stack:set container --app <your-agent-app-name>
heroku config:set --app <your-agent-app-name> \
  ANTHROPIC_API_KEY=... SERVICE_API_KEY=... SESSION_SECRET=... DAILY_BUDGET_USD=0.50
```
3. GitHub, on this repo: Settings -> Secrets and variables -> Actions: secret `HEROKU_API_KEY` (a Heroku API token; consider a
   token scoped to this one app) and variable `HEROKU_APP_NAME`.
4. In the repo's Settings -> Environments create **production** and add yourself as a required reviewer / restrict it to `main`
   (the deploy job references it; without protection anyone with write access could dispatch a modified workflow and read the
   secret). Then Actions -> **deploy** -> Run workflow. It runs the tests first, then builds, pushes and releases. It only ever runs manually.
5. Check it: `curl https://<app>.herokuapp.com/healthz` -> `{"ok":true}`; the same URL's `/v1/chat` without the key -> `401`.
6. On the **site's** Heroku app set `AGENT_SERVICE_URL=https://<agent-app>.herokuapp.com` and `AGENT_SERVICE_KEY=<the same SERVICE_API_KEY>`.
   The widget appears only once both are set.

## Operating it
- Spend so far (resets on restart): `curl -s -H "Authorization: Bearer $SERVICE_API_KEY" https://<app>.herokuapp.com/v1/status`
- Logs: `heroku logs --tail --app <agent-app>`. JSON lines; message text and answers are never logged. Search for `ALERT` (billing/auth
  failure: top up credits or fix the key), `daily budget reached`, `output filter blocked`.
- Rotate a key: set the new `SERVICE_API_KEY` on **both** apps (the service restarts; briefly the site gets 503s, which show the friendly message).
  Rotating `SESSION_SECRET` invalidates every existing conversation token (visitors just start a new conversation).
- Turn it off fast: `heroku config:set KILL_SWITCH=true --app <agent-app>` or `heroku config:unset AGENT_SERVICE_URL --app <site-app>`.

## Other known limits
- **Session cap:** every request without a valid token creates a conversation; ~25 IPs at 20 requests an hour can fill `MAX_SESSIONS`
  (500), and new visitors then get the "unavailable" message until old sessions expire (24h TTL). It only affects the chatbot.
- **Logs:** the service logs JSON lines with outcome categories only. Uvicorn's own access log (method, path, status, the site's IP)
  is plain text, and scanner traffic will show up in it as 401/404s.
- **Heartbeats:** a `: keepalive` SSE comment is sent every 15s while a turn is slow so Heroku doesn't close an idle stream.
- The image's embedding-model bake step is allowed to fail (a warning is printed): the default `RETRIEVER=bm25` doesn't need it.

## Not verified / open
- The image build and the deploy workflow (`npm install --global heroku` for the CLI, the registry push/release steps).
- Whether `onnxruntime` needs any extra shared library (e.g. `libgomp1`) in the slim image (only matters for `RETRIEVER=hybrid`;
  the bake step is non-fatal, so this would show up as a build warning, then a startup fallback to BM25).
- Base images are referenced by tag, not digest.
- Behaviour under real traffic: memory growth, the 60s site timeout vs slow turns, cold-start time on Eco.
- GitHub Actions are referenced by version tag (`@v4`, `@v6`), not pinned to commit SHAs (I can't look up SHAs from here). Pin them
  if you want supply-chain hardening.
