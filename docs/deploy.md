# Deploying the agent service (Heroku, container stack)

**Status: deployed 2026-12-13 (the notes below date from before that).** I could not build the image (no Docker on the dev machine) and the deploy workflow has never
executed. What *was* verified: the Dockerfile and workflows pass `hadolint` / `actionlint`; the exact `uv sync --frozen --no-dev
--no-editable` install boots from a clean directory; the service passes its tests and a real-model smoke test locally.
Treat the first deploy as the real test and watch `heroku logs --tail`.

## Persistence: Postgres for the budget, SQLite (ephemeral) for the rest
The **daily budget ledger lives in Heroku Postgres** when `DATABASE_URL` is set (Heroku sets it when you attach the add-on), so the
daily cap survives restarts, sleeps and deploys. That makes `DAILY_BUDGET_USD` a real daily limit, including on an Eco dyno.
Sessions and conversations (checkpoints) still live under `DATA_DIR` (`/tmp/site-agent`), which is wiped on every restart, and the
circuit breaker is in memory: visitors just start a new conversation. If Postgres becomes unreachable while running, the service fails
closed (friendly "unavailable"); if it is down at boot, the service fails to start.

Layers that protect your money, strongest first:
1. **The Anthropic Console prepaid balance with auto-reload off.** Keep it small (the only hard limit; the daily cap is soft by
   design: a settle can record more than was reserved). Set a low-balance alert.
2. A **separate production API key** (Console, "cloud or kubernetes"), revocable independently.
3. `DAILY_BUDGET_USD=0.50` (about 50 answers/day: a real tool-using answer costs about $0.01, a refusal about $0.00015).
4. Per-IP rate limit (20/hour/IP, plus the site's own), `MAX_CONCURRENT_TURNS=2`, per-turn token/step/context caps.
5. `KILL_SWITCH=true` (config var), or unset `AGENT_SERVICE_URL` on the site to hide the widget.
6. Watching: `GET /v1/status` and the Console's usage page.

Without `DATABASE_URL` the ledger falls back to SQLite and **resets on every restart** (on Eco, about every 30 idle minutes), so
the budget is then only a burst limiter. Do not run production that way.

**Dyno choice:** Eco (chosen). A persistent ledger means sleeping no longer resets the budget, but the first visitor after a quiet spell still waits through a cold start.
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
heroku addons:create heroku-postgresql:essential-0 --app <your-agent-app-name>   # sets DATABASE_URL; check the current plan name/price
heroku config:set PGSSLMODE=require --app <your-agent-app-name>   # libpq's default 'prefer' can fall back to plaintext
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
- Spend so far (persisted in Postgres): `curl -s -H "Authorization: Bearer $SERVICE_API_KEY" https://<app>.herokuapp.com/v1/status`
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
- The Postgres ledger is tested against a local Postgres 17 only (CI does not run them: they skip without `TEST_DATABASE_URL`) (`TEST_DATABASE_URL=... uv run pytest tests/test_store_postgres.py`, a throwaway DB: the tests empty its `spend` table), not against Heroku Postgres (TLS, plan limits, connection limits).
- Each ledger call opens a new connection (no pool): fine at this traffic, but it adds latency per turn and counts against the plan's connection limit.
- The image build and the deploy workflow (`npm install --global heroku` for the CLI, the registry push/release steps).
- Whether `onnxruntime` needs any extra shared library (e.g. `libgomp1`) in the slim image (only matters for `RETRIEVER=hybrid`;
  the bake step is non-fatal, so this would show up as a build warning, then a startup fallback to BM25).
- Base images are referenced by tag, not digest.
- Behaviour under real traffic: memory growth, the 60s site timeout vs slow turns, cold-start time on Eco.
- GitHub Actions are referenced by version tag (`@v4`, `@v6`), not pinned to commit SHAs (I can't look up SHAs from here). Pin them
  if you want supply-chain hardening.
