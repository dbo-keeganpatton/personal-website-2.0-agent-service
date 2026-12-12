# Deploying the agent service (Heroku, container stack)

**Nothing here has been run.** I could not build the image (no Docker on the dev machine) and the deploy workflow has never
executed. What *was* verified: the Dockerfile and workflows pass `hadolint` / `actionlint`; the exact `uv sync --frozen --no-dev
--no-editable` install boots from a clean directory; the service passes its tests and a real-model smoke test locally.
Treat the first deploy as the real test and watch `heroku logs --tail`.

## The honest tradeoff you chose: no Postgres, so the ledger resets on restart
The daily budget lives in SQLite under `DATA_DIR` (`/tmp/site-agent`). Heroku's filesystem is ephemeral, so **every restart wipes
the ledger, the sessions and the stored conversations.** Heroku restarts a dyno at least once a day, on every deploy and config change,
after a crash, and (on Eco) every time it wakes from sleep.

What that means in numbers: the effective cap is `DAILY_BUDGET_USD x (restarts that day + 1)`, not `DAILY_BUDGET_USD`.
An attacker cannot easily *force* restarts, but a crash loop or repeated deploys would reset the counter. The cap is also soft even
within one run (see `docs/phase-4.md`). So the layers that actually protect your money, strongest first:
1. **The Anthropic Console prepaid balance with auto-reload off.** Keep it small. This is the only hard limit.
2. A **separate production API key** (create it in the Console, choose "cloud or kubernetes"). Revoke it independently if needed.
3. `DAILY_BUDGET_USD` on the service. Consider `0.50` instead of `1.00` while there is no persistent ledger.
4. Per-IP rate limit (20/hour/IP, plus the site's own limit), `MAX_CONCURRENT_TURNS=2`, per-turn token/step/context caps.
5. `KILL_SWITCH=true` (a config var; the service restarts and refuses everything), or unset `AGENT_SERVICE_URL` on the site to hide the widget.
6. Watching: `GET /v1/status` (below) and a low-balance alert in the Console.

**Dyno choice:** an Eco dyno sleeps after ~30 minutes without traffic, so the first visitor after a quiet spell waits through a cold
start and the ledger starts at zero again. A Basic dyno does not sleep. Check Heroku's current pricing; this is a cost/behaviour choice, not a safety one.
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
4. Actions -> **deploy** -> Run workflow (it only ever runs manually).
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

## Not verified / open
- The image build and the deploy workflow (`npm install --global heroku` for the CLI, the registry push/release steps).
- Whether `onnxruntime` needs any extra shared library in `python:3.13-slim` (only matters for `RETRIEVER=hybrid`).
- Behaviour under real traffic: memory growth, the 60s site timeout vs slow turns, cold-start time on Eco.
- GitHub Actions are referenced by version tag (`@v4`, `@v6`), not pinned to commit SHAs (I can't look up SHAs from here). Pin them
  if you want supply-chain hardening.
