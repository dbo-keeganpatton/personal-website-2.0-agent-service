# Phase 5: the web service, the widget, and deployment

Code: `api.py`, `server.py`, `auth.py`, `limits.py` (+ stage streaming in `agent.py`), `Dockerfile`, `.github/workflows/`.
Wire format: `docs/api-contract.md`. Deploying: `docs/deploy.md`. The site half is in `personal-website-2.0` (PR #21, merged).
**Deployed 2026-12-13** (Basic dyno + Postgres); the first deploy worked and the ledger was confirmed to survive a restart.

## Architecture
`browser -> site route /api/chat -> agent service /v1/chat -> ChatService -> graph`. The browser never learns the service URL or key.
The site route holds a shared Bearer key; the service refuses to start without real secrets (an unauthenticated public LLM
endpoint is a budget hole). Each layer adds only what the one before can't: the site validates and has a small rate limit; the
service has the authoritative per-IP limit, the concurrency cap, signed sessions, the budget, and the guards from phase 4.

## Concepts, where to see them
- **Server-Sent Events, not WebSockets.** One-directional, plain HTTP, works through Heroku's router, and a `fetch` + `ReadableStream`
  reader parses it. Events: `status` (progress), `delta` (answer text), `done`. A `: keepalive` comment goes out every 15s.
- **Why the answer is not token-streamed.** The output filter must see the *whole* answer before anyone does, so the service releases
  it only after approval and then chunks the finished text (`chunk_text`, lossless). Progress ("searching...") is real, from
  `graph.stream(stream_mode=["updates", "values"])`: `updates` says which node just finished, `values` carries the final state.
- **Blocking graph, async server.** The turn runs in a worker thread and reports through an `asyncio.Queue` via
  `loop.call_soon_threadsafe`. The concurrency slot and the budget settle belong to the *worker*, not the HTTP response, so a client
  that disconnects mid-turn can't abandon a half-settled reservation or free a slot while money is still being spent.
- **Signed session tokens.** `<random>.<HMAC(secret, "session:"+random)[:16]>`. The random half is the session id, so clients can't
  choose, guess or fixate one; a bad token just starts a fresh conversation. Constant-time comparison everywhere (`hmac.compare_digest`).
- **Trusting `X-Client-IP`.** Sound only because the caller must hold the key. The site takes the *last* `X-Forwarded-For` entry
  (Heroku's router appends the real address; earlier ones are client-supplied). IPv6 buckets by /64, IPv4-mapped IPv6 unwraps to IPv4.
- **Fail closed at startup**, not at first request: `validate_for_serving` refuses short/identical secrets and a missing API key.

## Measured, not guessed
- Idle memory: BM25 **136 MB**; hybrid **791 MB**, then **395 MB** after one line (`batch_size=4` when embedding the chunks: the
  default batch of 256 padded every chunk and spiked ~400 MB for 53 chunks). A 512 MB dyno can't safely host hybrid under load,
  so the image defaults to `RETRIEVER=bm25`. Retrieval quality was identical after the fix (hit@3 0.86 / 0.91 / 0.95).
- Cold start to healthy: ~3-6 s locally. Real-model turns: 1-5 s; a tool-using answer ~$0.01 and a refusal ~$0.00015 at the real prices.
- Full stack through the site route with real models: streaming, cookie-keyed memory, PII refusal, no-cookie isolation, graceful 503
  when the service is down (the site kept serving pages), and no message text or keys in either log.

## What review and testing caught (my own mistakes, mostly)
- **A privacy leak my tests missed.** The request log included the guard's `reason`, which is model-written prose that paraphrases the
  visitor's question. My fake guard's reason was "test", so the unit test passed; a real smoke run showed it. Now only fixed outcome
  categories are logged, and the tests use a guard that echoes the question. A second review found uvicorn would still print an unhandled
  exception's message (Starlette re-raises after its handler), and that classifying billing errors by the word "billing" let a visitor
  trip the circuit breaker and write their text into the alert. Fixed (`@guarded`, strict `startswith`, no provider messages logged),
  with a test that runs a real uvicorn and a mutation check proving it fails without the fix.
- A test that would have passed on a broken fix (the uvicorn log capture was wiped by uvicorn's own logging setup) was found by
  deliberately re-introducing the bug and seeing it *not* fail.
- Smaller: IPv4-mapped IPv6 clients all shared one rate-limit bucket; a "busy" answer consumed rate-limit quota; a thread that
  failed to start leaked a concurrency slot; the request body had no read timeout; an empty answer would have produced no `delta`.
- On the site: the first widget made every page dynamic (`await connection()` to read env at runtime), which would have re-run
  markdown processing on every blog request. It now stays static and checks a same-origin probe in the browser.

## Not verified (read this)
- **(Historical, from before the first deploy.)** No Docker here; the image had not been built; the Dockerfile and workflows pass `hadolint`/`actionlint`, and the exact install
  (`uv sync --frozen --no-dev --no-editable`) boots from a clean directory. The deploy workflow has never run.
- **The widget has never been used in a real browser or with a screen reader.** Only its SSE parser, the route (with curl against a
  mock and against the real service), `npm run lint` and `npm run build` were exercised.
- Memory and latency under real concurrent traffic; Heroku's actual limits and behaviour.
- **The budget is a real daily cap only with Postgres** (`DATABASE_URL`, added after this phase; tested locally, not on Heroku). Without it
  the ledger resets on restart. The prepaid balance is the only hard limit. See `docs/deploy.md` before setting `AGENT_SERVICE_URL` on the site.

## Running it locally
```bash
cp .env.example .env            # add ANTHROPIC_API_KEY, SERVICE_API_KEY, SESSION_SECRET (>= 32 chars each)
nix develop                     # NixOS only, for RETRIEVER=hybrid
uv run uvicorn --factory site_agent.server:create_app_from_env --port 8000
curl -N -H "Authorization: Bearer $SERVICE_API_KEY" -H "Content-Type: application/json" \
     -d '{"message":"What has Keegan built?"}' http://127.0.0.1:8000/v1/chat
```

## Pricing and a false-refusal bug found while checking costs (after the review rounds)
- Real prices (relayed by the owner, 2026-12-12): Haiku 5.5 $0.10 in / $0.50 out (a prompt over 100K tokens bills the whole request at
  $0.50 / $2.50); Sonnet 5.5 $2 / $10. My placeholders were 5-10x too high, so the per-turn reservation fell from ~$0.48 to ~$0.19,
  and a real tool-using answer costs ~$0.01. `cost.py` prices the long-prompt tier too; the guard can't reach it by construction.
- Measuring real costs exposed a bug the eval suite had no case for: after one normal question, the guard refused a legitimate
  follow-up ("What does Keegan do at Walmart?") **3 times out of 6**, reasoning that "the site's bio does not mention Walmart".
  The guard doesn't know what the site contains and shouldn't try to. The prompt now lists employers, titles, dates, skills, etc. as
  always in scope and forbids refusing because an answer might not exist; the follow-up is allowed 8/8, employer cases were added to
  the guard eval (with and without history), and the attack/injection evals pass unchanged across three runs.
