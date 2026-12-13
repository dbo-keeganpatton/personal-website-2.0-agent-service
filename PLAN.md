# PLAN: site-agent

## Goal
Learn LangChain/LangGraph by building a chat agent that answers questions about Keegan on his personal site
(`~/Dev/personal-website-2.0`, Next.js, deployed to Heroku via Docker). Learning focus: LangGraph basics,
tool calling/agents, evals + observability. Stretch: RAG, memory/persistence, human-in-the-loop.

## Decisions
- Persona: third-person assistant about Keegan. Forbidden content: address, income, family, other PII.
- Model: Anthropic API (prepaid balance, auto-reload OFF). Guard = Haiku 5.5, agent = Sonnet 5.5. Provider-swappable.
- Architecture: Python/FastAPI service in this repo; Next.js route proxies to it. (Revisit before phase 5: LangChain.js
  inside Next is the lower-bloat alternative; Python chosen for learning value and docs.)
- Graph: `guard -> agent (tool loop) -> answer`. Tools: `search_posts`, `get_experience`, `get_projects`, `get_contact_info`.
- Retrieval: BM25, local embeddings (`fastembed`, bge-small) and hybrid RRF, compared in `evals/retrieval_cases.json`. Default hybrid. Bake the index into the image in phase 5.
- Persistence: LangGraph checkpointer keyed by session id (SQLite locally). The budget ledger MUST move to a persistent store (e.g. Postgres) before deploying: Heroku's filesystem is ephemeral and a restart would reset the daily cap.
- Observability: structured JSON logs to stdout (no message text, ever); `/v1/status` for spend; LangSmith opt-in via env var (never enable it on production traffic without a privacy decision: it would send visitor messages to a third party).
- Website changes: feature branch in personal-website-2.0, draft PR when done.
- Tooling: uv, ruff, pytest, pyright. Tests use fake LLMs; real-model evals opt-in.

## Public repo (decision: public, with precautions)
Remote: github.com/dbo-keeganpatton/personal-website-2.0-agent-service (public). Prompts, limits and caps are therefore readable:
security must not depend on hiding them. Precautions: GitHub secret scanning + push protection ON; `.env` gitignored and tested;
`tests/test_no_secrets.py` scans tracked files; commits use the GitHub noreply email; API key only in `.env` / Heroku config vars;
real-model evals never run in CI on fork PRs; the Anthropic balance stays small with auto-reload off.

## Budget safety (hard requirement: spend must never exceed the prepaid balance)
Layers, strongest first:
1. Anthropic Console: prepaid balance, auto-reload OFF, workspace spend limit if available, low-balance alert. (Only true hard cap.)
2. Global daily budget: persisted counter, reserve estimated worst-case cost BEFORE each call, fail closed if counter unreadable. A SOFT cap (settles record true cost; estimates can be low for unusual text).
3. Per-IP rate limit (stops single abusers, not distributed ones).
4. Per-turn caps: `max_tokens`, input length, `recursion_limit`/max tool calls.
5. Kill switch env var.
Each layer gets tests, including "fails closed" cases.

## Graceful degradation (hard requirement)
Only the chatbot may ever be affected by agent/billing failures; the rest of the site must keep working.
- Provider errors (balance too low, auth, rate limit, timeout) are caught and returned as a friendly "assistant unavailable,
  use the contact form" message, never a raw 500/traceback.
- Circuit breaker: after a billing/auth error, stop calling Anthropic for a few minutes.
- Hitting the daily cap degrades the same way.
- Pages never call the agent at render time; only a visitor's chat message does.
- Log an alert-worthy line on billing errors so the owner knows to top up.

## Phases (each ends with tests, evals added, and a short `docs/phase-N.md` of what was learned)
1. **LangChain basics**: chat model, prompts, LCEL, structured output, token/cost accounting. CLI.
2. **Tools + LangGraph agent**: state, nodes, edges, conditional routing, tool calling over hand-written knowledge.
3. **Knowledge + RAG**: ingest script extracts posts/TSX content into `knowledge/`; BM25 then embeddings; first real eval set.
4. **Guardrails, memory, persistence**: guard node, PII refusal, prompt-injection evals, checkpointer, budget layers 2-5.
5. **Service + UI**: FastAPI streaming (SSE), Next.js proxy + chat widget, Docker, deploy, observability.
6. **Stretch**: human-in-the-loop (e.g. "send Keegan a message" with approval), LangSmith, model comparison.

## Status
- [x] Scaffold (uv project, config with budget defaults, tooling, git)
- [x] Phase 1 (docs/phase-1.md). prices verified in phase 5
- [x] Phase 2 (docs/phase-2.md). Open: graceful degradation on provider errors (phase 4/5)
- [x] Phase 3 (docs/phase-3.md). Open: index baking in phase 5
- [x] Phase 4 (docs/phase-4.md). Open before deploy: persistent ledger (Postgres), per-IP limits, concurrency limit (done in phase 5), prices (done)
- [x] Phase 5 (docs/phase-5.md): DEPLOYED 2026-12-13. Agent service on Heroku (container stack, **Basic** dyno, Heroku Postgres for the budget ledger, `DAILY_BUDGET_USD=0.50`); widget live on the site (PR #21 merged). Verified: healthz, auth 401, real chat, ledger survives a restart. Open: screen-reader/mobile check, watch real spend, optionally move to Eco.
