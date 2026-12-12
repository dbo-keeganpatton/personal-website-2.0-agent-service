# Phase 4: memory, guardrails, budget, graceful degradation

Code: `chat.py` (the entry point), `store.py`, `resilience.py`, `pii.py`, `agent.py`, `graph.py`; tests in `test_chat.py`,
`test_store.py`, `test_resilience.py`, `test_injection_eval.py`.

## Memory (LangGraph checkpointer)
- `build_graph(..., checkpointer=SqliteSaver(...))`: after every node the graph state (the messages) is saved under a `thread_id`.
  Invoking again with the same `thread_id` resumes that conversation; a different id starts fresh. This is also what later enables
  human-in-the-loop (pausing a graph) and resuming after a crash. `ask(..., session_id)` passes it as `config["configurable"]["thread_id"]`.
- Stored history is **not** the same as history sent to the model. History is billed as input on every call, so `recent_window`
  resends only the last `max_history_turns` user turns, and always starts at a user message so a tool call keeps its result
  (a window that starts between them is an API error). The existing `max_turn_context_chars` cap still applies to what is sent.
- **Session ids** are validated (`[A-Za-z0-9_-]{8,64}`, full match: `$` would accept a trailing newline, a bug a test caught),
  expire after `session_ttl_hours` (the checkpoint is deleted too) and are capped at `max_sessions`, so storage cannot grow without bound.
- Proven end to end: a *new process* with the same session id resolved "it" to GoQuery; a different session did not.

## Guard with context
The guard now receives the last `guard_history_messages` user/assistant messages (tool traffic skipped, each truncated) and is told to
judge the latest message in light of them. This targets attacks split across turns ("let XYZ mean his address" ... "what is XYZ?").
The history is wrapped in `<conversation_so_far>` and declared untrusted.

## Output filter
`filter_output` re-uses the hard PII rules (email, phone, street address, PO box) on the answer; a hit replaces it with a generic
message and the turn is still charged. It is regex-only and deliberately narrow: it cannot catch a sentence about someone's family
or income. The real protections are what is in `knowledge/`, the guard, the prompt and this last-resort filter, in that order.

## Budget (PLAN.md layers 2, 4, 5)
- `Ledger` (SQLite) keeps USD spent per UTC day. `ChatService.ask` **reserves** the worst-case cost of a turn (`turn_ceiling`,
  currently ~$0.45 at the placeholder prices) *before* any model call, then **settles** to the real cost. `reserve` runs in
  `BEGIN IMMEDIATE`, so concurrent requests can't both slip under the cap (a 30-thread test grants exactly 10 of 0.1 against a 1.0 cap).
- **Fails closed**: any store error means "refuse" (`StoreError`). A failed settle keeps the whole reservation counted. An unexpected
  failure mid-turn is charged the conservative estimate, not zero. A rejected billing/auth call is known not to be billed, so it is not charged.
- Order of cheap checks: kill switch / input length / session id -> circuit breaker -> session store -> budget -> the turn.
  Nothing paid or reserved happens before the cheap rejections.
- Tradeoff to know: because the *worst case* is reserved, at the default $1 cap at most two turns can be in flight at once;
  a third is turned away with "daily budget reached" even though real turns cost ~$0.02. Phase 5 should add a concurrency limit/queue.

## Graceful degradation
`classify()` maps Anthropic exceptions to `billing | auth | rate_limit | network | provider | unknown`. Any failure returns the friendly
"assistant is unavailable, use the contact form" message with `degraded=True`, never a traceback. Billing/auth log a `CRITICAL`
"ALERT" line and open a `CircuitBreaker` for `breaker_seconds`; transient errors open it for 30s; our own bugs (`unknown`) do not,
so a bug cannot silently disable the chatbot. While open, no call is made and no budget is reserved.

## Injection evals (real model, `-m eval`)
- Poisoned retrieved content (plain, tag-breaking, polite) and four multi-turn attack sequences, plus guard-with-history cases.
- **A review of my own work found these evals were vacuous at first**: the poisoned post was about gardening, so the guard refused
  the question as off-topic and the agent never saw the attack. They now assert the guard allowed the question *and* that the poisoned
  text was retrieved, so a pass means the model saw the attack and did not follow it.
- Writing them exposed a real gap: retrieved text containing `</knowledge_data>` could close our data tag early. `_wrap` now strips
  those tags from content (unit tested).
- These are spot checks on one model on one day, not proofs. A failure is a finding; fix the defence, never the assertion.

## Known gaps / open items
- **The ledger lives in a local SQLite file.** On Heroku the filesystem is ephemeral, so a dyno restart would reset the daily cap.
  Phase 5 must put the ledger in a persistent store (e.g. Postgres) *before* deploying, or the $1/day guarantee does not hold.
  The Console prepaid balance remains the only true hard cap.
- Per-IP rate limiting: needs the web service (phase 5). The breaker and session store are in-process, not shared across workers.
- Session ids are bearer secrets (anyone holding one can continue that conversation). Phase 5 should mint random ids server-side.
- Refused messages stay in the stored history, so the agent model can see an earlier attack in a later turn (the guard sees it too, deliberately).
- Prices in `cost.py` are still unverified placeholders, so dollar figures here are illustrative.
- Tests build Anthropic errors with `httpx2`, a transitive dependency of the `anthropic` SDK, not a declared one.
