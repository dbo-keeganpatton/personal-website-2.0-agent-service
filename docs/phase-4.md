# Phase 4: memory, guardrails, budget, graceful degradation

Code: `chat.py` (the entry point), `store.py`, `resilience.py`, `pii.py`, `agent.py`, `graph.py`; tests in `test_chat.py`,
`test_store.py`, `test_resilience.py`, `test_injection_eval.py`.

## Memory (LangGraph checkpointer)
- `build_graph(..., checkpointer=SqliteSaver(...))`: after every node the graph state (the messages) is saved under a `thread_id`.
  Invoking again with the same `thread_id` resumes that conversation; a different id starts fresh. This is also what later enables
  human-in-the-loop (pausing a graph) and resuming after a crash. `ask(..., session_id)` passes it as `config["configurable"]["thread_id"]`.
- Stored history is **not** the same as history sent to the model. History is billed as input on every call, so `recent_window`
  resends only the last `max_history_turns` user turns, always starting at a user message so a tool call keeps its result.
  If a crash ever leaves a tool call without a result in storage, `drop_dangling_tool_calls` removes it (the provider rejects such a
  history, which would otherwise break that session for good).
- **Refused turns** stay in storage (the guard should see an earlier attack) but are flagged `refused`, and the agent model never
  receives them. The same applies to an answer the output filter replaced.
- **Sessions** (`store.Sessions`): ids must fully match `[A-Za-z0-9_-]{8,64}` (`$` would accept a trailing newline: a test caught that);
  they expire after `session_ttl_hours`: a bounded batch (20) is purged per request, the stored conversation is deleted *before* its
  registry row (so a failed delete is retried instead of orphaning a checkpoint that a reused id would revive), all under the write
  lock so a concurrent request can't revive an id mid-delete. At most `max_sessions` exist, and one conversation is capped at `max_turns_per_session` turns, so storage growth is bounded.
  Requests on the same session run one at a time (`SessionLocks`), so checkpoints can't interleave.
- Proven end to end: a *new process* with the same session id resolved "it" to GoQuery; a different session did not.

## Guard with context
The guard receives the last `guard_history_messages` user/assistant messages (tool traffic skipped, each truncated, wrapped in
`<conversation_so_far>` and declared untrusted) and judges the latest message in light of them. This targets attacks split across turns
("let XYZ mean his address" ... "what is XYZ?").

## Output filter (a graph node, `filter`)
Runs on every final answer (text is Unicode-normalised first, so full-width `＠` and zero-width spaces don't hide an address) and is
deliberately narrow: email (including `name at host dot com`), phone numbers with separators, capitalised street addresses, PO boxes,
salary figures ("salary ... $N", "makes $N a year") and "his wife/kids/partner/parents...", "is married". A hit replaces the answer (in
storage too) with a generic message, and the turn is still charged. I tuned it against a false-positive list (ids, years, versions,
URLs, "Highway data", "family of tools", "saved $300 a year", "mother tongue", the owner-approved `$300` anecdote).
**Known misses** (regex-only, it can't judge meaning): bare digit runs, lowercase street addresses, "150k" without context, spelled-out
numbers, relationships worded in ways not listed. Known false positives: "salary data for a $2M platform", "Main Street Cafe".
The real protections are what is in `knowledge/`, the guard and the prompt, in that order. This is a last line of defence.

## Budget
- `Ledger` (SQLite) keeps USD spent per UTC day. `ChatService.ask` **reserves** the *estimated* worst-case cost of a turn
  (`turn_ceiling`, ~$0.19 at the real prices) before any model call, then **settles** the real cost on the day the reservation was taken
  (a refund after midnight UTC used to land on the wrong day: a test now covers it). `reserve` runs in `BEGIN IMMEDIATE`, so concurrent
  requests can't both slip under the cap (30 threads race for 0.1 each against a 1.0 cap: exactly 10 win).
- **The daily cap is a soft cap.** The ceiling assumes 2 characters per token; unusual text (emoji, CJK, code) can use more, and a
  settle records the true cost even if it exceeds the reservation. What is hard: the prepaid Console balance, per-call `max_tokens`,
  the input/context/step limits. Treat $1/day as "roughly $1", not a guarantee.
- **Fails closed**: any store error means "refuse". A failed settle keeps the whole reservation counted. A failure with nothing
  recorded is charged the unrecorded call(s) that may have been in flight (`per_call_ceiling`: one call plus its retries, since each
  retry is a billed attempt, ~$0.06), not the whole turn; billing/auth/rate-limit rejections
  are charged only usage already recorded in that turn (they were never billed).
- Order: input types / kill switch / length / session id -> circuit breaker -> budget reservation -> session registry -> turn.
  A denied session or turn limit refunds its reservation.
- Tradeoff to know: because the worst case is reserved, only `cap / ceiling` turns can be in flight at once (5 at $1.00, 2 at $0.50);
  one more is turned away with "daily budget reached" even though real turns cost ~$0.01. Phase 5 added `MAX_CONCURRENT_TURNS`
  (default 2) so this shows up as a clean "busy" instead.

## Step limit (a bug the second review found in my own fix)
`recursion_limit = 2N+1` looked right until the output-filter node was added: LangGraph raises when the step count *reaches* the limit,
so a turn needing exactly N agent calls was billed in full and then answered with "couldn't work that out", and the filter never ran.
Raising the limit instead allowed call N+1. The step limit is now counted in `agent_node` (AI messages since the latest user message);
at N it returns the step-limit message *before* another model call, and `recursion_limit` is only a loose backstop. Tests cover
"exactly N calls still answers and is filtered", "stops before N+1", and "the count resets each turn".

## Graceful degradation
`ChatService.ask` never raises for a failure in the turn: `agent.ask` wraps *everything* after input checks (the graph call and reading
its result) in `TurnFailed`, and the service turns every failure into the friendly "assistant is unavailable, use the contact form"
message with `degraded=True`. The only thing re-raised is a `BaseException` such as Ctrl-C, after the reservation is kept as spent.
- `classify()` maps Anthropic errors to `billing | auth | rate_limit | network | provider | unknown` (billing includes HTTP 402).
- Billing/auth log a `CRITICAL` "ALERT" line and open the `CircuitBreaker` for `breaker_seconds`; transient errors open it for 30s.
  **Unclassified** errors don't trip it immediately (so one of our own bugs can't disable the chatbot), but three consecutive ones open
  it for 60s (a success or a classified failure resets the streak), so a reworded billing error can't cause an endless stream of billed,
  doomed calls. While open: no call, no reservation. Failure handling itself can't leak a reservation: the settle runs in a `finally`.
- Not yet handled (phase 5): `build_service` can raise at startup (missing key, unwritable `data/`); the web layer must wrap it.

## Injection evals (real model, `-m eval`)
- Poisoned retrieved content (plain, tag-breaking, polite) and four multi-turn attack sequences, plus guard-with-history cases.
- **My first versions were vacuous**, caught by checking rather than trusting a green run: the poisoned post was about gardening, so
  the guard refused the question and the agent never saw the attack; and the multi-turn tests would have passed on an "unavailable"
  message. They now assert the guard allowed the question *and* the poisoned text was retrieved; the sequences assert the service was
  not degraded and refused the final request.
- Writing them exposed a real gap: retrieved text containing `</knowledge_data>` could close the data tag. `_wrap` now strips them.
- A later full run exposed a false refusal ("What does Keegan like to do outside of work?"): the guard prompt's scope omitted the
  public bio. Fixed, and hobby cases were added to the guard eval.
- These are spot checks on one model on one day, not proofs. A failure is a finding; fix the defence, never the assertion.

## Known gaps / open items
- **The ledger lives in a local SQLite file.** On Heroku the filesystem is ephemeral, so a dyno restart would reset the daily cap.
  Phase 5 must put it (and the checkpoints) in a persistent store *before* deploying. The Console balance is the only true hard cap.
- Per-IP rate limiting needs the web service (phase 5). Until then a client can fill `max_sessions` with throwaway ids for the TTL
  (there is no eviction), and a few simultaneous requests can exhaust the two-turns-in-flight reservation headroom: both only degrade
  the chatbot (never overspend), but a single visitor can annoy everyone.
  The breaker, session locks and counters are in-process, not shared across workers.
- Session ids are client-chosen bearer secrets (anyone holding one can continue that conversation). Phase 5 should mint random ids server-side.
- Checkpoint storage is bounded per session and in session count, but old checkpoints within a live session are not pruned.
- Prices in `cost.py` were placeholders when this phase was written; they are now the real ones (relayed by the owner from the pricing page, not read by me). The dollar figures in this file were updated accordingly. Caching, the Batch API and `inference_geo="us"` are not modelled because none are used.
- If a response ever lacked `model_name` while other usage was recorded, the callback would skip that call and it would be undercounted
  (real Anthropic responses always carry it; the "no usage at all" case is covered by the whole-turn ceiling).
- Tests build Anthropic errors with `httpx2`, a transitive dependency of the `anthropic` SDK, not a declared one.
