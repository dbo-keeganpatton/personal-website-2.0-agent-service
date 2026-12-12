# Chat API contract (phase 5)

Three parties: **browser** -> **site** (Next.js route `/api/chat`) -> **agent service** (this repo, FastAPI).
The browser never talks to the agent service and never sees its URL or key.

## Agent service (`AGENT_SERVICE_URL`)

### `GET /healthz`
No auth. `200 {"ok": true}`.

### `POST /v1/chat`
Headers:
- `Authorization: Bearer <AGENT_SERVICE_KEY>` (required; `401` otherwise)
- `X-Client-IP: <ip>` (the visitor's IP, trusted ONLY because the caller holds the key; used for per-IP rate limits).
  Validated as an IP address; anything else (or a missing header) falls into one shared `unknown` bucket. IPv6 is bucketed by /64.
- `Content-Type: application/json`

Body: `{"message": string (1..1000 chars after trim), "session": string | null}`.
`session` is the opaque signed token from a previous response (`X-Agent-Session`). Omit/null to start a new conversation.
A token the service didn't mint (or that was tampered with) is treated as "no session" and a new one is issued.

Success: `200`, `Content-Type: text/event-stream`, header `X-Agent-Session: <token>` (always present; store it and send it back).
Events (each `event: <name>\ndata: <json>\n\n`), in this order:
1. `status` (zero or more): `{"stage": "checking" | "thinking" | "searching" | "reviewing"}`: progress hints for the UI.
2. `delta` (one or more): `{"text": "..."}`: consecutive pieces of the FINAL answer. The answer is only released after the
   output filter has approved it, so deltas are chunks of finished text, not live model tokens.
3. `done` (exactly once, last): `{"allowed": bool, "degraded": bool}`.
   - `allowed=false`: the guard refused or a limit was hit; `delta` carries a polite refusal.
   - `degraded=true`: the assistant is unavailable (budget, provider trouble, store trouble); `delta` carries the friendly
     "unavailable, use the contact form" text. This is a normal `200`, not an error.

Errors (JSON `{"error": "<code>", "message": "<safe, user-facing text>"}`):
| status | error | meaning |
|---|---|---|
| 400 | `invalid_request` | bad JSON, missing/oversized/empty message |
| 401 | `unauthorized` | missing/wrong key (a site misconfiguration, never shown to visitors as-is) |
| 429 | `rate_limited` | per-IP limit; header `Retry-After: <seconds>` |
| 503 | `busy` | too many conversations in flight right now; header `Retry-After` |
| 500 | `internal` | unexpected; no details leaked |

The service never returns stack traces, upstream provider errors, prices, budgets or internal ids.

## Site route `POST /api/chat` (same origin as the page)

Browser -> site: `{"message": string}`; the conversation token lives in an `httpOnly` cookie `agent_session`
(`SameSite=Lax`, `Secure` in production, `Path=/api/chat`, `Max-Age=86400`), never in JS-readable storage.

Site -> service: forwards `message`, the cookie value as `session`, the key, and `X-Client-IP`. The IP is the LAST entry of
`X-Forwarded-For` (Heroku's router appends the real client address; earlier entries are client-supplied and spoofable).
On success it sets/refreshes the cookie from the `X-Agent-Session` response header and streams the SSE body straight through
(same events as above). On any upstream failure it returns a JSON error with a friendly `message` and an appropriate status
(`429` passes through with `Retry-After`; everything else upstream becomes `503 {"error":"unavailable", ...}`).

The site validates the message itself (string, 1..1000 chars) and has its own small per-IP limit, a first layer in front of the service's.
Timeouts: abort the upstream request after 60s. The timer covers the WHOLE stream (connection, model turn and chunk delivery),
not just the wait for headers; a typical turn takes 2-6s.

## Feature flag
`GET /api/chat` -> `200 {"enabled": boolean}` (`no-store`): true only when `AGENT_SERVICE_URL` and `AGENT_SERVICE_KEY` are both
set. It never contacts the agent service and never reveals the URL or key. The widget calls it once on mount and renders nothing
unless `enabled` is true (any error counts as disabled). With the vars unset, `POST /api/chat` returns `503 {"error":"unavailable"}`.
Merging the widget therefore changes nothing visible in production until those config vars are set, and the site's pages stay
statically prerendered (the check happens in the browser, not at render time).
Pages must never call the agent at render time; only a visitor's submitted message may.

## Privacy
Neither side logs message text or answers. Log only: request id, outcome, status, latency, and (service) cost.
