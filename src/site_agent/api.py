"""The web service: a thin, defensive HTTP layer over `ChatService`. See docs/api-contract.md for the wire format.

Defence order for POST /v1/chat: Bearer key -> bounded body -> schema -> per-IP rate limit -> concurrency slot ->
signed session -> the turn (in a worker thread, so a slow model never blocks the event loop and a disconnected client
can't abandon a half-settled budget reservation). Nothing about the message or the answer is ever logged.
"""

import asyncio
import json
import logging
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from functools import wraps
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, ValidationError

from site_agent.auth import MIN_SECRET_CHARS, SessionTokens, bearer_token, key_matches
from site_agent.chat import ChatService
from site_agent.config import Settings
from site_agent.limits import ConcurrencyLimiter, IpRateLimiter, normalize_ip
from site_agent.pipeline import Result
from site_agent.resilience import UNAVAILABLE_MESSAGE
from site_agent.store import StoreError

log = logging.getLogger(__name__)

MAX_BODY_BYTES = 8192
TURN_WAIT_SECONDS = 150.0  # the model client times out at 30s per call; this only guards against a lost worker
HEARTBEAT_SECONDS = 15.0  # an SSE comment keeps proxies (Heroku drops idle streams after ~55s) from closing a slow turn
BODY_TIMEOUT_SECONDS = 10.0


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str
    session: str | None = None


def sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


def chunk_text(text: str, size: int) -> list[str]:
    """Split into pieces of about `size` chars on word boundaries; joining the pieces always reproduces `text`."""
    pieces: list[str] = []
    current = ""
    for token in re.findall(r"\S+\s*|\s+", text):
        if current and len(current) + len(token) > size:
            pieces.append(current)
            current = ""
        current += token
    if current:
        pieces.append(current)
    return pieces


def validate_for_serving(settings: Settings) -> None:
    """Refuse to start without real secrets: an unauthenticated public LLM endpoint is a budget hole."""
    problems = []
    if len(settings.service_api_key) < MIN_SECRET_CHARS:
        problems.append(f"SERVICE_API_KEY must be at least {MIN_SECRET_CHARS} characters")
    if len(settings.session_secret) < MIN_SECRET_CHARS:
        problems.append(f"SESSION_SECRET must be at least {MIN_SECRET_CHARS} characters")
    if settings.service_api_key and settings.service_api_key == settings.session_secret:
        problems.append("SERVICE_API_KEY and SESSION_SECRET must differ")
    if not settings.anthropic_api_key:
        problems.append("ANTHROPIC_API_KEY is not set")
    if problems:
        raise ValueError("refusing to start: " + "; ".join(problems))


FIXED_REASONS = frozenset(
    {
        "kill switch",
        "empty or too long",
        "invalid session id",
        "invalid input",
        "output filter",
        "step limit",
        "context limit",
    }
)


def loggable_outcome(result: Result) -> str:
    """A category safe to log. `reason` is often the guard model's free text, which paraphrases the visitor's words."""
    if result.degraded or result.reason in FIXED_REASONS:
        return result.reason  # degraded reasons are fixed strings chosen by our code
    return "answered" if result.allowed else "refused"


def _error(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse(
        {"error": code, "message": message},
        status_code=status,
        headers={"Cache-Control": "no-store", **(headers or {})},
    )


def guarded(handler: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Turn any unexpected error into a clean 500 WITHOUT re-raising. Starlette re-raises after its own handler, and
    uvicorn then logs the full traceback including the exception message, which can echo visitor text."""

    @wraps(handler)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return await handler(*args, **kwargs)
        except Exception as e:
            log.error("unhandled error in %s: %s", handler.__name__, type(e).__name__)
            return _error(500, "internal", "Something went wrong.")

    return wrapper


async def read_body_with_timeout(request: Request, timeout: float = BODY_TIMEOUT_SECONDS) -> bytes | None:
    """`_read_body`, but a stalled client can't hold the connection open forever. A timeout is an invalid request."""
    try:
        return await asyncio.wait_for(_read_body(request), timeout)
    except TimeoutError:
        return None


async def _read_body(request: Request) -> bytes | None:
    """Read at most MAX_BODY_BYTES (works with or without Content-Length). None means too large."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        return None
    body = b""
    async for part in request.stream():
        body += part
        if len(body) > MAX_BODY_BYTES:
            return None
    return body


def create_app(service: ChatService, settings: Settings, *, validate: bool = True) -> FastAPI:
    if validate:
        validate_for_serving(settings)
    tokens = SessionTokens(settings.session_secret)
    limiter = IpRateLimiter(settings.rate_limit_per_ip, settings.rate_window_seconds)
    slots = ConcurrencyLimiter(settings.max_concurrent_turns)
    started = time.monotonic()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)  # no self-documenting surface on a private API
    app.state.limiter, app.state.slots, app.state.tokens = limiter, slots, tokens  # exposed for tests and ops tooling

    def authorized(request: Request) -> bool:
        return key_matches(bearer_token(request.headers.get("authorization")), settings.service_api_key)

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception) -> JSONResponse:
        log.error("unhandled error in request: %s", type(exc).__name__)  # type only: messages can echo user input
        return _error(500, "internal", "Something went wrong.")

    @app.get("/healthz")
    async def healthz() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/v1/status")
    @guarded
    async def status(request: Request) -> JSONResponse:
        """Owner-only view of today's spend. Needed because the ledger resets on restart (see PLAN.md)."""
        if not authorized(request):
            return _error(401, "unauthorized", "Unauthorized.")
        try:
            spent = service.ledger.spent_today()
        except StoreError:
            return _error(503, "unavailable", "Budget store unavailable.")
        return JSONResponse(
            {
                "spent_today_usd": round(spent, 4),
                "daily_budget_usd": settings.daily_budget_usd,
                "breaker_open": service.breaker.is_open,
                "turns_in_flight": slots.active,
                "uptime_seconds": int(time.monotonic() - started),
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.post("/v1/chat")
    @guarded
    async def chat(request: Request) -> Any:
        if not authorized(request):  # checked before reading the body, so strangers can't make us parse anything
            return _error(401, "unauthorized", "Unauthorized.")
        body = await read_body_with_timeout(request)
        if body is None:
            return _error(400, "invalid_request", "Request too large.")
        try:
            req = ChatRequest.model_validate_json(body)
        except ValidationError:
            return _error(400, "invalid_request", "Invalid request.")
        message = req.message.strip()
        if not message or len(message) > settings.max_input_chars:
            return _error(400, "invalid_request", f"Messages must be 1 to {settings.max_input_chars} characters.")

        # Busy is checked first so a "busy" answer doesn't cost the visitor one of their rate-limited requests.
        if not slots.try_acquire():
            return _error(503, "busy", "The assistant is busy. Please try again in a moment.", {"Retry-After": "5"})
        retry = limiter.check(normalize_ip(request.headers.get("x-client-ip")))
        if retry is not None:
            slots.release()
            wait = str(int(retry) + 1)
            return _error(429, "rate_limited", "Too many messages. Please try again later.", {"Retry-After": wait})

        verified = tokens.verify(req.session)
        if verified is not None and req.session is not None:
            token, session_id = req.session, verified
        else:
            token, session_id = tokens.mint()  # unknown, tampered or missing token: start a new conversation
        request_id = uuid.uuid4().hex[:12]
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def deliver(item: tuple[str, Any]) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, item)
            except RuntimeError:  # the event loop is closing (shutdown): nobody is listening any more
                pass

        def notify(stage: str) -> None:
            deliver(("status", stage))

        def work() -> None:
            began = time.monotonic()
            try:
                result = service.ask(message, session_id, notify)
            except Exception as e:  # ChatService is built not to raise; this is the belt to its braces
                log.error("turn raised past ChatService: %s", type(e).__name__)
                result = Result(UNAVAILABLE_MESSAGE, False, "internal error", 0.0, degraded=True)
            finally:
                slots.release()  # only when the turn is truly finished, even if the client has long gone
            elapsed_ms = (time.monotonic() - began) * 1000
            log.info(
                "chat request_id=%s outcome=%s allowed=%s degraded=%s cost_usd=%.5f ms=%d",
                *(request_id, loggable_outcome(result), result.allowed, result.degraded, result.cost_usd, elapsed_ms),
            )
            deliver(("result", result))

        try:
            threading.Thread(target=work, daemon=True, name=f"turn-{request_id}").start()
        except RuntimeError:  # the OS refused a thread: give the slot back instead of leaking it
            slots.release()
            log.error("could not start a worker thread")
            return _error(503, "busy", "The assistant is busy. Please try again in a moment.", {"Retry-After": "5"})

        async def events() -> AsyncIterator[bytes]:
            result: Result
            waited = 0.0
            while True:
                try:
                    kind, payload = await asyncio.wait_for(queue.get(), HEARTBEAT_SECONDS)
                except TimeoutError:
                    waited += HEARTBEAT_SECONDS
                    if waited >= TURN_WAIT_SECONDS:
                        result = Result(UNAVAILABLE_MESSAGE, False, "timeout", 0.0, degraded=True)
                        break
                    yield b": keepalive\n\n"  # an SSE comment: clients ignore it, proxies see traffic
                    continue
                if kind == "result":
                    result = payload
                    break
                yield sse("status", {"stage": payload})
            for piece in chunk_text(result.answer, settings.stream_chunk_chars) or [""]:  # always at least one delta
                yield sse("delta", {"text": piece})
                if settings.stream_delay_seconds:
                    await asyncio.sleep(settings.stream_delay_seconds)
            yield sse("done", {"allowed": result.allowed, "degraded": result.degraded})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-store, no-transform",
                "X-Accel-Buffering": "no",
                "X-Agent-Session": token,
                "X-Request-ID": request_id,
            },
        )

    return app
