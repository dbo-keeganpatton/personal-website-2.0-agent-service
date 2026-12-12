"""Graceful degradation: classify provider failures and stop hammering a provider that is refusing us.

Only the chatbot may be affected by agent/billing failures (PLAN.md). A billing or auth error trips the breaker so the
service stops making doomed calls (and stops reserving budget for them) for a few minutes.
"""

import logging
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import anthropic

log = logging.getLogger(__name__)

ErrorKind = Literal["billing", "auth", "rate_limit", "network", "provider", "unknown"]
UNAVAILABLE_MESSAGE = (
    "The assistant is unavailable right now. You can still reach Keegan through the contact form on this site."
)


def describe(exc: BaseException) -> str:
    """The exception's type and where it was raised, WITHOUT its message: messages can echo a visitor's text."""
    frames = traceback.extract_tb(exc.__traceback__)[-3:]
    where = " <- ".join(f"{Path(f.filename).name}:{f.lineno} in {f.name}" for f in reversed(frames)) or "unknown"
    status = getattr(exc, "status_code", None)
    return f"{type(exc).__name__}{f' (HTTP {status})' if status else ''} at {where}"


def _api_message(exc: BaseException) -> str:
    return str(getattr(exc, "message", "") or "").strip().lower()


def classify(exc: BaseException) -> ErrorKind:
    if isinstance(exc, anthropic.AuthenticationError | anthropic.PermissionDeniedError):
        return "auth"
    if isinstance(exc, anthropic.RateLimitError):
        return "rate_limit"
    if isinstance(exc, anthropic.APITimeoutError | anthropic.APIConnectionError):
        return "network"
    if isinstance(exc, anthropic.APIStatusError) and exc.status_code == 402:
        return "billing"
    if isinstance(exc, anthropic.BadRequestError) and _api_message(exc).startswith("your credit balance"):
        return "billing"  # the provider's own sentence STARTS with this; text echoed from a visitor would not
    if isinstance(exc, anthropic.APIStatusError) and exc.status_code >= 500:
        return "provider"
    return "unknown"


class CircuitBreaker:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self.open_until = 0.0

    @property
    def is_open(self) -> bool:
        return self.clock() < self.open_until

    def trip(self, seconds: float) -> None:
        self.open_until = max(self.open_until, self.clock() + seconds)


def trip_seconds(kind: ErrorKind, long_seconds: float) -> float:
    """Billing/auth need a human, so stay open long; transient provider trouble gets a short cool-off."""
    if kind in ("billing", "auth"):
        return long_seconds
    if kind in ("rate_limit", "network", "provider"):
        return 30.0
    return 0.0


def log_failure(kind: ErrorKind, exc: BaseException) -> None:
    if kind in ("billing", "auth"):
        # The kind alone says what to do; the provider's message is never logged (it could echo visitor text).
        log.critical(
            "ALERT: provider %s error, the owner must act (top up credits / check the API key): %s", kind, describe(exc)
        )
    else:
        log.error("provider failure (%s): %s", kind, describe(exc))


def charge_recorded_only(kind: ErrorKind) -> bool:
    """These rejections happen before any model work, so only usage already recorded in the turn is billable."""
    return kind in ("billing", "auth", "rate_limit")
