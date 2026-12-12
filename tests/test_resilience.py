import anthropic
import httpx2 as httpx
import pytest

from site_agent.resilience import CircuitBreaker, classify, trip_seconds

REQ = httpx.Request("POST", "http://example.test/v1/messages")


def status_error(cls: type[anthropic.APIStatusError], status: int, msg: str) -> anthropic.APIStatusError:
    return cls(msg, response=httpx.Response(status, request=REQ), body=None)


@pytest.mark.parametrize(
    ("exc", "kind"),
    [
        (status_error(anthropic.BadRequestError, 400, "Your credit balance is too low to access the API"), "billing"),
        (status_error(anthropic.BadRequestError, 400, "messages: invalid"), "unknown"),
        (status_error(anthropic.AuthenticationError, 401, "invalid x-api-key"), "auth"),
        (status_error(anthropic.PermissionDeniedError, 403, "forbidden"), "auth"),
        (status_error(anthropic.RateLimitError, 429, "slow down"), "rate_limit"),
        (status_error(anthropic.InternalServerError, 500, "oops"), "provider"),
        (anthropic.APITimeoutError(request=REQ), "network"),
        (anthropic.APIConnectionError(request=REQ), "network"),
        (RuntimeError("our own bug"), "unknown"),
    ],
)
def test_classify(exc: BaseException, kind: str) -> None:
    assert classify(exc) == kind


def test_breaker_opens_then_closes_with_time() -> None:
    now = [100.0]
    b = CircuitBreaker(clock=lambda: now[0])
    assert not b.is_open
    b.trip(300)
    assert b.is_open
    now[0] += 299
    assert b.is_open
    now[0] += 2
    assert not b.is_open


def test_a_short_trip_never_shortens_a_long_one() -> None:
    now = [0.0]
    b = CircuitBreaker(clock=lambda: now[0])
    b.trip(300)
    b.trip(30)
    now[0] = 200
    assert b.is_open


def test_trip_durations() -> None:
    assert trip_seconds("billing", 300) == trip_seconds("auth", 300) == 300
    assert trip_seconds("rate_limit", 300) == 30
    assert trip_seconds("unknown", 300) == 0  # our own bugs must not silently disable the chatbot for minutes
