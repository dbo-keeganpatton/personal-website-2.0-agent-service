from pathlib import Path
from typing import Any

import pytest
from fakes import ScriptedModel, build_test_service, reply, tool_call

from site_agent.agent import ask
from site_agent.auth import SessionTokens, bearer_token, key_matches
from site_agent.config import Settings
from site_agent.limits import ConcurrencyLimiter, IpRateLimiter, normalize_ip

SECRET = "s" * 40


def test_tokens_roundtrip_and_reject_tampering() -> None:
    tokens = SessionTokens(SECRET)
    token, session_id = tokens.mint()
    assert tokens.verify(token) == session_id and token.startswith(session_id + ".")
    assert len(session_id) == 24 and token != tokens.mint()[0]  # random every time
    tampered = [
        token[:-1] + ("A" if token[-1] != "A" else "B"),  # flipped signature char
        "X" + token[1:],  # changed id
        session_id,  # no signature
        token + "x",
        "",
        None,
        "." + token.split(".")[1],
    ]
    assert [tokens.verify(t) for t in tampered] == [None] * len(tampered)
    assert SessionTokens("t" * 40).verify(token) is None  # another secret


def test_short_secrets_are_refused() -> None:
    with pytest.raises(ValueError):
        SessionTokens("short")


def test_minted_session_ids_satisfy_the_store_rules() -> None:
    from site_agent.store import valid_session_id

    tokens = SessionTokens(SECRET)
    assert all(valid_session_id(tokens.mint()[1]) for _ in range(50))


def test_key_comparison_fails_closed() -> None:
    assert key_matches("abc", "abc")
    assert not key_matches("abd", "abc") and not key_matches(None, "abc") and not key_matches("", "")
    assert not key_matches("anything", "")  # an unset server key never matches
    assert bearer_token("Bearer tok") == "tok" and bearer_token("bearer tok") == "tok"
    assert bearer_token("Basic tok") is None and bearer_token("Bearer") is None and bearer_token(None) is None


def test_rate_limiter_window_slides_and_rejections_do_not_extend_it() -> None:
    now = [0.0]
    limiter = IpRateLimiter(2, 100, clock=lambda: now[0])
    assert limiter.check("a") is None
    now[0] = 10
    assert limiter.check("a") is None
    now[0] = 20
    retry = limiter.check("a")
    assert retry == pytest.approx(80)  # the oldest hit (t=0) leaves the window at t=100
    now[0] = 99
    assert limiter.check("a") is not None  # still limited; the rejections above did not push the window out
    now[0] = 101
    assert limiter.check("a") is None
    assert limiter.check("b") is None  # other keys independent


def test_rate_limiter_memory_is_bounded() -> None:
    limiter = IpRateLimiter(1, 1000, max_tracked=100)
    for i in range(1000):
        limiter.check(f"10.0.{i // 250}.{i % 250}")
    assert len(limiter._hits) == 100


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("203.0.113.7", "203.0.113.7"),
        (" 203.0.113.7 ", "203.0.113.7"),
        ("2001:db8:1:2:3:4:5:6", "2001:db8:1:2::"),
        ("::1", "::"),
        ("garbage", "unknown"),
        ("999.1.1.1", "unknown"),
        ("", "unknown"),
        (None, "unknown"),
        ("1.2.3.4, 5.6.7.8", "unknown"),  # a list is not an address: never trust it as one
        ("::ffff:1.2.3.4", "1.2.3.4"),  # IPv4-mapped IPv6 is the IPv4 client, not one shared /64 bucket
        ("::ffff:5.6.7.8", "5.6.7.8"),
    ],
)
def test_ip_normalisation(raw: str | None, expected: str) -> None:
    assert normalize_ip(raw) == expected


def test_concurrency_limiter() -> None:
    c = ConcurrencyLimiter(2)
    assert c.try_acquire() and c.try_acquire() and not c.try_acquire()
    c.release()
    assert c.try_acquire() and c.active == 2
    for _ in range(5):
        c.release()
    assert c.active == 0  # releasing too often can't go negative and mint extra capacity


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.chdir(tmp_path)
    return Settings()


def test_stage_callback_failures_never_break_a_turn(tmp_path: Path, settings: Settings) -> None:
    svc = build_test_service(tmp_path, settings, ScriptedModel(messages=iter([tool_call("get_about"), reply("done")])))

    def exploding(stage: str) -> None:
        raise RuntimeError("ui bug")

    r = ask("hello there", svc.graph, settings, "session-0001", on_stage=exploding)
    assert r.answer == "done" and r.allowed


def test_a_refused_turn_reports_only_the_first_stage(tmp_path: Path, settings: Settings) -> None:
    svc = build_test_service(tmp_path, settings, ScriptedModel(messages=iter([])), decision="refuse")
    stages: list[Any] = []
    r = ask("where does he live", svc.graph, settings, "session-0001", on_stage=stages.append)
    assert not r.allowed and stages == ["checking"]
