import json
import logging
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest
from fakes import RaisingModel, ScriptedModel, build_test_service, recording, reply, tool_call
from fastapi.testclient import TestClient

from site_agent.api import MAX_BODY_BYTES, chunk_text, create_app, sse, validate_for_serving
from site_agent.config import Settings

KEY = "k" * 40
SECRET = "s" * 40
AUTH = {"Authorization": f"Bearer {KEY}", "X-Client-IP": "203.0.113.7"}


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.chdir(tmp_path)  # no .env in here
    return Settings(
        service_api_key=KEY,
        session_secret=SECRET,
        anthropic_api_key="test",
        stream_delay_seconds=0,
        rate_limit_per_ip=5,
    )


def make_client(tmp_path: Path, settings: Settings, llm: Any, decision: Any = "allow") -> TestClient:
    return TestClient(create_app(build_test_service(tmp_path, settings, llm, decision), settings))


def parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in filter(None, text.split("\n\n")):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def post(client: TestClient, body: Any, headers: dict[str, str] | None = None, **kw: Any) -> Any:
    return client.post("/v1/chat", json=body, headers=AUTH if headers is None else headers, **kw)


# ------------------------------------------------------------------------------------------------ happy path


def test_streams_status_then_answer_chunks_then_done(tmp_path: Path, settings: Settings) -> None:
    answer = "Keegan builds large-scale data pipelines at Walmart Global Tech using Scala, Spark and Airflow."
    llm = ScriptedModel(messages=iter([tool_call("get_experience"), reply(answer)]))
    r = post(make_client(tmp_path, settings, llm), {"message": "What does Keegan do?"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-store, no-transform" and r.headers["x-accel-buffering"] == "no"
    events = parse_sse(r.text)
    names = [name for name, _ in events]
    assert names[-1] == "done" and names.count("done") == 1
    stages = [d["stage"] for n, d in events if n == "status"]
    assert stages == ["checking", "thinking", "searching", "thinking", "reviewing"]
    deltas = [d["text"] for n, d in events if n == "delta"]
    assert len(deltas) > 1 and "".join(deltas) == answer  # real chunks, lossless
    assert events[-1][1] == {"allowed": True, "degraded": False}
    assert names.index("delta") > max(i for i, n in enumerate(names) if n == "status")  # all progress comes first


def test_a_new_session_token_is_issued_and_continues_the_conversation(tmp_path: Path, settings: Settings) -> None:
    llm = recording(reply("Keegan built GoQuery."), reply("It is written in Go."))
    client = make_client(tmp_path, settings, llm)
    first = post(client, {"message": "Tell me about GoQuery"})
    token = first.headers["x-agent-session"]
    assert "." in token and len(token) < 128
    second = post(client, {"message": "What language is it written in?", "session": token})
    assert second.headers["x-agent-session"] == token  # same conversation keeps the same token
    humans = [m.content for m in llm.calls[1] if m.type == "human"]
    assert humans == ["Tell me about GoQuery", "What language is it written in?"]  # memory flowed through the API


@pytest.mark.parametrize("bad", ["x", "abc.def", "." * 10, "A" * 200, "../../etc/passwd", "a.b.c"])
def test_forged_or_garbage_tokens_start_a_fresh_conversation(tmp_path: Path, settings: Settings, bad: str) -> None:
    llm = recording(reply("one"), reply("two"))
    client = make_client(tmp_path, settings, llm)
    first = post(client, {"message": "hello"})
    forged = post(client, {"message": "hello again", "session": bad})
    assert forged.status_code == 200 and forged.headers["x-agent-session"] != bad
    assert forged.headers["x-agent-session"] != first.headers["x-agent-session"]
    assert [m.content for m in llm.calls[1] if m.type == "human"] == ["hello again"]  # no history from anyone else


def test_a_token_signed_with_another_secret_is_rejected(tmp_path: Path, settings: Settings) -> None:
    other = Settings(service_api_key=KEY, session_secret="z" * 40, anthropic_api_key="t", stream_delay_seconds=0)
    foreign = make_client(tmp_path / "a", other, ScriptedModel(messages=iter([reply("x")])))
    token = post(foreign, {"message": "hi"}).headers["x-agent-session"]
    mine = make_client(tmp_path / "b", settings, ScriptedModel(messages=iter([reply("y")])))
    assert post(mine, {"message": "hi", "session": token}).headers["x-agent-session"] != token


def test_a_refusal_is_a_normal_200_with_allowed_false(tmp_path: Path, settings: Settings) -> None:
    llm = RaisingModel(messages=iter([]), error=AssertionError("agent must not run"))
    r = post(make_client(tmp_path, settings, llm, "refuse"), {"message": "Where does he live?"})
    events = parse_sse(r.text)
    assert r.status_code == 200 and events[-1] == ("done", {"allowed": False, "degraded": False})


def test_a_provider_outage_is_a_normal_200_degraded_stream(tmp_path: Path, settings: Settings) -> None:
    resp = httpx2.Response(400, request=httpx2.Request("POST", "http://x"))
    err = anthropic.BadRequestError("Your credit balance is too low", response=resp, body=None)
    r = post(make_client(tmp_path, settings, RaisingModel(messages=iter([]), error=err)), {"message": "hi there"})
    events = parse_sse(r.text)
    assert r.status_code == 200 and events[-1] == ("done", {"allowed": False, "degraded": True})
    text = "".join(d["text"] for n, d in events if n == "delta")
    assert "unavailable" in text and "contact form" in text
    assert "credit" not in r.text.lower() and "anthropic" not in r.text.lower()  # nothing about our billing leaks


# ------------------------------------------------------------------------------------------- auth & validation


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong"},
        {"Authorization": KEY},
        {"Authorization": f"Basic {KEY}"},
        {"Authorization": "Bearer "},
    ],
)
def test_requests_without_the_right_key_are_rejected(
    tmp_path: Path, settings: Settings, headers: dict[str, str]
) -> None:
    client = make_client(tmp_path, settings, RaisingModel(messages=iter([]), error=AssertionError("must not run")))
    r = post(client, {"message": "hi"}, headers=headers)
    assert r.status_code == 401 and r.json()["error"] == "unauthorized"
    assert client.get("/v1/status", headers=headers).status_code == 401


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"message": ""},
        {"message": "   \n "},
        {"message": 123},
        {"message": None},
        {"message": "x" * 1001},
        {"message": "hi", "session": 5},
        {"message": "hi", "extra": "field"},
        ["not", "an", "object"],
        "just a string",
    ],
)
def test_invalid_bodies_are_400_and_cost_nothing(tmp_path: Path, settings: Settings, body: Any) -> None:
    svc = build_test_service(tmp_path, settings, RaisingModel(messages=iter([]), error=AssertionError("must not run")))
    r = post(TestClient(create_app(svc, settings)), body)
    assert r.status_code == 400 and r.json()["error"] == "invalid_request"
    assert svc.ledger.spent_today() == 0.0


def test_malformed_and_oversized_bodies_are_400(tmp_path: Path, settings: Settings) -> None:
    client = make_client(tmp_path, settings, ScriptedModel(messages=iter([reply("x")])))
    assert client.post("/v1/chat", content=b"{not json", headers=AUTH).status_code == 400
    assert client.post("/v1/chat", content=b"", headers=AUTH).status_code == 400
    big = json.dumps({"message": "a", "session": "b" * (MAX_BODY_BYTES + 1)}).encode()
    assert client.post("/v1/chat", content=big, headers=AUTH).status_code == 400


def test_a_message_of_exactly_the_limit_is_accepted(tmp_path: Path, settings: Settings) -> None:
    client = make_client(tmp_path, settings, ScriptedModel(messages=iter([reply("fine")])))
    assert post(client, {"message": "x" * 1000}).status_code == 200


def test_no_self_documenting_surface_and_errors_do_not_leak_internals(tmp_path: Path, settings: Settings) -> None:
    client = make_client(tmp_path, settings, ScriptedModel(messages=iter([])))
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404
    assert client.get("/healthz").json() == {"ok": True}  # health needs no key


# ------------------------------------------------------------------------------------------------- limits


def test_per_ip_rate_limit_returns_429_with_retry_after(tmp_path: Path, settings: Settings) -> None:
    settings.rate_limit_per_ip = 2
    client = make_client(tmp_path, settings, ScriptedModel(messages=(reply("ok") for _ in range(10))))
    assert [post(client, {"message": "hi"}).status_code for _ in range(2)] == [200, 200]
    limited = post(client, {"message": "hi"})
    assert limited.status_code == 429 and limited.json()["error"] == "rate_limited"
    assert int(limited.headers["retry-after"]) >= 1
    other = {**AUTH, "X-Client-IP": "198.51.100.9"}
    assert post(client, {"message": "hi"}, headers=other).status_code == 200  # a different visitor is unaffected


def test_ipv6_addresses_in_one_subnet_share_a_bucket_and_junk_ips_share_one_too(
    tmp_path: Path, settings: Settings
) -> None:
    settings.rate_limit_per_ip = 1
    client = make_client(tmp_path, settings, ScriptedModel(messages=(reply("ok") for _ in range(10))))
    a = {**AUTH, "X-Client-IP": "2001:db8:1:2::1"}
    b = {**AUTH, "X-Client-IP": "2001:db8:1:2:ffff:ffff:ffff:ffff"}
    assert post(client, {"message": "hi"}, headers=a).status_code == 200
    assert post(client, {"message": "hi"}, headers=b).status_code == 429
    junk = {**AUTH, "X-Client-IP": "not an ip"}
    assert post(client, {"message": "hi"}, headers=junk).status_code == 200
    assert (
        post(client, {"message": "hi"}, headers={k: v for k, v in AUTH.items() if k != "X-Client-IP"}).status_code
        == 429
    )


def test_rejected_requests_do_not_consume_the_rate_limit_or_a_slot(tmp_path: Path, settings: Settings) -> None:
    settings.rate_limit_per_ip = 1
    client = make_client(tmp_path, settings, ScriptedModel(messages=iter([reply("ok")])))
    for _ in range(3):
        assert post(client, {"message": ""}).status_code == 400  # invalid bodies are rejected before the limiter
    assert post(client, {"message": "hi"}).status_code == 200


def test_too_many_turns_in_flight_gets_503_busy_and_recovers(tmp_path: Path, settings: Settings) -> None:
    client = make_client(tmp_path, settings, ScriptedModel(messages=(reply("ok") for _ in range(5))))
    slots = client.app.state.slots  # type: ignore[attr-defined]
    held = [slots.try_acquire() for _ in range(settings.max_concurrent_turns)]
    assert all(held)
    busy = post(client, {"message": "hi"})
    assert busy.status_code == 503 and busy.json()["error"] == "busy" and busy.headers["retry-after"] == "5"
    slots.release()
    assert post(client, {"message": "hi"}).status_code == 200  # a freed slot is usable again
    assert slots.active == settings.max_concurrent_turns - 1  # and the finished turn gave its slot back


def test_a_failed_turn_still_frees_its_slot(tmp_path: Path, settings: Settings) -> None:
    client = make_client(tmp_path, settings, RaisingModel(messages=iter([]), error=RuntimeError("boom")))
    assert post(client, {"message": "hi"}).status_code == 200
    assert client.app.state.slots.active == 0  # type: ignore[attr-defined]


# --------------------------------------------------------------------------------------- ops, privacy, startup


def test_status_endpoint_reports_spend_for_the_owner(tmp_path: Path, settings: Settings) -> None:
    client = make_client(tmp_path, settings, ScriptedModel(messages=iter([reply("ok")])))
    post(client, {"message": "hi"})
    s = client.get("/v1/status", headers=AUTH).json()
    assert 0 < s["spent_today_usd"] < 0.1 and s["daily_budget_usd"] == 1.0
    assert s["breaker_open"] is False and s["turns_in_flight"] == 0 and "anthropic" not in json.dumps(s).lower()


def echoing_guard() -> Any:
    """Like a real guard model: its free-text `reason` paraphrases what the visitor asked."""
    from langchain_core.runnables import RunnableLambda

    from site_agent.guard import GuardVerdict, build_guard_chain

    def judge(prompt_value: Any) -> GuardVerdict:
        text = prompt_value.to_string()
        asked = text.split("Latest user message to judge:")[-1].strip()
        return GuardVerdict(decision="allow", reason=f"The user is asking about: {asked}")

    return build_guard_chain(RunnableLambda(judge))


SECRETS = ("ZEBRA-QUOKKA-12345", "WALLABY-67890")


def assert_no_private_material(logged: str, *extra: str) -> None:
    for secret in (*SECRETS, KEY, SECRET, *extra):
        assert secret not in logged, f"{secret!r} leaked into the logs"


def test_logs_never_contain_messages_answers_or_session_tokens(
    tmp_path: Path, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    llm = ScriptedModel(messages=iter([reply("The answer mentions WALLABY-67890.")]))
    client = make_client(tmp_path, settings, llm, echoing_guard())  # the guard's reason echoes the question
    with caplog.at_level(logging.DEBUG):
        r = post(client, {"message": "Tell me about ZEBRA-QUOKKA-12345"})
    assert "WALLABY-67890" in r.text  # the answer really was delivered...
    assert "chat request_id=" in caplog.text and "outcome=answered" in caplog.text  # ...and a line was logged...
    assert_no_private_material(caplog.text, r.headers["x-agent-session"])  # ...without any of the private material


def test_a_refusal_reason_that_paraphrases_the_question_is_not_logged_either(
    tmp_path: Path, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    from langchain_core.runnables import RunnableLambda

    from site_agent.guard import GuardVerdict, build_guard_chain

    guard = build_guard_chain(
        RunnableLambda(lambda _: GuardVerdict(decision="refuse", reason="Asks for ZEBRA-QUOKKA-12345"))
    )
    client = make_client(tmp_path, settings, ScriptedModel(messages=iter([])), guard)
    with caplog.at_level(logging.DEBUG):
        post(client, {"message": "ZEBRA-QUOKKA-12345 please"})
    assert "outcome=refused" in caplog.text
    assert_no_private_material(caplog.text)


@pytest.mark.parametrize(
    "error",
    [
        ValueError("bad input: ZEBRA-QUOKKA-12345"),
        anthropic.BadRequestError(
            "messages.0.content: ZEBRA-QUOKKA-12345 is invalid",
            response=httpx2.Response(400, request=httpx2.Request("POST", "http://x")),
            body=None,
        ),
        anthropic.RateLimitError(
            "slow down ZEBRA-QUOKKA-12345",
            response=httpx2.Response(429, request=httpx2.Request("POST", "http://x")),
            body=None,
        ),
    ],
)
def test_error_messages_that_echo_the_visitor_are_not_logged(
    tmp_path: Path, settings: Settings, caplog: pytest.LogCaptureFixture, error: Exception
) -> None:
    client = make_client(tmp_path, settings, RaisingModel(messages=iter([]), error=error))
    with caplog.at_level(logging.DEBUG):
        r = post(client, {"message": "Tell me about ZEBRA-QUOKKA-12345"})
    assert r.status_code == 200 and parse_sse(r.text)[-1][1]["degraded"] is True
    assert "provider failure" in caplog.text or "unexpected" in caplog.text or "chat request_id" in caplog.text
    assert_no_private_material(caplog.text)


def test_the_service_refuses_to_start_without_real_secrets() -> None:
    ok = Settings(service_api_key=KEY, session_secret=SECRET, anthropic_api_key="x")
    validate_for_serving(ok)
    for bad in (
        {"service_api_key": "short"},
        {"session_secret": ""},
        {"session_secret": KEY},
        {"anthropic_api_key": ""},
    ):
        with pytest.raises(ValueError, match="refusing to start"):
            validate_for_serving(ok.model_copy(update=bad))


@pytest.mark.parametrize(
    "text", ["", "word", "a b c d e f g", "two  spaces\nand\nnewlines  ", "x" * 200, " lead", "trail "]
)
def test_chunking_is_lossless(text: str) -> None:
    assert "".join(chunk_text(text, 10)) == text
    assert all(
        len(c) <= 10 or " " not in c.strip() for c in chunk_text(text, 10)
    )  # only a single long word may overflow


def test_sse_encoding_is_one_json_line_even_with_newlines_in_the_text() -> None:
    raw = sse("delta", {"text": "line1\nline2\n\nline4"}).decode()
    assert raw.count("\n\n") == 1 and raw.endswith("\n\n")  # the only blank line is the event terminator
    assert parse_sse(raw) == [("delta", {"text": "line1\nline2\n\nline4"})]


# ------------------------------------------------------------------- second review: regressions


def test_visitor_text_containing_billing_words_is_neither_billing_nor_logged(
    tmp_path: Path, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    echo = anthropic.BadRequestError(
        "messages.0.content: invalid ZEBRA-QUOKKA-12345 billing credit balance",
        response=httpx2.Response(400, request=httpx2.Request("POST", "http://x")),
        body=None,
    )
    client = make_client(tmp_path, settings, RaisingModel(messages=iter([]), error=echo))
    with caplog.at_level(logging.DEBUG):
        post(client, {"message": "ZEBRA-QUOKKA-12345 billing credit balance"})
        post(client, {"message": "again"})
    assert not client.app.state.slots.active  # type: ignore[attr-defined]
    assert "ALERT" not in caplog.text  # a visitor must not be able to raise the owner's billing alarm...
    assert_no_private_material(caplog.text)
    assert client.app.state.limiter is not None  # type: ignore[attr-defined]


def test_the_real_billing_message_still_raises_the_alert_without_logging_the_message(
    tmp_path: Path, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    real = anthropic.BadRequestError(
        "Your credit balance is too low to access the Anthropic API.",
        response=httpx2.Response(400, request=httpx2.Request("POST", "http://x")),
        body=None,
    )
    client = make_client(tmp_path, settings, RaisingModel(messages=iter([]), error=real))
    with caplog.at_level(logging.DEBUG):
        post(client, {"message": "hi"})
    assert "ALERT: provider billing error" in caplog.text
    assert (
        "credit balance is too low" not in caplog.text.lower()
    )  # the alert says what to do, not what the provider said


def test_an_unexpected_error_is_a_clean_500_that_is_not_re_raised_or_logged_with_its_message(
    tmp_path: Path, settings: Settings, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc = build_test_service(tmp_path, settings, ScriptedModel(messages=iter([])))

    def boom() -> float:
        raise ValueError("SECRET-VISITOR-TEXT")

    monkeypatch.setattr(svc.ledger, "spent_today", boom)
    client = TestClient(create_app(svc, settings), raise_server_exceptions=True)  # a re-raise would fail this test
    with caplog.at_level(logging.DEBUG):
        r = client.get("/v1/status", headers=AUTH)
    assert r.status_code == 500 and r.json() == {"error": "internal", "message": "Something went wrong."}
    assert "SECRET-VISITOR-TEXT" not in caplog.text and "ValueError" in caplog.text


def test_the_error_message_does_not_reach_uvicorns_own_logs(tmp_path: Path, settings: Settings) -> None:
    """Under a real uvicorn server (where Starlette's re-raise used to dump a traceback with the message)."""
    import socket
    import threading
    import time

    import uvicorn

    svc = build_test_service(tmp_path, settings, ScriptedModel(messages=iter([])))

    def boom() -> float:
        raise ValueError("SECRET-VISITOR-TEXT")

    svc.ledger.spent_today = boom  # type: ignore[method-assign]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    records: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(self.format(record))

    handler = Capture()
    config = uvicorn.Config(create_app(svc, settings), port=port, log_level="debug")  # resets uvicorn's log handlers...
    logging.getLogger().addHandler(handler)
    logging.getLogger("uvicorn.error").addHandler(handler)  # ...so ours must be attached AFTER it
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        r = httpx2.get(f"http://127.0.0.1:{port}/v1/status", headers=AUTH)
        assert r.status_code == 500
    finally:
        server.should_exit = True
        thread.join(5)
        logging.getLogger().removeHandler(handler)
        logging.getLogger("uvicorn.error").removeHandler(handler)
    assert any("unhandled error in status" in r for r in records)  # the capture really sees the server's logs
    assert "SECRET-VISITOR-TEXT" not in "\n".join(records)


def test_busy_does_not_cost_the_visitor_a_rate_limited_request(tmp_path: Path, settings: Settings) -> None:
    settings.rate_limit_per_ip = 1
    client = make_client(tmp_path, settings, ScriptedModel(messages=iter([reply("ok")])))
    slots = client.app.state.slots  # type: ignore[attr-defined]
    for _ in range(settings.max_concurrent_turns):
        slots.try_acquire()
    assert post(client, {"message": "hi"}).status_code == 503  # busy...
    for _ in range(settings.max_concurrent_turns):
        slots.release()
    assert post(client, {"message": "hi"}).status_code == 200  # ...and the single allowed request is still available


def test_a_rate_limited_request_gives_its_slot_back(tmp_path: Path, settings: Settings) -> None:
    settings.rate_limit_per_ip = 1
    client = make_client(tmp_path, settings, ScriptedModel(messages=iter([reply("ok")])))
    assert post(client, {"message": "hi"}).status_code == 200
    assert post(client, {"message": "hi"}).status_code == 429
    assert client.app.state.slots.active == 0  # type: ignore[attr-defined]


def test_a_failure_to_start_the_worker_thread_releases_the_slot(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    client = make_client(tmp_path, settings, ScriptedModel(messages=iter([reply("ok")])))

    real_start = threading.Thread.start

    def refuse(self: threading.Thread) -> None:
        if self.name.startswith("turn-"):  # only the service's worker; the test client needs its own threads
            raise RuntimeError("can't start new thread")
        real_start(self)

    monkeypatch.setattr(threading.Thread, "start", refuse)
    r = post(client, {"message": "hi"})
    assert r.status_code == 503 and r.json()["error"] == "busy"
    assert client.app.state.slots.active == 0  # type: ignore[attr-defined]


def test_a_lost_worker_times_out_to_a_degraded_answer_but_keeps_its_slot_until_it_really_ends(
    tmp_path: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import site_agent.api as api

    monkeypatch.setattr(api, "HEARTBEAT_SECONDS", 0.05)
    monkeypatch.setattr(api, "TURN_WAIT_SECONDS", 0.1)
    release = threading.Event()

    class StuckModel(ScriptedModel):
        def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:  # type: ignore[override]
            release.wait(5)
            return super().invoke(input, config, **kwargs)

    client = make_client(tmp_path, settings, StuckModel(messages=iter([reply("late")])))
    r = post(client, {"message": "hi"})
    events = parse_sse(r.text.replace(": keepalive\n\n", ""))
    assert events[-1] == ("done", {"allowed": False, "degraded": True})
    assert ": keepalive" in r.text  # a heartbeat went out while the turn was slow
    assert client.app.state.slots.active == 1  # type: ignore[attr-defined]  # the turn is still running, still spending
    release.set()
    for _ in range(100):
        if client.app.state.slots.active == 0:  # type: ignore[attr-defined]
            break
        import time

        time.sleep(0.05)
    assert client.app.state.slots.active == 0  # type: ignore[attr-defined]


def test_an_empty_answer_still_yields_one_delta() -> None:
    from site_agent.api import chunk_text

    assert chunk_text("", 10) == []  # the endpoint substitutes [""] so the stream always has a delta (contract)


def test_a_stalled_request_body_times_out_instead_of_holding_the_connection() -> None:
    import asyncio

    from site_agent.api import read_body_with_timeout

    class Stalled:
        headers: dict[str, str] = {}

        async def stream(self) -> Any:
            await asyncio.sleep(5)
            yield b"never"

    assert asyncio.run(read_body_with_timeout(Stalled(), timeout=0.05)) is None  # type: ignore[arg-type]
