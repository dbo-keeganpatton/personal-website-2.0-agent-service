import logging
from pathlib import Path
from typing import Any, Literal

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableLambda

from site_agent.answer import build_answer_chain
from site_agent.config import Settings
from site_agent.cost import cost_usd, price_for, worst_case_cost_usd
from site_agent.guard import GuardVerdict, build_guard_chain
from site_agent.pipeline import REFUSAL, load_context, run


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.chdir(tmp_path)  # no .env here, so defaults apply
    return Settings()


def fake_guard(decision: Literal["allow", "refuse"]) -> Runnable:
    return build_guard_chain(RunnableLambda(lambda _: GuardVerdict(decision=decision, reason="test")))


def fake_answer(text: str = "Keegan builds things.") -> Runnable:
    return build_answer_chain(GenericFakeChatModel(messages=iter([AIMessage(content=text)])))


def exploding(msg: str = "model was called") -> Runnable:
    def boom(_: object) -> None:
        raise AssertionError(msg)

    return RunnableLambda(boom)


def test_allowed_question_is_answered(settings: Settings) -> None:
    r = run("What does Keegan do?", guard=fake_guard("allow"), answer=fake_answer(), context="ctx", settings=settings)
    assert r.allowed and r.answer == "Keegan builds things."


def test_refused_question_never_reaches_answer_model(settings: Settings) -> None:
    r = run("Where does he live?", guard=fake_guard("refuse"), answer=exploding(), context="ctx", settings=settings)
    assert not r.allowed and r.answer == REFUSAL


def test_missing_verdict_fails_closed(settings: Settings) -> None:
    none_guard = RunnableLambda(lambda _: None)
    r = run("hi", guard=none_guard, answer=exploding(), context="ctx", settings=settings)
    assert not r.allowed and r.answer == REFUSAL


@pytest.mark.parametrize("q", ["", "   \n", "x" * 1001])
def test_bad_input_rejected_before_any_model_call(settings: Settings, q: str) -> None:
    r = run(q, guard=exploding(), answer=exploding(), context="", settings=settings)
    assert not r.allowed and r.cost_usd == 0.0


def test_input_at_exact_limit_is_allowed(settings: Settings) -> None:
    r = run("x" * 1000, guard=fake_guard("allow"), answer=fake_answer(), context="c", settings=settings)
    assert r.allowed


def test_kill_switch_via_env_calls_no_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KILL_SWITCH", "true")
    r = run("hi", guard=exploding(), answer=exploding(), context="", settings=Settings())
    assert not r.allowed and r.reason == "kill switch"


def test_missing_usage_is_charged_worst_case_not_zero(settings: Settings) -> None:
    r = run("What does Keegan do?", guard=fake_guard("allow"), answer=fake_answer(), context="ctx", settings=settings)
    assert r.cost_usd > 0  # fakes report no usage; we must not treat that as free


def test_failure_after_guard_is_logged_with_cost_and_reraised(
    settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR), pytest.raises(AssertionError):
        run("hi", guard=fake_guard("allow"), answer=exploding(), context="ctx", settings=settings)
    assert "est cost" in caplog.text


def test_cost_math_uses_literal_prices() -> None:
    usage = {"claude-haiku-5-5-20260101": {"input_tokens": 100_000, "output_tokens": 100_000, "total_tokens": 200_000}}
    assert cost_usd(usage) == pytest.approx(0.06)  # type: ignore[arg-type]  # 0.1M x 0.10 in + 0.1M x 0.50 out
    assert price_for("mystery-model") == (2.0, 10.0)  # the dearest rate of any model: unknown means "assume the worst"
    assert worst_case_cost_usd(300, 100, calls=2) > 0


def test_context_loader_skips_readme_and_enforces_cap(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("repo note, not knowledge")
    (tmp_path / "a.md").write_text("fact")
    assert load_context(tmp_path, 100) == "fact"
    with pytest.raises(ValueError):
        load_context(tmp_path, 2)


def test_haiku_long_prompts_are_billed_at_the_higher_tier_for_the_whole_request() -> None:
    short: Any = {"claude-haiku-5-5": {"input_tokens": 100_000, "output_tokens": 0, "total_tokens": 100_000}}
    long: Any = {"claude-haiku-5-5": {"input_tokens": 100_001, "output_tokens": 0, "total_tokens": 100_001}}
    assert cost_usd(short) == pytest.approx(0.10 * 0.1)  # at the threshold: standard tier
    assert cost_usd(long) == pytest.approx(0.50 * 0.100001)  # over it: the whole prompt at the higher rate
    sonnet: Any = {"claude-sonnet-5-5": {"input_tokens": 500_000, "output_tokens": 0, "total_tokens": 500_000}}
    assert cost_usd(sonnet) == pytest.approx(1.0)  # Sonnet has one rate at any length


def test_the_guard_can_never_reach_the_long_prompt_tier() -> None:
    from site_agent.config import Settings

    s = Settings()
    worst_guard_tokens = (s.max_input_chars + 4000 + s.guard_history_messages * 300) / 1  # absurd 1 char = 1 token
    assert worst_guard_tokens < 100_000
