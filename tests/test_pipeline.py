from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from site_agent.answer import build_answer_chain
from site_agent.config import Settings
from site_agent.cost import cost_usd, price_for
from site_agent.guard import GuardVerdict, build_guard_chain
from site_agent.pipeline import REFUSAL, run


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.chdir(tmp_path)
    return Settings()


def fake_guard(decision: str):
    return build_guard_chain(RunnableLambda(lambda _: GuardVerdict(decision=decision, reason="test")))  # type: ignore[arg-type]


def fake_answer(text: str = "Keegan builds things."):
    return build_answer_chain(GenericFakeChatModel(messages=iter([AIMessage(content=text)])))


def test_allowed_question_is_answered(settings: Settings) -> None:
    r = run("What does Keegan do?", guard=fake_guard("allow"), answer=fake_answer(), context="ctx", settings=settings)
    assert r.allowed and r.answer == "Keegan builds things."


def test_refused_question_never_reaches_answer_model(settings: Settings) -> None:
    exploding = RunnableLambda(lambda _: (_ for _ in ()).throw(AssertionError("answer model was called")))
    r = run("Where does he live?", guard=fake_guard("refuse"), answer=exploding, context="ctx", settings=settings)
    assert not r.allowed and r.answer == REFUSAL


def test_overlong_input_rejected_before_any_model_call(settings: Settings) -> None:
    boom = RunnableLambda(lambda _: (_ for _ in ()).throw(AssertionError("model was called")))
    r = run("x" * (settings.max_input_chars + 1), guard=boom, answer=boom, context="", settings=settings)
    assert not r.allowed


def test_kill_switch(settings: Settings) -> None:
    settings.kill_switch = True
    with pytest.raises(RuntimeError):
        run("hi", guard=fake_guard("allow"), answer=fake_answer(), context="", settings=settings)


def test_cost_math_and_unknown_model_is_worst_case() -> None:
    usage = {"claude-haiku-5-5-20260101": {"input_tokens": 1_000_000, "output_tokens": 0, "total_tokens": 1_000_000}}
    assert cost_usd(usage) == pytest.approx(price_for("claude-haiku-5-5")[0])  # type: ignore[arg-type]
    assert price_for("mystery-model") == max(price_for("claude-haiku-5-5"), price_for("claude-sonnet-5-5"))
