from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableLambda

from site_agent.agent import STEP_LIMIT_MESSAGE, ask, message_text, recursion_limit
from site_agent.config import Settings
from site_agent.graph import build_graph
from site_agent.guard import GuardVerdict, build_guard_chain
from site_agent.knowledge import KnowledgeBase
from site_agent.pipeline import REFUSAL
from site_agent.tools import build_tools


class ScriptedModel(GenericFakeChatModel):
    """Replays scripted AIMessages. bind_tools is a no-op: the script decides when to call tools."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":  # type: ignore[override]
        return self


def tool_call(name: str, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])


def guard(decision: Literal["allow", "refuse"]) -> Runnable:
    return build_guard_chain(RunnableLambda(lambda _: GuardVerdict(decision=decision, reason="test")))


@pytest.fixture
def kb(tmp_path: Path) -> KnowledgeBase:
    (tmp_path / "posts").mkdir()
    (tmp_path / "posts" / "nextjs.md").write_text("Notes on building a Next.js blog with remark.")
    (tmp_path / "posts" / "cars.md").write_text("Buying a Honda Civic.")
    (tmp_path / "projects.md").write_text("Project: personal website")
    return KnowledgeBase(tmp_path)


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.chdir(tmp_path)
    return Settings()


def test_agent_calls_tool_then_answers(kb: KnowledgeBase, settings: Settings) -> None:
    llm = ScriptedModel(messages=iter([tool_call("get_projects"), AIMessage("He built a personal website.")]))
    graph = build_graph(guard("allow"), llm, build_tools(kb))
    out = graph.invoke({"messages": [("human", "What has Keegan built?")]})
    tool_msgs = [m for m in out["messages"] if isinstance(m, ToolMessage)]
    assert tool_msgs and "personal website" in str(tool_msgs[0].content)  # tool really ran
    assert out["messages"][-1].content == "He built a personal website."


def test_refused_question_skips_agent_and_tools(kb: KnowledgeBase, settings: Settings) -> None:
    def no_messages() -> Iterator[AIMessage]:
        raise AssertionError("agent model was called")
        yield  # pragma: no cover

    graph = build_graph(guard("refuse"), ScriptedModel(messages=no_messages()), build_tools(kb))
    r = ask("Where does he live?", graph, settings)
    assert not r.allowed and r.answer == REFUSAL


def test_endless_tool_loop_is_stopped_by_step_limit(kb: KnowledgeBase, settings: Settings) -> None:
    calls = 0

    def forever() -> Iterator[AIMessage]:
        nonlocal calls
        while True:
            calls += 1
            yield tool_call("get_projects")

    graph = build_graph(guard("allow"), ScriptedModel(messages=forever()), build_tools(kb))
    r = ask("loop", graph, settings)
    assert r.answer == STEP_LIMIT_MESSAGE and r.cost_usd > 0
    assert calls == settings.max_agent_steps  # exactly N agent calls, not N+1


def test_unknown_tool_does_not_crash(kb: KnowledgeBase, settings: Settings) -> None:
    llm = ScriptedModel(messages=iter([tool_call("delete_everything"), AIMessage("Sorry.")]))
    graph = build_graph(guard("allow"), llm, build_tools(kb))
    assert ask("hi", graph, settings).answer == "Sorry."


def test_search_posts_ranks_and_handles_no_match(kb: KnowledgeBase) -> None:
    assert "nextjs" in kb.search_posts("next.js blog")
    assert "cars" not in kb.search_posts("next.js blog")
    assert kb.search_posts("quantum") == "No matching posts."


def test_missing_knowledge_files_are_handled(tmp_path: Path) -> None:
    assert KnowledgeBase(tmp_path).experience() == "(no information available)"
    assert KnowledgeBase(tmp_path).search_posts("x") == "No matching posts."


def test_tool_output_is_bounded(tmp_path: Path) -> None:
    (tmp_path / "projects.md").write_text("x" * 100_000)
    assert len(KnowledgeBase(tmp_path).projects()) < 3000


def test_recursion_limit_formula() -> None:
    assert recursion_limit(Settings(max_agent_steps=6)) == 13


def test_unknown_tool_returns_error_toolmessage(kb: KnowledgeBase) -> None:
    llm = ScriptedModel(messages=iter([tool_call("delete_everything"), AIMessage("Sorry.")]))
    out = build_graph(guard("allow"), llm, build_tools(kb)).invoke({"messages": [("human", "hi")]})
    errors = [m for m in out["messages"] if isinstance(m, ToolMessage) and m.status == "error"]
    assert errors


def test_parallel_tool_calls_all_run(kb: KnowledgeBase) -> None:
    two = AIMessage(
        content="",
        tool_calls=[
            {"name": "get_projects", "args": {}, "id": "a"},
            {"name": "search_posts", "args": {"query": "next.js"}, "id": "b"},
        ],
    )
    llm = ScriptedModel(messages=iter([two, AIMessage("done")]))
    out = build_graph(guard("allow"), llm, build_tools(kb)).invoke({"messages": [("human", "hi")]})
    assert len([m for m in out["messages"] if isinstance(m, ToolMessage)]) == 2


def test_tool_exception_becomes_toolmessage_not_crash(kb: KnowledgeBase) -> None:
    class Broken(KnowledgeBase):
        def projects(self) -> str:
            raise OSError("disk on fire")

    llm = ScriptedModel(messages=iter([tool_call("get_projects"), AIMessage("Sorry, tool failed.")]))
    out = build_graph(guard("allow"), llm, build_tools(Broken(kb.root))).invoke({"messages": [("human", "hi")]})
    assert out["messages"][-1].content == "Sorry, tool failed."


def test_oversized_context_stops_before_next_model_call(kb: KnowledgeBase) -> None:
    def must_not_run() -> Iterator[AIMessage]:
        raise AssertionError("model called despite oversized context")
        yield  # pragma: no cover

    graph = build_graph(guard("allow"), ScriptedModel(messages=must_not_run()), build_tools(kb), max_context_chars=10)
    out = graph.invoke({"messages": [("human", "a question longer than ten characters")]})
    assert "couldn't work that out" in out["messages"][-1].content


def test_message_text_handles_block_lists_and_empty() -> None:
    assert (
        message_text(AIMessage(content=[{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]))
        == "Hi there"
    )
    assert message_text(AIMessage(content=[{"type": "tool_use", "id": "x", "name": "n", "input": {}}])) == ""


def test_ask_guards_before_any_model_call(
    kb: KnowledgeBase, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom() -> Iterator[AIMessage]:
        raise AssertionError("model called")
        yield  # pragma: no cover

    graph = build_graph(guard("allow"), ScriptedModel(messages=boom()), build_tools(kb))
    assert ask("", graph, settings).reason == "empty or too long"
    assert ask("x" * 1001, graph, settings).reason == "empty or too long"
    monkeypatch.setenv("KILL_SWITCH", "true")
    assert ask("hi", graph, Settings()).reason == "kill switch"


def test_real_usage_is_used_when_recorded(kb: KnowledgeBase, settings: Settings) -> None:
    usage = {"input_tokens": 1_000_000, "output_tokens": 0, "total_tokens": 1_000_000}
    reply = AIMessage("hi", usage_metadata=usage, response_metadata={"model_name": "claude-haiku-5-5"})
    graph = build_graph(guard("allow"), ScriptedModel(messages=iter([reply])), build_tools(kb))
    assert ask("hello", graph, settings).cost_usd == pytest.approx(1.0)  # haiku input price, from real usage


def test_missing_usage_charges_whole_turn_ceiling(kb: KnowledgeBase, settings: Settings) -> None:
    graph = build_graph(guard("allow"), ScriptedModel(messages=iter([AIMessage("hi")])), build_tools(kb))
    assert ask("hello", graph, settings).cost_usd > 0.05  # ceiling for a 6-step turn, far above one call
