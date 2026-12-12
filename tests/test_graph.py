from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableLambda

from site_agent.agent import STEP_LIMIT_MESSAGE, ask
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
    assert calls <= settings.max_agent_steps + 2  # bounded: the model was not called forever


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
