"""Shared fakes for tests: scripted/recording/raising chat models, guards and a tiny knowledge base. No network."""

from pathlib import Path
from typing import Any, Literal

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable, RunnableLambda

from site_agent.guard import GuardVerdict, build_guard_chain
from site_agent.knowledge import KnowledgeBase
from site_agent.retrieval import build_retriever


class ScriptedModel(GenericFakeChatModel):
    """Replays scripted AIMessages. bind_tools is a no-op: the script decides when to call tools."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":  # type: ignore[override]
        return self


class RecordingModel(ScriptedModel):
    """Also records the messages of every model call, so tests can see exactly what the model was sent."""

    calls: list[list[Any]] = []

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:  # type: ignore[override]
        self.calls.append(list(input))
        return super().invoke(input, config, **kwargs)


class RaisingModel(ScriptedModel):
    """Raises `error` on every call, like a provider that is refusing us."""

    error: Any = None
    attempts: int = 0

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:  # type: ignore[override]
        self.attempts += 1
        raise self.error


class FailAfterModel(ScriptedModel):
    """Plays its scripted replies, then raises `error` on every further call (a provider that dies mid-turn)."""

    error: Any = None
    calls_made: int = 0
    allow: int = 1

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:  # type: ignore[override]
        self.calls_made += 1
        if self.calls_made > self.allow:
            raise self.error
        return super().invoke(input, config, **kwargs)


def sequence_guard(*decisions: Literal["allow", "refuse"]) -> Runnable:
    """A guard that returns the given decisions in order (then the last one forever)."""
    remaining = list(decisions)

    def decide(_: Any) -> GuardVerdict:
        return GuardVerdict(decision=remaining.pop(0) if len(remaining) > 1 else remaining[0], reason="test")

    return build_guard_chain(RunnableLambda(decide))


def recording(*replies: AIMessage) -> RecordingModel:
    return RecordingModel(messages=iter(replies), calls=[])


def reply(text: str, in_tokens: int = 1000, out_tokens: int = 100) -> AIMessage:
    """An AIMessage carrying real-looking usage so the cost callback sees it."""
    usage = {"input_tokens": in_tokens, "output_tokens": out_tokens, "total_tokens": in_tokens + out_tokens}
    return AIMessage(text, usage_metadata=usage, response_metadata={"model_name": "claude-sonnet-5-5"})  # type: ignore[arg-type]


def tool_call(name: str, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])


def guard(decision: Literal["allow", "refuse"]) -> Runnable:
    return build_guard_chain(RunnableLambda(lambda _: GuardVerdict(decision=decision, reason="test")))


def make_kb(root: Path) -> KnowledgeBase:
    (root / "posts").mkdir(parents=True, exist_ok=True)
    (root / "projects").mkdir(exist_ok=True)
    (root / "posts" / "nextjs.md").write_text("# Next.js notes\n\nNotes on building a Next.js blog with remark.")
    (root / "projects" / "site.md").write_text(
        "# Personal website\n\nProject: personal website\n\n## Details\n\nSECRET"
    )
    return KnowledgeBase(root, build_retriever("bm25", root))


def build_test_service(tmp_path: Path, settings: Any, llm: Any, decision: Any = "allow") -> Any:
    """A real ChatService (real ledger/sessions on disk, in-memory checkpointer) around fake models."""
    from langgraph.checkpoint.memory import InMemorySaver

    from site_agent.chat import ChatService
    from site_agent.graph import build_graph
    from site_agent.store import Ledger, Sessions
    from site_agent.tools import build_tools

    saver = InMemorySaver()
    graph = build_graph(
        guard(decision) if isinstance(decision, str) else decision,  # type: ignore[arg-type]
        llm,
        build_tools(make_kb(tmp_path / "kb")),
        settings.max_turn_context_chars,
        max_agent_steps=settings.max_agent_steps,
        max_history_turns=settings.max_history_turns,
        guard_history_messages=settings.guard_history_messages,
        checkpointer=saver,
    )
    db = tmp_path / "data" / "b.sqlite"
    return ChatService(graph, settings, Ledger(db), Sessions(db), saver)
