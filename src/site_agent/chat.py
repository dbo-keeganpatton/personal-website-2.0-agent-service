"""ChatService: the one entry point the web service will call. Wraps `ask` with every safeguard from PLAN.md.

Order of checks (cheapest and safest first): kill switch / input -> session id -> circuit breaker -> session store ->
budget reservation -> the turn itself -> settle the real cost. Every failure mode returns a friendly message instead of
raising, and every *uncertain* failure is charged conservatively (fail closed).
"""

import logging
from collections.abc import Callable
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from site_agent.agent import TurnFailed, ask, precheck, turn_ceiling
from site_agent.config import Settings
from site_agent.guard import GuardVerdict, build_guard_chain
from site_agent.knowledge import KnowledgeBase
from site_agent.models import build_model
from site_agent.pipeline import REFUSAL, Result
from site_agent.resilience import UNAVAILABLE_MESSAGE, CircuitBreaker, classify, log_failure, trip_seconds
from site_agent.retrieval import build_retriever
from site_agent.store import Ledger, Sessions, StoreError, valid_session_id
from site_agent.tools import build_tools

log = logging.getLogger(__name__)


class ChatService:
    def __init__(
        self,
        graph: CompiledStateGraph,
        settings: Settings,
        ledger: Ledger,
        sessions: Sessions,
        checkpointer: BaseCheckpointSaver | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.graph, self.settings = graph, settings
        self.ledger, self.sessions, self.checkpointer = ledger, sessions, checkpointer
        self.breaker = breaker or CircuitBreaker()

    def _unavailable(self, reason: str, cost: float = 0.0) -> Result:
        return Result(UNAVAILABLE_MESSAGE, False, reason, cost, degraded=True)

    def ask(self, question: str, session_id: str) -> Result:
        s = self.settings
        early = precheck(question, s)
        if early:
            return early
        if not valid_session_id(session_id):
            return Result(REFUSAL, False, "invalid session id", 0.0)
        if self.breaker.is_open:
            return self._unavailable("circuit open")  # no budget reserved, no call made

        try:
            if not self.sessions.touch(session_id, s.session_ttl_hours * 3600, s.max_sessions, self.checkpointer):
                return self._unavailable("too many active sessions")
            reserved = turn_ceiling(s)
            if not self.ledger.reserve(reserved, s.daily_budget_usd):
                log.warning("daily budget reached ($%.2f)", s.daily_budget_usd)
                return self._unavailable("daily budget reached")
        except StoreError:
            log.exception("store unavailable; failing closed")
            return self._unavailable("store unavailable")

        try:
            result = ask(question, self.graph, s, session_id)
            charge = result.cost_usd
            return self._with_charge(result, charge, reserved)
        except TurnFailed as e:
            cause = e.__cause__ or e
            kind = classify(cause)
            log_failure(kind, cause)
            if seconds := trip_seconds(kind, s.breaker_seconds):
                self.breaker.trip(seconds)
            if kind != "unknown":
                log.info("provider error %s: %s", kind, cause)
            else:
                log.error("unexpected failure in turn", exc_info=cause)
            # A billing/auth rejection was never billed; anything else may have been, so keep the conservative cost.
            charge = 0.0 if kind in ("billing", "auth") else e.cost_usd
            self._settle(reserved, charge)
            return self._unavailable(f"provider error: {kind}", charge)
        except BaseException:
            self._settle(reserved, reserved)  # unknown state: keep the whole reservation as spent
            raise

    def _with_charge(self, result: Result, charge: float, reserved: float) -> Result:
        self._settle(reserved, charge)
        return result

    def _settle(self, reserved: float, actual: float) -> None:
        try:
            self.ledger.settle(reserved, actual)
        except StoreError:
            log.exception("could not settle budget; the full reservation stays counted")


def build_service(settings: Settings, clock: Callable[[], float] | None = None) -> ChatService:
    """Wire real models, retrieval, SQLite checkpointer and stores. Used by the CLI and (phase 5) the web service."""
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    from site_agent.graph import build_graph

    data = Path(settings.data_dir)
    data.mkdir(parents=True, exist_ok=True)
    root = Path("knowledge")
    guard_llm: BaseChatModel = build_model(settings.guard_model, settings)
    guard = build_guard_chain(guard_llm.with_structured_output(GuardVerdict))
    kb = KnowledgeBase(root, build_retriever(settings.retriever, root), settings.max_tool_chars)
    checkpointer = SqliteSaver(sqlite3.connect(data / "checkpoints.sqlite", check_same_thread=False))
    graph = build_graph(
        guard,
        build_model(settings.agent_model, settings),
        build_tools(kb),
        settings.max_turn_context_chars,
        max_history_turns=settings.max_history_turns,
        guard_history_messages=settings.guard_history_messages,
        checkpointer=checkpointer,
    )
    kwargs = {"clock": clock} if clock else {}
    return ChatService(
        graph,
        settings,
        Ledger(data / "budget.sqlite", **kwargs),
        Sessions(data / "budget.sqlite", **kwargs),
        checkpointer,
    )
