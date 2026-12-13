"""ChatService: the one entry point the web service will call. Wraps `ask` with every safeguard in PLAN.md.

Order of checks (cheapest and safest first): input types / kill switch / input length / session id -> circuit breaker ->
budget reservation -> session registry -> the turn itself (one at a time per session) -> settle the real cost.
Every failure mode returns a friendly message instead of raising; every *uncertain* failure is charged conservatively.
"""

import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph

from site_agent.agent import TurnFailed, precheck, turn_ceiling
from site_agent.agent import ask as run_turn
from site_agent.config import Settings
from site_agent.guard import GuardVerdict, build_guard_chain
from site_agent.knowledge import KnowledgeBase
from site_agent.models import build_model
from site_agent.pipeline import REFUSAL, Result
from site_agent.resilience import (
    UNAVAILABLE_MESSAGE,
    CircuitBreaker,
    charge_recorded_only,
    classify,
    describe,
    log_failure,
    trip_seconds,
)
from site_agent.retrieval import build_retriever
from site_agent.store import Ledger, LedgerLike, PostgresLedger, Reservation, Sessions, StoreError, valid_session_id
from site_agent.tools import build_tools

log = logging.getLogger(__name__)

UNKNOWN_FAILURES_BEFORE_TRIP = 3  # an error we can't classify (e.g. reworded billing error) must not loop forever
UNKNOWN_TRIP_SECONDS = 60.0


class SessionLocks:
    """One lock per active session id, so two requests on the same conversation can't interleave their checkpoints.

    Process-local (phase 5 needs a shared lock if the service ever runs more than one worker)."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[str, tuple[threading.Lock, int]] = {}

    @contextmanager
    def hold(self, session_id: str) -> Iterator[None]:
        with self._guard:
            lock, users = self._locks.get(session_id, (threading.Lock(), 0))
            self._locks[session_id] = (lock, users + 1)
        try:
            with lock:
                yield
        finally:
            with self._guard:
                lock, users = self._locks[session_id]
                if users == 1:
                    del self._locks[session_id]  # no one else is waiting: don't leak entries
                else:
                    self._locks[session_id] = (lock, users - 1)


class ChatService:
    def __init__(
        self,
        graph: CompiledStateGraph,
        settings: Settings,
        ledger: LedgerLike,
        sessions: Sessions,
        checkpointer: BaseCheckpointSaver | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.graph, self.settings = graph, settings
        self.ledger, self.sessions, self.checkpointer = ledger, sessions, checkpointer
        self.breaker = breaker or CircuitBreaker()
        self.locks = SessionLocks()
        self._unknown_failures = 0

    def _unavailable(self, reason: str, cost: float = 0.0) -> Result:
        return Result(UNAVAILABLE_MESSAGE, False, reason, cost, degraded=True)

    def ask(self, question: str, session_id: str, on_stage: Callable[[str], None] | None = None) -> Result:
        s = self.settings
        if not isinstance(question, str) or not isinstance(session_id, str):
            return Result(REFUSAL, False, "invalid input", 0.0)
        early = precheck(question, s)
        if early:
            return early
        if not valid_session_id(session_id):
            return Result(REFUSAL, False, "invalid session id", 0.0)
        if self.breaker.is_open:
            return self._unavailable("circuit open")  # no budget reserved, no call made

        try:
            reservation = self.ledger.reserve(turn_ceiling(s), s.daily_budget_usd)
        except StoreError:
            log.exception("budget store unavailable; failing closed")
            return self._unavailable("store unavailable")
        if reservation is None:
            log.warning("daily budget reached ($%.2f)", s.daily_budget_usd)
            return self._unavailable("daily budget reached")

        # From here on money is reserved: every path below must settle it.
        try:
            status = self.sessions.touch(
                session_id, s.session_ttl_hours * 3600, s.max_sessions, s.max_turns_per_session, self.checkpointer
            )
        except StoreError:
            log.exception("session store unavailable; failing closed")
            self._settle(reservation, 0.0)
            return self._unavailable("store unavailable")
        except BaseException:  # no model call happened yet, so give the reservation back and let it propagate
            self._settle(reservation, 0.0)
            raise
        if status != "ok":
            self._settle(reservation, 0.0)  # refused before any model call: nothing was spent
            return self._unavailable(status.replace("_", " "))

        with self.locks.hold(session_id):
            return self._run(question, session_id, reservation, on_stage)

    def _run(
        self, question: str, session_id: str, reservation: Reservation, on_stage: Callable[[str], None] | None
    ) -> Result:
        try:
            result = run_turn(question, self.graph, self.settings, session_id, on_stage)
        except TurnFailed as e:
            charge, kind = (
                e.cost_usd,
                "unknown",
            )  # conservative defaults, so even a bug below can't leak the reservation
            try:
                cause = e.__cause__ or e
                kind = classify(cause)
                log_failure(kind, cause)
                if kind == "unknown":
                    self._unknown_failures += 1
                    if self._unknown_failures >= UNKNOWN_FAILURES_BEFORE_TRIP:
                        self.breaker.trip(UNKNOWN_TRIP_SECONDS)
                        self._unknown_failures = 0  # a fresh run of three is needed to trip again
                else:
                    self._unknown_failures = 0  # "in a row" means in a row
                    if seconds := trip_seconds(kind, self.settings.breaker_seconds):
                        self.breaker.trip(seconds)
                # A rejected billing/auth/rate-limit call was never billed; anything else may have been.
                charge = e.recorded_usd if charge_recorded_only(kind) else e.cost_usd
            except Exception as handler_error:
                log.error(
                    "error while handling a failed turn (%s); using the conservative charge", describe(handler_error)
                )
            finally:
                self._settle(reservation, charge)
            return self._unavailable(f"provider error: {kind}", charge)
        except Exception as unexpected:
            log.error("unexpected failure outside the graph (%s); charging the whole reservation", describe(unexpected))
            self._settle(reservation, reservation.amount)
            return self._unavailable("internal error", reservation.amount)
        except BaseException:  # KeyboardInterrupt etc.: unknown state, keep the money counted, let it propagate
            self._settle(reservation, reservation.amount)
            raise
        self._unknown_failures = 0
        self._settle(reservation, result.cost_usd)
        return result

    def _settle(self, reservation: Reservation, actual: float) -> None:
        try:
            self.ledger.settle(reservation, actual)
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
        max_agent_steps=settings.max_agent_steps,
        max_history_turns=settings.max_history_turns,
        guard_history_messages=settings.guard_history_messages,
        checkpointer=checkpointer,
    )
    kwargs = {"clock": clock} if clock else {}
    ledger: LedgerLike = (
        PostgresLedger(settings.database_url, **kwargs)
        if settings.database_url
        else Ledger(data / "budget.sqlite", **kwargs)
    )
    return ChatService(
        graph,
        settings,
        ledger,
        Sessions(data / "budget.sqlite", **kwargs),
        checkpointer,
    )
