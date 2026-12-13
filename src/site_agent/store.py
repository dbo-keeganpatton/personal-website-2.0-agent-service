"""Persistent state in SQLite: the daily budget ledger and the session registry.

Design rules (see PLAN.md "Budget safety"):
- The ledger RESERVES a turn's worst-case cost BEFORE any paid call, then settles to the real cost afterwards.
- Any failure reading or writing the store raises `StoreError`; callers must treat it as "refuse" (fail closed).
- `BEGIN IMMEDIATE` takes SQLite's write lock before the counter is read, so concurrent requests cannot both pass.
- The daily cap is a SOFT cap: a settle can record more than was reserved. Only the prepaid balance is a hard cap.
"""

import logging
import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol

import psycopg

log = logging.getLogger(__name__)

SESSION_ID_RE = re.compile(r"[A-Za-z0-9_-]{8,64}")


def valid_session_id(session_id: str) -> bool:
    """fullmatch, not match+`$`: `$` also matches before a trailing newline."""
    return SESSION_ID_RE.fullmatch(session_id) is not None


class StoreError(Exception):
    """The persistent store could not be read or written. Callers must fail closed."""


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path, timeout=5, isolation_level=None)  # isolation_level=None: we manage transactions


@dataclass(frozen=True)
class Reservation:
    """A hold on today's budget. Remembers its day so a settle after midnight UTC refunds the day it was taken from."""

    day: str
    amount: float


class LedgerLike(Protocol):
    """What the chat service needs from a budget ledger (SQLite for local use, Postgres on Heroku)."""

    def spent_today(self) -> float: ...
    def reserve(self, amount: float, cap: float) -> Reservation | None: ...
    def settle(self, reservation: Reservation, actual: float) -> None: ...


class Ledger:
    """USD spent per UTC day. `reserve` is atomic: it either takes the amount under the cap or changes nothing."""

    def __init__(self, path: Path, clock: Callable[[], float] = time.time) -> None:
        self.path, self.clock = path, clock
        try:
            with closing(_connect(path)) as db:
                db.execute("CREATE TABLE IF NOT EXISTS spend (day TEXT PRIMARY KEY, usd REAL NOT NULL)")
        except (sqlite3.Error, OSError) as e:
            raise StoreError(f"cannot open budget ledger: {e}") from e

    def _day(self) -> str:
        return datetime.fromtimestamp(self.clock(), UTC).strftime("%Y-%m-%d")

    def spent_today(self) -> float:
        try:
            with closing(_connect(self.path)) as db:
                row = db.execute("SELECT usd FROM spend WHERE day = ?", (self._day(),)).fetchone()
            return float(row[0]) if row else 0.0
        except (sqlite3.Error, OSError) as e:
            raise StoreError(str(e)) from e

    def reserve(self, amount: float, cap: float) -> Reservation | None:
        """Add `amount` to today's total if it stays <= cap. Returns None (and changes nothing) otherwise."""
        day = self._day()  # read the clock once: the check and the write must use the same day
        try:
            with closing(_connect(self.path)) as db:
                db.execute("BEGIN IMMEDIATE")
                try:
                    row = db.execute("SELECT usd FROM spend WHERE day = ?", (day,)).fetchone()
                    used = float(row[0]) if row else 0.0
                    if used + amount > cap:
                        db.execute("ROLLBACK")
                        return None
                    db.execute(
                        "INSERT INTO spend (day, usd) VALUES (?, ?) ON CONFLICT(day) DO UPDATE SET usd = usd + ?",
                        (day, amount, amount),
                    )
                    db.execute("COMMIT")
                    return Reservation(day, amount)
                except BaseException:
                    if db.in_transaction:
                        db.execute("ROLLBACK")
                    raise
        except (sqlite3.Error, OSError) as e:
            raise StoreError(f"budget reserve failed: {e}") from e

    def settle(self, reservation: Reservation, actual: float) -> None:
        """Replace a reservation with the real cost (a refund if actual < reserved), on the day it was taken."""
        delta = actual - reservation.amount
        try:
            with closing(_connect(self.path)) as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "INSERT INTO spend (day, usd) VALUES (?, ?) ON CONFLICT(day) DO UPDATE SET usd = MAX(0, usd + ?)",
                    (reservation.day, max(0.0, delta), delta),
                )
                db.execute("COMMIT")
        except (sqlite3.Error, OSError) as e:
            raise StoreError(f"budget settle failed: {e}") from e


class PostgresLedger:
    # Errors are re-raised `from None` on purpose: driver messages can echo the host, user or DSN into logs.
    """Same contract as `Ledger`, but stored in Postgres so the daily cap survives dyno restarts.

    Each call opens a short-lived connection (like the SQLite ledger); traffic here is a few calls per chat turn.
    `reserve` is a single atomic statement, so concurrent requests (even from several dynos) cannot both pass the cap.
    """

    def __init__(self, url: str, clock: Callable[[], float] = time.time) -> None:
        self.url, self.clock = url, clock
        try:
            with self._connect() as db:
                db.execute("CREATE TABLE IF NOT EXISTS spend (day TEXT PRIMARY KEY, usd DOUBLE PRECISION NOT NULL)")
        except (psycopg.Error, OSError) as e:
            raise StoreError(f"cannot open budget ledger: {type(e).__name__}") from None

    def _connect(self) -> psycopg.Connection:
        # Used as `with`: commits on success, rolls back on error, closes. Timeouts stop a stall holding a turn.
        return psycopg.connect(self.url, connect_timeout=5, options="-c statement_timeout=5000")

    def _day(self) -> str:
        return datetime.fromtimestamp(self.clock(), UTC).strftime("%Y-%m-%d")

    def spent_today(self) -> float:
        try:
            with self._connect() as db:
                row = db.execute("SELECT usd FROM spend WHERE day = %s", (self._day(),)).fetchone()
            return float(row[0]) if row else 0.0
        except (psycopg.Error, OSError) as e:
            raise StoreError(type(e).__name__) from None

    def reserve(self, amount: float, cap: float) -> Reservation | None:
        day = self._day()
        if amount > cap:
            return None  # the upsert's cap check only applies to an existing row, so check a fresh day here
        try:
            with self._connect() as db:
                row = db.execute(
                    "INSERT INTO spend (day, usd) VALUES (%s, %s) ON CONFLICT (day) "
                    "DO UPDATE SET usd = spend.usd + EXCLUDED.usd WHERE spend.usd + EXCLUDED.usd <= %s "
                    "RETURNING usd",
                    (day, amount, cap),
                ).fetchone()
            return Reservation(day, amount) if row else None
        except (psycopg.Error, OSError) as e:
            raise StoreError(f"budget reserve failed: {type(e).__name__}") from None

    def settle(self, reservation: Reservation, actual: float) -> None:
        delta = actual - reservation.amount
        try:
            with self._connect() as db:
                db.execute(
                    "INSERT INTO spend (day, usd) VALUES (%s, %s) ON CONFLICT (day) "
                    "DO UPDATE SET usd = GREATEST(0, spend.usd + %s)",
                    (reservation.day, max(0.0, delta), delta),
                )
        except (psycopg.Error, OSError) as e:
            raise StoreError(f"budget settle failed: {type(e).__name__}") from None


class ThreadDeleter(Protocol):
    def delete_thread(self, thread_id: str) -> None: ...


PURGE_BATCH = 20
TouchStatus = Literal["ok", "too_many_sessions", "turn_limit"]


class Sessions:
    """Registry of conversations: validates ids, expires old ones, bounds how many exist and how long each can grow."""

    def __init__(self, path: Path, clock: Callable[[], float] = time.time) -> None:
        self.path, self.clock = path, clock
        try:
            with closing(_connect(path)) as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS sessions "
                    "(id TEXT PRIMARY KEY, last_seen REAL NOT NULL, turns INTEGER NOT NULL DEFAULT 0)"
                )
        except (sqlite3.Error, OSError) as e:
            raise StoreError(f"cannot open session store: {e}") from e

    def touch(
        self,
        session_id: str,
        ttl_seconds: float,
        max_sessions: int,
        max_turns: int,
        checkpointer: ThreadDeleter | None,
    ) -> TouchStatus:
        """Record one more turn for this session, or say why it can't be accepted."""
        if not valid_session_id(session_id):
            raise ValueError("invalid session id")
        now = self.clock()
        try:
            with closing(_connect(self.path)) as db:
                db.execute("BEGIN IMMEDIATE")
                try:
                    cutoff = now - ttl_seconds
                    # Purge a bounded batch per call so the write lock is never held for long; the rest go next time.
                    expired = [
                        r[0]
                        for r in db.execute(
                            "SELECT id FROM sessions WHERE last_seen < ? ORDER BY last_seen LIMIT ?",
                            (cutoff, PURGE_BATCH),
                        )
                    ]
                    for sid in expired:
                        # Delete the stored conversation first and the registry row only if that worked, so a failure
                        # leaves the row to retry instead of orphaning a checkpoint that a reused id would revive.
                        # Done while holding the write lock so a concurrent request can't revive the id mid-delete.
                        try:
                            if checkpointer:
                                checkpointer.delete_thread(sid)
                            db.execute("DELETE FROM sessions WHERE id = ?", (sid,))
                        except Exception:
                            log.warning("could not delete checkpoints for expired session %s", sid, exc_info=True)
                    row = db.execute("SELECT turns FROM sessions WHERE id = ?", (session_id,)).fetchone()
                    status: TouchStatus = "ok"
                    if row is None:
                        count = db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
                        if count >= max_sessions:
                            status = "too_many_sessions"
                        else:
                            db.execute(
                                "INSERT INTO sessions (id, last_seen, turns) VALUES (?, ?, 1)", (session_id, now)
                            )
                    elif row[0] >= max_turns:
                        status = "turn_limit"  # last_seen is not refreshed, so a maxed-out session still expires
                    else:
                        db.execute(
                            "UPDATE sessions SET last_seen = ?, turns = turns + 1 WHERE id = ?", (now, session_id)
                        )
                    db.execute("COMMIT")
                    return status
                except BaseException:
                    if db.in_transaction:
                        db.execute("ROLLBACK")
                    raise
        except (sqlite3.Error, OSError) as e:
            raise StoreError(f"session store failed: {e}") from e
