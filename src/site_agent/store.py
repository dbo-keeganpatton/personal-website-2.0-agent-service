"""Persistent state in SQLite: the daily budget ledger and the session registry.

Design rules (see PLAN.md "Budget safety"):
- The ledger RESERVES a turn's worst-case cost BEFORE any paid call, then settles to the real cost afterwards.
- Any failure reading or writing the store raises `StoreError`; callers must treat it as "refuse" (fail closed).
- `BEGIN IMMEDIATE` takes SQLite's write lock before the counter is read, so concurrent requests cannot both pass.
"""

import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

SESSION_ID_RE = re.compile(r"[A-Za-z0-9_-]{8,64}")


def valid_session_id(session_id: str) -> bool:
    """fullmatch, not match+`$`: `$` also matches before a trailing newline."""
    return SESSION_ID_RE.fullmatch(session_id) is not None


class StoreError(Exception):
    """The persistent store could not be read or written. Callers must fail closed."""


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path, timeout=5, isolation_level=None)  # isolation_level=None: we manage transactions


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

    def reserve(self, amount: float, cap: float) -> bool:
        """Add `amount` to today's total if it stays <= cap. Returns False (and changes nothing) otherwise."""
        try:
            with closing(_connect(self.path)) as db:
                db.execute("BEGIN IMMEDIATE")
                try:
                    row = db.execute("SELECT usd FROM spend WHERE day = ?", (self._day(),)).fetchone()
                    used = float(row[0]) if row else 0.0
                    if used + amount > cap:
                        db.execute("ROLLBACK")
                        return False
                    db.execute(
                        "INSERT INTO spend (day, usd) VALUES (?, ?) ON CONFLICT(day) DO UPDATE SET usd = usd + ?",
                        (self._day(), amount, amount),
                    )
                    db.execute("COMMIT")
                    return True
                except BaseException:
                    if db.in_transaction:
                        db.execute("ROLLBACK")
                    raise
        except (sqlite3.Error, OSError) as e:
            raise StoreError(f"budget reserve failed: {e}") from e

    def settle(self, reserved: float, actual: float) -> None:
        """Replace a reservation with the real cost (a refund if actual < reserved)."""
        try:
            with closing(_connect(self.path)) as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute(
                    "INSERT INTO spend (day, usd) VALUES (?, ?) ON CONFLICT(day) DO UPDATE SET usd = MAX(0, usd + ?)",
                    (self._day(), max(0.0, actual - reserved), actual - reserved),
                )
                db.execute("COMMIT")
        except (sqlite3.Error, OSError) as e:
            raise StoreError(f"budget settle failed: {e}") from e


class ThreadDeleter(Protocol):
    def delete_thread(self, thread_id: str) -> None: ...


class Sessions:
    """Registry of conversation ids with last-seen times: validates ids, expires old ones, bounds how many exist."""

    def __init__(self, path: Path, clock: Callable[[], float] = time.time) -> None:
        self.path, self.clock = path, clock
        try:
            with closing(_connect(path)) as db:
                db.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, last_seen REAL NOT NULL)")
        except (sqlite3.Error, OSError) as e:
            raise StoreError(f"cannot open session store: {e}") from e

    def touch(self, session_id: str, ttl_seconds: float, max_sessions: int, checkpointer: ThreadDeleter | None) -> bool:
        """Record activity. Returns False if this would exceed `max_sessions` (after dropping expired ones)."""
        if not valid_session_id(session_id):
            raise ValueError("invalid session id")
        now = self.clock()
        try:
            with closing(_connect(self.path)) as db:
                db.execute("BEGIN IMMEDIATE")
                expired = [
                    r[0] for r in db.execute("SELECT id FROM sessions WHERE last_seen < ?", (now - ttl_seconds,))
                ]
                db.execute("DELETE FROM sessions WHERE last_seen < ?", (now - ttl_seconds,))
                known = db.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone()
                count = db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
                ok = bool(known) or count < max_sessions
                if ok:
                    db.execute(
                        "INSERT INTO sessions (id, last_seen) VALUES (?, ?) "
                        "ON CONFLICT(id) DO UPDATE SET last_seen = excluded.last_seen",
                        (session_id, now),
                    )
                db.execute("COMMIT")
        except (sqlite3.Error, OSError) as e:
            raise StoreError(f"session store failed: {e}") from e
        if checkpointer:
            for sid in expired:  # delete stored conversations outside the transaction; failures are non-fatal
                try:
                    checkpointer.delete_thread(sid)
                except Exception:  # noqa: BLE001
                    pass
        return ok
