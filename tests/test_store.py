import threading
from pathlib import Path

import pytest

from site_agent.store import Ledger, Sessions, StoreError

DAY = 86400.0


def test_reserve_respects_cap_and_changes_nothing_when_denied(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "b.sqlite")
    assert ledger.reserve(0.6, cap=1.0)
    assert not ledger.reserve(0.5, cap=1.0)  # 1.1 > 1.0
    assert ledger.spent_today() == pytest.approx(0.6)  # the denied request left no trace
    assert ledger.reserve(0.4, cap=1.0)  # exactly at the cap is allowed


def test_settle_refunds_and_never_goes_negative(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "b.sqlite")
    ledger.reserve(0.45, cap=1.0)
    ledger.settle(0.45, 0.01)
    assert ledger.spent_today() == pytest.approx(0.01)
    ledger.settle(5.0, 0.0)  # absurd refund
    assert ledger.spent_today() == 0.0


def test_settle_can_charge_more_than_reserved(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "b.sqlite")
    ledger.reserve(0.1, cap=1.0)
    ledger.settle(0.1, 0.3)  # the real cost exceeded the estimate: the ledger records the truth
    assert ledger.spent_today() == pytest.approx(0.3)


def test_budget_resets_each_utc_day_and_persists_across_restarts(tmp_path: Path) -> None:
    now = [0.0]
    path = tmp_path / "b.sqlite"
    ledger = Ledger(path, clock=lambda: now[0])
    assert ledger.reserve(1.0, cap=1.0) and not ledger.reserve(0.01, cap=1.0)
    assert Ledger(path, clock=lambda: now[0]).spent_today() == 1.0  # a restart does not reset the counter
    now[0] += DAY
    assert ledger.spent_today() == 0.0 and ledger.reserve(1.0, cap=1.0)  # new day, fresh budget


def test_concurrent_reservations_can_never_exceed_the_cap(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "b.sqlite")
    granted: list[bool] = []

    def worker() -> None:
        granted.append(ledger.reserve(0.1, cap=1.0))

    threads = [threading.Thread(target=worker) for _ in range(30)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(granted) == 10 and ledger.spent_today() == pytest.approx(1.0)


def test_unusable_store_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(StoreError):
        Ledger(tmp_path)  # a directory is not a database file
    ledger = Ledger(tmp_path / "b.sqlite")
    (tmp_path / "b.sqlite").unlink()
    (tmp_path / "b.sqlite").mkdir()  # the database file is replaced by a directory mid-flight
    with pytest.raises(StoreError):
        ledger.reserve(0.1, cap=1.0)
    with pytest.raises(StoreError):
        ledger.spent_today()


class Spy:
    def __init__(self) -> None:
        self.deleted: list[str] = []

    def delete_thread(self, thread_id: str) -> None:
        self.deleted.append(thread_id)


def test_sessions_validate_ids(tmp_path: Path) -> None:
    sessions = Sessions(tmp_path / "s.sqlite")
    for bad in ["", "short", "has space!!", "x" * 65, "../../etc/passwd", "a" * 8 + "\n"]:
        with pytest.raises(ValueError):
            sessions.touch(bad, 3600, 10, None)


def test_sessions_expire_and_delete_stored_conversations(tmp_path: Path) -> None:
    now = [1000.0]
    sessions = Sessions(tmp_path / "s.sqlite", clock=lambda: now[0])
    spy = Spy()
    assert sessions.touch("session-one", 3600, 10, spy)
    now[0] += 7200
    assert sessions.touch("session-two", 3600, 10, spy)  # triggers the purge of session-one
    assert spy.deleted == ["session-one"]


def test_session_cap_blocks_new_sessions_but_not_existing_ones(tmp_path: Path) -> None:
    sessions = Sessions(tmp_path / "s.sqlite")
    assert sessions.touch("session-one", 3600, 2, None) and sessions.touch("session-two", 3600, 2, None)
    assert not sessions.touch("session-3333", 3600, 2, None)
    assert sessions.touch("session-one", 3600, 2, None)  # an existing conversation keeps working
