import logging
import threading
from pathlib import Path

import pytest

from site_agent.store import Ledger, Sessions, StoreError

DAY = 86400.0


def test_reserve_respects_cap_and_changes_nothing_when_denied(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "b.sqlite")
    assert ledger.reserve(0.6, cap=1.0)
    assert ledger.reserve(0.5, cap=1.0) is None  # 1.1 > 1.0
    assert ledger.spent_today() == pytest.approx(0.6)  # the denied request left no trace
    assert ledger.reserve(0.4, cap=1.0)  # exactly at the cap is allowed


def test_settle_refunds_and_never_goes_negative(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "b.sqlite")
    r = ledger.reserve(0.45, cap=1.0)
    assert r
    ledger.settle(r, 0.01)
    assert ledger.spent_today() == pytest.approx(0.01)
    ledger.settle(r, 0.0)  # an absurd second refund
    assert ledger.spent_today() == 0.0


def test_settle_can_record_more_than_reserved_so_the_cap_is_soft(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "b.sqlite")
    r = ledger.reserve(0.1, cap=1.0)
    assert r
    ledger.settle(r, 0.3)  # the real cost exceeded the estimate: the ledger records the truth
    assert ledger.spent_today() == pytest.approx(0.3)


def test_budget_resets_each_utc_day_and_persists_across_restarts(tmp_path: Path) -> None:
    now = [0.0]
    path = tmp_path / "b.sqlite"
    ledger = Ledger(path, clock=lambda: now[0])
    assert ledger.reserve(1.0, cap=1.0) and ledger.reserve(0.01, cap=1.0) is None
    assert Ledger(path, clock=lambda: now[0]).spent_today() == 1.0  # a restart does not reset the counter
    now[0] += DAY
    assert ledger.spent_today() == 0.0 and ledger.reserve(1.0, cap=1.0)  # new day, fresh budget


def test_a_refund_after_midnight_goes_back_to_the_day_it_was_taken_from(tmp_path: Path) -> None:
    now = [DAY - 5]  # 23:59:55 UTC on day 0
    ledger = Ledger(tmp_path / "b.sqlite", clock=lambda: now[0])
    r0 = ledger.reserve(0.45, cap=1.0)  # taken on day 0
    assert r0
    now[0] = DAY + 5  # the turn is still running when day 1 starts
    assert ledger.reserve(0.45, cap=1.0)  # taken on day 1
    ledger.settle(r0, 0.01)  # the first turn finishes: must refund DAY 0, not day 1
    assert ledger.spent_today() == pytest.approx(0.45)  # day 1 still carries its own full reservation
    now[0] = 0.0
    assert ledger.spent_today() == pytest.approx(0.01)


def test_concurrent_reservations_can_never_exceed_the_cap(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path / "b.sqlite")
    granted: list[bool] = []

    def worker() -> None:
        granted.append(ledger.reserve(0.1, cap=1.0) is not None)

    threads = [threading.Thread(target=worker) for _ in range(30)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(granted) == 10 and ledger.spent_today() == pytest.approx(1.0)


def test_unusable_store_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(StoreError):
        Ledger(tmp_path)  # a directory is not a database file
    ledger = Ledger(tmp_path / "b.sqlite")
    r = ledger.reserve(0.1, cap=1.0)
    assert r
    (tmp_path / "b.sqlite").unlink()
    (tmp_path / "b.sqlite").mkdir()  # the database file is replaced by a directory mid-flight
    with pytest.raises(StoreError):
        ledger.reserve(0.1, cap=1.0)
    with pytest.raises(StoreError):
        ledger.settle(r, 0.0)
    with pytest.raises(StoreError):
        ledger.spent_today()


class Spy:
    def __init__(self, fail: bool = False) -> None:
        self.deleted: list[str] = []
        self.fail = fail

    def delete_thread(self, thread_id: str) -> None:
        if self.fail:
            raise OSError("disk on fire")
        self.deleted.append(thread_id)


def touch(s: Sessions, sid: str, spy: Spy | None = None, *, max_sessions: int = 10, max_turns: int = 40) -> str:
    return s.touch(sid, 3600, max_sessions, max_turns, spy)


def test_sessions_validate_ids(tmp_path: Path) -> None:
    sessions = Sessions(tmp_path / "s.sqlite")
    for bad in ["", "short", "has space!!", "x" * 65, "../../etc/passwd", "a" * 8 + "\n"]:
        with pytest.raises(ValueError):
            touch(sessions, bad)


def test_sessions_expire_and_delete_stored_conversations(tmp_path: Path) -> None:
    now = [1000.0]
    sessions = Sessions(tmp_path / "s.sqlite", clock=lambda: now[0])
    spy = Spy()
    assert touch(sessions, "session-one", spy) == "ok"
    now[0] += 7200
    assert touch(sessions, "session-two", spy) == "ok"  # triggers the purge of session-one
    assert spy.deleted == ["session-one"]


def test_a_failed_checkpoint_delete_keeps_the_row_and_is_retried_so_nothing_is_orphaned(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    now = [1000.0]
    sessions = Sessions(tmp_path / "s.sqlite", clock=lambda: now[0])
    touch(sessions, "session-one", Spy())
    now[0] += 7200
    with caplog.at_level(logging.WARNING):
        assert touch(sessions, "session-two", Spy(fail=True)) == "ok"  # one failed delete must not fail the request
    assert "could not delete checkpoints for expired session session-one" in caplog.text
    good = Spy()
    assert touch(sessions, "session-three", good) == "ok"
    assert good.deleted == ["session-one"]  # retried next time and succeeded: the row was not dropped on failure


def test_a_burst_of_expired_sessions_is_purged_in_bounded_batches(tmp_path: Path) -> None:
    from site_agent.store import PURGE_BATCH

    now = [1000.0]
    sessions = Sessions(tmp_path / "s.sqlite", clock=lambda: now[0])
    for i in range(PURGE_BATCH + 5):
        touch(sessions, f"session-{i:04d}", None, max_sessions=1000)
    now[0] += 7200
    spy = Spy()
    touch(sessions, "session-new1", spy, max_sessions=1000)
    assert len(spy.deleted) == PURGE_BATCH  # the write lock is never held for an unbounded purge
    touch(sessions, "session-new2", spy, max_sessions=1000)
    assert len(spy.deleted) == PURGE_BATCH + 5


def test_session_cap_blocks_new_sessions_but_not_existing_ones(tmp_path: Path) -> None:
    sessions = Sessions(tmp_path / "s.sqlite")
    assert touch(sessions, "session-one", max_sessions=2) == "ok"
    assert touch(sessions, "session-two", max_sessions=2) == "ok"
    assert touch(sessions, "session-3333", max_sessions=2) == "too_many_sessions"
    assert touch(sessions, "session-one", max_sessions=2) == "ok"  # an existing conversation keeps working


def test_a_conversation_cannot_grow_forever(tmp_path: Path) -> None:
    now = [1000.0]
    sessions = Sessions(tmp_path / "s.sqlite", clock=lambda: now[0])
    assert [touch(sessions, "session-one", max_turns=3) for _ in range(4)] == ["ok", "ok", "ok", "turn_limit"]
    now[0] += (
        7200  # a maxed-out session still expires (last_seen is not refreshed by rejected turns), then restarts fresh
    )
    assert touch(sessions, "session-one", max_turns=3) == "ok"
