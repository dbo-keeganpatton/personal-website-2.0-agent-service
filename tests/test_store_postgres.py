"""PostgresLedger against a real Postgres. Skipped unless TEST_DATABASE_URL points at a THROWAWAY database
(the tests empty its `spend` table). Example: see docs/deploy.md."""

import os
import threading
import traceback
from collections.abc import Iterator

import psycopg
import pytest

from site_agent.config import Settings
from site_agent.store import PostgresLedger, StoreError

URL = os.environ.get("TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not URL, reason="set TEST_DATABASE_URL to a throwaway Postgres to run")
DAY = 86400.0


@pytest.fixture(autouse=True)
def clean() -> Iterator[None]:
    PostgresLedger(URL)  # creates the table
    with psycopg.connect(URL) as db:
        db.execute("TRUNCATE spend")
    yield


def test_reserve_respects_cap_and_changes_nothing_when_denied() -> None:
    ledger = PostgresLedger(URL)
    assert ledger.reserve(0.6, cap=1.0)
    assert ledger.reserve(0.5, cap=1.0) is None
    assert ledger.spent_today() == pytest.approx(0.6)
    assert ledger.reserve(0.4, cap=1.0)


def test_a_single_reservation_above_the_cap_is_denied_on_a_fresh_day() -> None:
    ledger = PostgresLedger(URL)
    assert ledger.reserve(2.0, cap=1.0) is None
    assert ledger.spent_today() == 0.0


def test_settle_refunds_never_goes_negative_and_can_exceed_the_reservation() -> None:
    ledger = PostgresLedger(URL)
    r = ledger.reserve(0.45, cap=1.0)
    assert r
    ledger.settle(r, 0.01)
    assert ledger.spent_today() == pytest.approx(0.01)
    ledger.settle(r, 0.0)
    assert ledger.spent_today() == 0.0
    r2 = ledger.reserve(0.1, cap=1.0)
    assert r2
    ledger.settle(r2, 0.3)
    assert ledger.spent_today() == pytest.approx(0.3)


def test_resets_each_utc_day_persists_across_instances_and_refunds_the_original_day() -> None:
    now = [DAY - 5]
    ledger = PostgresLedger(URL, clock=lambda: now[0])
    r0 = ledger.reserve(0.45, cap=1.0)
    assert r0
    assert PostgresLedger(URL, clock=lambda: now[0]).spent_today() == pytest.approx(0.45)  # a "restart"
    now[0] = DAY + 5
    assert ledger.spent_today() == 0.0 and ledger.reserve(0.45, cap=1.0)
    ledger.settle(r0, 0.01)  # refunds day 0, not day 1
    assert ledger.spent_today() == pytest.approx(0.45)
    now[0] = 0.0
    assert ledger.spent_today() == pytest.approx(0.01)


def test_concurrent_reservations_can_never_exceed_the_cap() -> None:
    ledger = PostgresLedger(URL)
    granted: list[bool] = []

    def worker() -> None:
        granted.append(ledger.reserve(0.1, cap=1.0) is not None)

    threads = [threading.Thread(target=worker) for _ in range(30)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sum(granted) == 10 and ledger.spent_today() == pytest.approx(1.0)


@pytest.mark.parametrize("host", ["127.0.0.1:1", "[bad"])  # unreachable, and malformed (the parser may echo the DSN)
def test_broken_database_url_fails_closed_without_leaking_it(host: str) -> None:
    secret = "hunter" + "2secret"  # built at runtime so the traceback's source lines don't contain it
    with pytest.raises(StoreError) as e:
        PostgresLedger(f"postgresql://user:{secret}@{host}/nope")
    assert secret not in "".join(traceback.format_exception(e.value))  # the log formatter prints the cause chain


def test_database_url_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgres://x")
    assert Settings().database_url == "postgres://x"
    assert "postgres://x" not in repr(Settings())
