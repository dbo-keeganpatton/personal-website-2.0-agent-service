from pathlib import Path

import pytest

from site_agent.config import Settings


def test_budget_defaults_are_conservative(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here, so defaults apply
    s = Settings()
    assert s.daily_budget_usd <= 1.0
    assert s.max_agent_steps <= 6
    assert s.kill_switch is False
