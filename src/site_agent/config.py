"""Runtime settings, loaded from environment / .env. Budget limits live here so they are in one place."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    agent_model: str = "claude-sonnet-5-5"
    guard_model: str = "claude-haiku-5-5"

    # Budget safeguards: defaults are intentionally conservative.
    max_output_tokens: int = 600
    max_input_chars: int = 1000
    max_context_chars: int = 20000
    max_tool_chars: int = 2500  # per tool result
    # user turns of history the agent model sees (older ones stay stored but are not resent)
    max_history_turns: int = Field(default=6, ge=1)
    # recent messages the guard sees, so attacks can't be split across turns
    guard_history_messages: int = Field(default=4, ge=1)
    session_ttl_hours: float = 24.0
    max_sessions: int = 500  # caps stored conversations (disk growth / abuse)
    max_turns_per_session: int = Field(default=40, ge=1)  # caps one conversation's stored checkpoints
    data_dir: str = "data"  # SQLite files: budget ledger, sessions, checkpoints
    breaker_seconds: float = 300.0  # how long to stop calling the provider after a billing/auth error
    retriever: str = "hybrid"  # bm25 | embeddings | hybrid (the latter two need `nix develop` on NixOS)
    max_turn_context_chars: int = 20000  # total conversation size the agent may resend in one turn
    max_agent_steps: int = 6
    daily_budget_usd: float = 1.00
    kill_switch: bool = False


def get_settings() -> Settings:
    return Settings()
