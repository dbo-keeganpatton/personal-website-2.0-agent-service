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
    data_dir: str = "data"  # SQLite files: sessions, checkpoints, and the budget ledger unless DATABASE_URL is set
    # Postgres URL for the budget ledger (Heroku sets DATABASE_URL). Empty: use SQLite under data_dir.
    database_url: str = Field(default="", validation_alias="DATABASE_URL", repr=False)
    breaker_seconds: float = 300.0  # how long to stop calling the provider after a billing/auth error
    # --- web service (phase 5)
    service_api_key: str = ""  # shared secret the site's /api/chat route sends as a Bearer token (>= 32 chars to serve)
    session_secret: str = ""  # signs conversation tokens so clients can't choose or forge session ids (>= 32 chars)
    rate_limit_per_ip: int = Field(default=20, ge=1)
    rate_window_seconds: float = 3600.0
    max_concurrent_turns: int = Field(default=2, ge=1)  # keep <= how many worst-case reservations fit in the daily cap
    stream_chunk_chars: int = Field(default=40, ge=1)
    stream_delay_seconds: float = 0.02  # cosmetic pause between answer chunks
    retriever: str = "hybrid"  # bm25 | embeddings | hybrid (the latter two need `nix develop` on NixOS)
    max_turn_context_chars: int = 20000  # total conversation size the agent may resend in one turn
    max_agent_steps: int = 6
    daily_budget_usd: float = 1.00
    kill_switch: bool = False


def get_settings() -> Settings:
    return Settings()
