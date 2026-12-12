"""Runtime settings, loaded from environment / .env. Budget limits live here so they are in one place."""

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
    retriever: str = "hybrid"  # bm25 | embeddings | hybrid (the latter two need `nix develop` on NixOS)
    max_turn_context_chars: int = 30000  # total conversation size the agent may resend in one turn
    max_agent_steps: int = 6
    daily_budget_usd: float = 1.00
    kill_switch: bool = False


def get_settings() -> Settings:
    return Settings()
