# AGENTS.md
Python 3.13, uv, LangChain/LangGraph, pytest, ruff, pyright. Layout: `src/site_agent/`, `tests/`, `evals/` (data/notes), `knowledge/`; opt-in evals live in `tests/` marked `eval` (`uv run pytest -m eval`: real-model ones cost money; the embeddings one needs a model download).
Checks (must pass): `nix run nixpkgs#ruff -- check . && uv run pyright && uv run pytest`. (The PyPI ruff binary will not run on NixOS, so use the nix one.)
Embeddings (`RETRIEVER=hybrid|embeddings`, retrieval evals) need native libs: on NixOS run them inside `nix develop`. Re-generate knowledge with `uv run site-agent-ingest <site repo>` (read-only on the site).
Runtime state (budget ledger, sessions, checkpoints) is SQLite under `data/` (gitignored). Entry point for the web service is `chat.ChatService`.
Rules: tests use fake LLMs, never the network; real-model evals are opt-in. Never commit `.env`.
Agent persona: third-person assistant about Keegan. PII (address, income, family) is forbidden content.
Budget limits live in `config.py`; do not weaken them without updating PLAN.md.
Public repo: never commit secrets, `.env`, or the owner's real email (use the GitHub noreply address). `tests/test_no_secrets.py` guards this.
