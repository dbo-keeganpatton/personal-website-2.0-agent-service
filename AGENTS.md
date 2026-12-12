# AGENTS.md
Python 3.13, uv, LangChain/LangGraph, pytest, ruff, pyright. Layout: `src/site_agent/`, `tests/`, `evals/` (data/notes), `knowledge/`; real-model evals live in `tests/` marked `eval` (`uv run pytest -m eval`, costs money).
Checks (must pass): `nix run nixpkgs#ruff -- check . && uv run pyright && uv run pytest`. (The PyPI ruff binary will not run on NixOS, so use the nix one.)
Rules: tests use fake LLMs, never the network; real-model evals are opt-in. Never commit `.env`.
Agent persona: third-person assistant about Keegan. PII (address, income, family) is forbidden content.
Budget limits live in `config.py`; do not weaken them without updating PLAN.md.
