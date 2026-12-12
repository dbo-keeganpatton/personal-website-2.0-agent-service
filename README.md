# site-agent

A learning project: a LangGraph agent that answers questions about Keegan (third person), built to plug into
https://keeganpatton.dev. See `PLAN.md` for goals, decisions and phases.

```bash
uv sync
cp .env.example .env   # add an API key
uv run pytest && uv run pyright && nix run nixpkgs#ruff -- check .   # ruff via nix on NixOS
```
