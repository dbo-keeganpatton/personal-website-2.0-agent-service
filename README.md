# site-agent

A learning project: a LangGraph agent that answers questions about Keegan (third person), built to plug into
https://keeganpatton.dev. See `PLAN.md` for goals, decisions and phases.

```bash
uv sync
cp .env.example .env   # add an API key
uv run site-agent-ingest ~/Dev/personal-website-2.0   # regenerate knowledge/ from the site
nix develop   # NixOS: needed for embeddings/hybrid retrieval
uv run pytest && uv run pyright && nix run nixpkgs#ruff -- check .   # ruff via nix on NixOS
```
