# site-agent

A learning project: a LangGraph agent that answers questions about Keegan (third person), built to plug into
https://keeganpatton.dev. See `PLAN.md` for goals, decisions and phases, and `docs/architecture.md` for the details below.

## Architecture

```mermaid
flowchart LR
    V[Visitor browser] -->|"POST /api/chat"| S["Site (Next.js)<br/>/api/chat proxy + widget"]
    S -->|"POST /v1/chat (Bearer key, SSE)"| A["Agent service (FastAPI)"]
    A --> C[ChatService]
    C -->|reserve / settle| PG[("Postgres: daily budget")]
    C -->|sessions, checkpoints| SQ[("SQLite, ephemeral")]
    C --> G[LangGraph turn]
    G -->|"guard (Haiku), agent (Sonnet)"| AN[Anthropic API]
    G --> KB["knowledge/ + retrieval"]
```

Each chat turn is a LangGraph:

```mermaid
flowchart TD
    START([START]) --> guard
    guard -->|allowed| agent
    guard -->|refused| refuse
    agent -->|tool calls| tools
    tools --> agent
    agent -->|no tool call| filter
    refuse --> END([END])
    filter --> END
```

## Quick start

```bash
uv sync
cp .env.example .env   # add an API key
uv run site-agent-ingest ~/Dev/personal-website-2.0   # regenerate knowledge/ from the site
nix develop   # NixOS: needed for embeddings/hybrid retrieval
uv run pytest && uv run pyright && nix run nixpkgs#ruff -- check .   # ruff via nix on NixOS
```
