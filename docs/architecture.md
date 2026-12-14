# Architecture

How the pieces fit together, and where LangChain / LangGraph are used. For the reasoning and measurements, see `docs/phase-N.md`.

## System

```mermaid
flowchart LR
    V[Visitor browser] -->|"POST /api/chat"| S["Site (Next.js, Heroku)<br/>/api/chat proxy + ChatWidget"]
    S -->|"POST /v1/chat (Bearer key, SSE)"| A["Agent service (FastAPI, Heroku container)"]
    A --> C[ChatService]
    C -->|reserve / settle| PG[("Heroku Postgres<br/>daily budget ledger")]
    C -->|sessions, checkpoints| SQ[("SQLite on the dyno<br/>(ephemeral)")]
    C --> G[LangGraph turn]
    G -->|"guard (Haiku), agent (Sonnet)"| AN[Anthropic API]
    G --> KB["knowledge/ markdown<br/>BM25 / embeddings / hybrid"]
```

The browser never sees the service URL or key. Each layer adds only what the one before can't: the site has a small rate limit;
the service has the authoritative per-IP limit, the concurrency cap, signed sessions, the budget and the guards.

## One chat turn

`ChatService.ask` (`chat.py`) runs these steps in order, and fails closed if any store is unavailable:

1. Pre-check input length and the session id (`agent.precheck`).
2. Circuit breaker: if a billing/auth error happened recently, answer "unavailable" without calling the provider.
3. **Reserve** the turn's worst-case cost in the ledger. Over the daily cap: "unavailable".
4. Register the turn in the session store (session TTL, session cap, turns per session).
5. Run the graph (below).
6. **Settle** the reservation to the real cost (a refund if it was cheaper).

## The graph (LangGraph, `graph.py`)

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

| Node | What it does |
|---|---|
| `guard` | Haiku returns a typed `GuardVerdict` (injection, PII requests, off-topic) using the last few messages as context. |
| `agent` | Sonnet, with the tools bound. Either asks for tool calls or writes the answer. |
| `tools` | `search_knowledge`, `get_about`, `get_experience`, `get_projects`, `get_contact_info`. Results are wrapped as untrusted content. |
| `refuse` | Canned refusal, marked so the refused turn is hidden from the agent on later turns. |
| `filter` | Output check (e.g. PII patterns); replaces a blocked answer, including in the stored history. |

The `tools -> agent` edge is the loop; `max_agent_steps` bounds it (`GraphRecursionError` is caught). State is `MessagesState`
plus a few flags. The checkpointer (`SqliteSaver`) stores each conversation by session id, which is the memory.

## RAG

`knowledge/` is generated from the site repo by `site-agent-ingest` (read-only on the site; PII scan before writing). `load_chunks`
splits each doc on `##` sections into chunks of at most about 1200 characters, each prefixed with its document title.
Retrieval is behind one interface with three implementations, chosen by `RETRIEVER`:

- `bm25`: word overlap weighted by rarity. No model. **What production runs** (fits a 512 MB dyno).
- `embeddings`: `bge-small-en-v1.5` via fastembed + LangChain's `InMemoryVectorStore`. Matches meaning.
- `hybrid`: both rankings fused with reciprocal rank fusion.

RAG is a tool (`search_knowledge`) the agent chooses to call; broad questions use the whole-document tools instead.

## Where LangChain and LangGraph are used

| Piece | File | Role |
|---|---|---|
| `init_chat_model` | `models.py` | Builds the Claude models (Sonnet agent, Haiku guard); swapping a model is a config change. |
| Messages | `graph.py` | `HumanMessage`, `AIMessage`, `SystemMessage`, `ToolMessage`: the shared conversation format. |
| LCEL `\|` chain | `guard.py` | `RunnableLambda \| prompt \| structured_llm`. |
| `with_structured_output` | `guard.py` | The guard returns a typed verdict, not free text. |
| `@tool`, `bind_tools` | `tools.py`, `graph.py` | Python functions become tool schemas the model can call. |
| Usage callback | `pipeline.py`, `agent.py` | Token counts per call, converted to dollars by `cost.py`. |
| `Embeddings`, `InMemoryVectorStore` | `retrieval.py` | Only when embeddings are on. |
| `StateGraph`, `ToolNode`, `tools_condition`, `SqliteSaver` | `graph.py`, `chat.py` | Nodes, edges, the tool loop and per-session memory. |

Not LangChain: the budget ledger and sessions (`store.py`), rate limits and the FastAPI/SSE layer (`api.py`, `limits.py`),
PII scanning (`pii.py`, `ingest.py`), the circuit breaker (`resilience.py`), and BM25 itself.

## What lives where at runtime

| State | Store | Survives a restart? |
|---|---|---|
| Daily budget ledger | Heroku Postgres (`DATABASE_URL`; SQLite locally) | yes |
| Sessions, conversation checkpoints | SQLite under `DATA_DIR` | no |
| Per-IP rate limits, circuit breaker | memory | no |
