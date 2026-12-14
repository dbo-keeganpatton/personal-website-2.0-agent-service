# AI Site Assistant

Category: AI Engineering

The chat assistant on this site: a LangGraph agent with a guard model, tool calling over a generated knowledge base, and a persistent daily spending cap. Streams answers from a FastAPI service on Heroku.

Technologies: Python, LangGraph, FastAPI, Postgres, Docker

Link: https://github.com/dbo-keeganpatton/personal-website-2.0-agent-service

## Purpose

The "Ask AI" chat on this site. A LangGraph agent that answers questions about my work in the third person, using only content published here. Built to learn agent engineering properly: tool calling, retrieval, guardrails, evals, and keeping a public LLM endpoint cheap and safe. It runs as a separate Python service, so a problem with the agent or its billing can only ever affect the chat widget, never the rest of the site.

## Architecture

(Image: Architecture: the browser calls the site's chat route, which calls a FastAPI agent service. The service checks a Postgres budget ledger and SQLite sessions, then runs a LangGraph turn that uses the Anthropic API and a local knowledge base.)

The browser never sees the service URL or key. The site's route forwards each message with a shared secret, and the service streams the answer back as server-sent events. Each layer adds only what the one before it cannot: the site has a small rate limit, and the service has the authoritative per-visitor limit, signed conversation tokens, a concurrency cap and the budget.

## How a Turn Works

(Image: LangGraph: START, then a guard node. Allowed questions go to the agent, which loops with a tools node, then through an output filter to END. Refused questions go to a refuse node, then END.)

- A small, cheap model screens the question (private details, prompt injection, off-topic) and returns a typed verdict.
- The main model decides whether to call tools, then loops until it can answer. The loop is step-limited.
- A regex output filter is the last line of defence against leaking contact details or personal data.
- Conversation memory is a LangGraph checkpointer keyed by a signed session.

## Retrieval

The knowledge base is generated from this site's own source by an ingest script, scanned for personal data, then split into chunks that carry their document title. Search is a tool the agent chooses to call, next to whole-document tools for broad questions like "what's his work history?". I compared word-based (BM25), embedding and hybrid retrieval on a small hand-written set of 22 questions (hit@3 of 0.86 for BM25 against 0.95 for hybrid) and shipped BM25, because the difference was about one question and it fits a small container with no model download.

## Cost and Safety

- A turn's worst-case cost is reserved in a Postgres ledger before any paid call, then settled to the real cost (about one cent per answer).
- The daily cap survives restarts. If the database or provider fails, the chat degrades to a friendly message and points to the contact form.
- A circuit breaker stops calling the provider after billing or auth errors.
- Per-visitor rate limits, a concurrency cap, and size limits on messages, context and answers.
- Logs never contain message text, answers or tokens, and tests enforce it.

## Testing

Over 250 tests run against fake models and never touch the network. Evals that call the real model, such as prompt-injection attempts, are opt-in because they cost money, and retrieval quality is scored on a hand-written question set. The Postgres ledger is also tested against a real database, including concurrent requests that must never exceed the cap.

## Tooling

- Python, uv, pytest, pyright, ruff
- LangChain and LangGraph
- Anthropic Claude (Haiku guard, Sonnet agent)
- FastAPI with server-sent events
- Heroku Postgres, SQLite
- Docker, GitHub Actions
