# Phase 1: LangChain basics

Code: `models.py`, `prompts.py`, `guard.py`, `answer.py`, `cost.py`, `pipeline.py`, `cli.py`.

- **Chat model** (`models.py`): `init_chat_model` returns a provider-neutral `BaseChatModel`. Swapping providers is a config change.
  `max_tokens` is a per-call output cap (budget layer 4). New Claude models reject `temperature`.
- **Prompt templates** (`prompts.py`): `ChatPromptTemplate` turns a dict into a list of messages. Untrusted user text goes only
  in the human message and the guard prompt says so. This lowers (never eliminates) prompt-injection risk.
- **Runnables and LCEL** (`answer.py`): everything is a `Runnable` with `.invoke()`. `a | b` makes a pipeline, here
  `prompt | llm | StrOutputParser()`. Same interface everywhere is why chains, graphs and tools compose later.
- **Structured output** (`guard.py`): `.with_structured_output(GuardVerdict)` makes the model fill a Pydantic schema (via tool calling),
  so code branches on `verdict.decision` instead of parsing prose.
- **Dependency injection for tests**: chains take their LLM as an argument, so tests pass fakes and never touch the network.
- **Usage/cost** (`cost.py`, `pipeline.py`): `get_usage_metadata_callback()` collects token counts per model across all calls in a block.
  Prices are placeholders: verify them. Unknown models are priced at worst case.
- **Cheap checks first** (`pipeline.py`): kill switch, empty/oversized input are rejected before any paid call; the cheap Haiku
  guard runs before the more expensive answer model.

Evals: `uv run pytest -m eval` runs real-model guard cases (`tests/test_guard_eval.py`). Default `pytest` skips them.

Limits to know: the pipeline is plain Python control flow (phase 2 makes it a LangGraph); there is no retrieval yet (context is
whatever is in `knowledge/`); there is no persistent budget counter yet (phase 4).
