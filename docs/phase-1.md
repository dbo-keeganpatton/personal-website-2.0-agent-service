# Phase 1: LangChain basics

Code: `models.py`, `prompts.py`, `guard.py`, `answer.py`, `cost.py`, `pipeline.py`, `cli.py`.

- **Chat model** (`models.py`): `init_chat_model` returns a provider-neutral `BaseChatModel`. Swapping providers is a config change.
  `max_tokens` is a per-call output cap (budget layer 4). The API returned a 400 when we passed `temperature` to these models, so we don't set it. Retries are limited (`max_retries=1`) because each retry is billed.
- **Prompt templates** (`prompts.py`): `ChatPromptTemplate` turns a dict into a list of messages. Untrusted user text goes only
  in the human message and the guard prompt says so. This lowers (never eliminates) prompt-injection risk.
- **Runnables and LCEL** (`answer.py`): everything is a `Runnable` with `.invoke()`. `a | b` makes a pipeline, here
  `prompt | llm | StrOutputParser()`. Same interface everywhere is why chains, graphs and tools compose later.
- **Structured output** (`guard.py`): `.with_structured_output(GuardVerdict)` makes the model fill a Pydantic schema (via tool calling),
  so code branches on `verdict.decision` instead of parsing prose.
- **Dependency injection for tests**: chains take their LLM as an argument, so tests pass fakes and never touch the network.
- **Usage/cost** (`cost.py`, `pipeline.py`): `get_usage_metadata_callback()` collects token counts per model across all calls in a block.
  Prices were placeholders in phase 1 and are now the real ones (see the pricing note in `cost.py`). Unknown models are priced at worst case.
- **Cheap checks first** (`pipeline.py`): kill switch, empty/oversized input are rejected before any paid call; the cheap Haiku
  guard runs before the more expensive answer model.

Evals: `uv run pytest -m eval` runs real-model guard cases (`tests/test_guard_eval.py`). Default `pytest` skips them.

Hardening after review: usage that the callback fails to record is charged at a worst-case estimate (never $0); failures after a
paid call log the estimated cost before re-raising; anything but a clear `allow` is a refusal; the knowledge context has a size cap
(input cost must be bounded) and `README.md` is not loaded as knowledge; the kill switch returns a refusal.

**No in-app spend cap exists yet.** Until phase 4 the only hard limit is the Console prepaid balance. Prices in `cost.py` were
placeholders at this point (replaced with real prices in phase 5). The guard is a screening layer, not a security boundary: it can be bypassed, and there is no output
filter yet (phase 4).

Limits to know: the pipeline is plain Python control flow (phase 2 makes it a LangGraph); there is no retrieval yet (context is
whatever is in `knowledge/`); there is no persistent budget counter yet (phase 4).
