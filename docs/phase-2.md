# Phase 2: tools + LangGraph

Code: `graph.py`, `tools.py`, `knowledge.py`, `agent.py` (+ `cli.py` now runs the graph).

- **State** (`AgentState`): a dict flowing through the graph. `messages` has a reducer (`add_messages`), so node updates are appended;
  `allowed`/`reason` are plain fields that get overwritten. Nodes return PARTIAL updates, never the whole state.
- **Nodes** are plain functions: `guard`, `agent`, `tools` (prebuilt `ToolNode`), `refuse`.
- **Edges**: fixed (`tools -> agent`, the loop) and conditional (`guard -> agent|refuse` via our router,
  `agent -> tools|END` via the prebuilt `tools_condition`, which just checks for tool calls on the last message).
- **Tool calling**: `llm.bind_tools(tools)` sends the tools' JSON schemas to the model. The model never runs anything; it emits a
  `tool_calls` request, `ToolNode` executes it and appends a `ToolMessage`, and the loop calls the model again. Tool docstrings are
  the model's only guide for choosing a tool, so they are prompts.
- **Fixed pipeline vs agent**: guard->refuse is deterministic routing; the agent<->tools loop is model-driven. The graph mixes both on purpose.
- **Bounds**: `recursion_limit = 2*max_agent_steps + 3` stops runaway loops (`GraphRecursionError` -> friendly message, cost still
  estimated); tool output is truncated at 2500 chars because it re-enters the model's context on every loop iteration.
- **Testing without a network**: `ScriptedModel` (a fake chat model with a no-op `bind_tools`) replays tool calls, so tests cover
  the tool path, refusals, endless loops and unknown tools.

Observed: a tool-using answer costs ~10x a refusal (~$0.012 vs ~$0.001 at placeholder prices) because every loop iteration resends
the whole conversation. This is why the step limit and the phase 4 budget matter.

Evals: `tests/test_agent_eval.py` (real model) checks the right tool is chosen for 4 question types.

Known gaps: `knowledge/` is SAMPLE data (phase 3 ingests the real site); `search_posts` is naive keyword overlap; no memory across
turns (phase 4); the guard sees only the latest message; errors from the provider are re-raised (graceful degradation is phase 4/5).
