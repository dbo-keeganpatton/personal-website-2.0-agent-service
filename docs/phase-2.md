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
- **Fixed pipeline vs agent**: the routing after the guard is deterministic code (the guard verdict itself is an LLM call); the agent<->tools loop is model-driven. The graph mixes both on purpose.
- **Bounds**: `recursion_limit = 2*N + 1` allows exactly N agent calls (guard + N agent + N tool rounds; a test asserts the exact count --
  review caught an off-by-one in my first formula). `GraphRecursionError` -> friendly message. Because each loop resends the whole
  history, `agent_node` refuses to call the model once the history exceeds `max_turn_context_chars`, and each tool result is clipped to
  `max_tool_chars`. Together these give a computable per-turn cost ceiling (`worst_case_turn_cost_usd`), used when real usage is missing.
- **Tool errors**: `ToolNode(handle_tool_errors=True)` turns exceptions and unknown tool names into error `ToolMessage`s the model can
  react to, instead of crashing the run. Tool output is wrapped in `<knowledge_data>` tags (a prompt-injection mitigation, not a guarantee).
- **Testing without a network**: `ScriptedModel` (a fake chat model with a no-op `bind_tools`) replays tool calls, so tests cover
  the tool path, refusals, endless loops and unknown tools.

Observed in manual CLI runs (at the placeholder prices of that time; at the real prices a tool-using answer is ~$0.01 and a refusal ~$0.00015): a tool-using answer cost ~12x a refusal, because
every loop iteration resends the whole conversation. This is why the step limit and the phase 4 budget matter.

Evals: `tests/test_agent_eval.py` (real model, through `ask()` so budget layers apply) checks the right tool is chosen for 4 question types.

Known gaps: `knowledge/` is SAMPLE data (phase 3 ingests the real site); `search_posts` is naive keyword overlap; no memory across
turns (phase 4); the guard sees only the latest message; errors from the provider are still re-raised, so the PLAN's graceful-degradation requirement is NOT met yet (phase 4/5); parallel
tool calls within one message are bounded only indirectly (by `max_output_tokens`, tool clipping and the context cap).
