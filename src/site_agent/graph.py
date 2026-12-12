"""Phase 2: the agent as a LangGraph.

        START -> guard --allow--> agent <--> tools
                   |                |
                   |             (no tool call)
                   |                v
                   +--refuse--> refuse -> END (agent also -> END)

State is a dict that flows through nodes; each node returns a PARTIAL update that is merged in.
`messages` uses a reducer (add_messages) so updates append instead of overwrite.
"""

from collections.abc import Sequence
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from site_agent.pipeline import REFUSAL
from site_agent.prompts import AGENT_SYSTEM_PROMPT

OVER_CONTEXT_MESSAGE = "Sorry, I couldn't work that out. Please try a simpler question or use the contact form."


def message_text(msg: BaseMessage) -> str:
    """Anthropic may return a list of content blocks; keep only the text ones."""
    content = msg.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


def recent_window(messages: Sequence[BaseMessage], max_turns: int) -> list[BaseMessage]:
    """The last `max_turns` user turns. Always starts at a user message, so a tool call keeps its result.

    Older messages stay in the checkpoint but are not resent: history is billed as input on every model call.
    """
    human_idx = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if len(human_idx) <= max_turns:
        return list(messages)
    return list(messages[human_idx[-max_turns] :])


def format_history(messages: Sequence[BaseMessage], limit: int, max_chars: int = 300) -> str:
    """Compact transcript of the last `limit` user/assistant messages for the guard (tool traffic skipped)."""
    lines = []
    for m in messages:
        text = " ".join(message_text(m).split())
        if not text or not isinstance(m, HumanMessage | AIMessage):
            continue
        who = "User" if isinstance(m, HumanMessage) else "Assistant"
        lines.append(f"{who}: {text[:max_chars]}")
    return "\n".join(lines[-limit:]) or "(none)"


class AgentState(MessagesState):
    allowed: bool
    reason: str


def build_graph(
    guard: Runnable,
    llm: BaseChatModel,
    tools: list[BaseTool],
    max_context_chars: int = 30000,
    *,
    max_history_turns: int = 6,
    guard_history_messages: int = 4,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    llm_with_tools = llm.bind_tools(tools)  # advertises tool schemas to the model

    def guard_node(state: AgentState) -> dict:
        question = message_text(state["messages"][-1])
        history = format_history(state["messages"][:-1], guard_history_messages)
        verdict = guard.invoke({"question": question, "history": history})
        allowed = verdict is not None and verdict.decision == "allow"  # anything unclear = refuse
        return {"allowed": allowed, "reason": verdict.reason if verdict else "no verdict"}

    def route_after_guard(state: AgentState) -> Literal["agent", "refuse"]:
        return "agent" if state["allowed"] else "refuse"

    def refuse_node(state: AgentState) -> dict:
        return {"messages": [AIMessage(REFUSAL)]}

    def agent_node(state: AgentState) -> dict:
        # Every loop iteration resends the whole history, so cap its size BEFORE paying for another call.
        window = recent_window(state["messages"], max_history_turns)
        if sum(len(str(m.content)) for m in window) > max_context_chars:
            return {"messages": [AIMessage(OVER_CONTEXT_MESSAGE)]}
        reply = llm_with_tools.invoke([SystemMessage(AGENT_SYSTEM_PROMPT), *window])
        return {"messages": [reply]}

    g = StateGraph(AgentState)
    g.add_node("guard", guard_node)
    g.add_node("refuse", refuse_node)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(tools, handle_tool_errors=True))  # tool exceptions become ToolMessages
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", route_after_guard)
    g.add_conditional_edges("agent", tools_condition)  # -> "tools" if the reply has tool calls, else END
    g.add_edge("tools", "agent")  # the loop: tool results go back to the model
    g.add_edge("refuse", END)
    return g.compile(checkpointer=checkpointer)
