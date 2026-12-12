"""The agent as a LangGraph (phase 2), with memory, refusals and an output filter (phase 4).

        START -> guard --allow--> agent --tool calls--> tools --> agent (loop)
                   |                |
                   |             no tool call
                   |                v
                   +--refuse--> filter --> END         (refuse --> END)

State is a dict that flows through nodes; each node returns a PARTIAL update that is merged in.
`messages` uses a reducer (add_messages) so updates append instead of overwrite.
"""

from collections.abc import Sequence
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from site_agent.pii import OUTPUT_BLOCKED_MESSAGE, filter_output
from site_agent.pipeline import REFUSAL
from site_agent.prompts import AGENT_SYSTEM_PROMPT

STEP_LIMIT_MESSAGE = "Sorry, I couldn't work that out. Please try a simpler question or use the contact form."
OVER_CONTEXT_MESSAGE = STEP_LIMIT_MESSAGE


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
    max_turns = max(1, max_turns)
    human_idx = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if len(human_idx) <= max_turns:
        return list(messages)
    return list(messages[human_idx[-max_turns] :])


def is_refused(msg: BaseMessage) -> bool:
    return bool(msg.additional_kwargs.get("refused"))


def drop_dangling_tool_calls(messages: Sequence[BaseMessage]) -> list[BaseMessage]:
    """Remove tool calls that have no result (a crash between the model and the tool node leaves one in the checkpoint).

    The provider rejects a history where a tool call has no matching result, which would break the session for good.
    """
    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}
    kept = [
        m for m in messages if not (isinstance(m, AIMessage) and any(tc["id"] not in answered for tc in m.tool_calls))
    ]
    called = {
        tc["id"] for m in kept if isinstance(m, AIMessage) for tc in m.tool_calls
    }  # after dropping, so no orphans
    return [m for m in kept if not (isinstance(m, ToolMessage) and m.tool_call_id not in called)]


def format_history(messages: Sequence[BaseMessage], limit: int, max_chars: int = 300) -> str:
    """Compact transcript of the last `limit` user/assistant messages for the guard (tool traffic skipped)."""
    if limit <= 0:
        return "(none)"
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
    blocked: bool  # the output filter replaced the answer
    limited: str  # "" normally; "step limit" / "context limit" when the turn was stopped before another model call


def build_graph(
    guard: Runnable,
    llm: BaseChatModel,
    tools: list[BaseTool],
    max_context_chars: int = 30000,
    *,
    max_history_turns: int = 6,
    guard_history_messages: int = 4,
    max_agent_steps: int = 6,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    llm_with_tools = llm.bind_tools(tools)  # advertises tool schemas to the model

    def guard_node(state: AgentState) -> dict:
        question = message_text(state["messages"][-1])
        history = format_history(state["messages"][:-1], guard_history_messages)
        verdict = guard.invoke({"question": question, "history": history})
        allowed = verdict is not None and verdict.decision == "allow"  # anything unclear = refuse
        update: dict = {
            "allowed": allowed,
            "reason": verdict.reason if verdict else "no verdict",
            "blocked": False,
            "limited": "",
        }
        if not allowed:
            # Keep the refused message in the stored history (the guard should see it next turn) but flag it, so the
            # agent model never receives it. Same id = the add_messages reducer replaces the stored message.
            last = state["messages"][-1]
            update["messages"] = [
                HumanMessage(last.content, id=last.id, additional_kwargs={**last.additional_kwargs, "refused": True})
            ]
        return update

    def route_after_guard(state: AgentState) -> Literal["agent", "refuse"]:
        return "agent" if state["allowed"] else "refuse"

    def refuse_node(state: AgentState) -> dict:
        return {"messages": [AIMessage(REFUSAL, additional_kwargs={"refused": True})]}

    def agent_node(state: AgentState) -> dict:
        # Every loop iteration resends the whole history, so cap its size BEFORE paying for another call.
        # Count THIS turn's agent calls (AI messages after the latest user message) and stop before call N+1. Done here,
        # not with recursion_limit, so a turn that needs exactly N calls still reaches its filter step and answers.
        messages = state["messages"]
        last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
        if sum(isinstance(m, AIMessage) for m in messages[last_human + 1 :]) >= max_agent_steps:
            return {"messages": [AIMessage(STEP_LIMIT_MESSAGE)], "limited": "step limit"}
        visible = [m for m in messages if not is_refused(m)]
        window = drop_dangling_tool_calls(recent_window(visible, max_history_turns))
        size = sum(len(str(m.content)) + len(str(getattr(m, "tool_calls", ""))) for m in window)
        if size > max_context_chars:
            return {"messages": [AIMessage(OVER_CONTEXT_MESSAGE)], "limited": "context limit"}
        reply = llm_with_tools.invoke([SystemMessage(AGENT_SYSTEM_PROMPT), *window])
        return {"messages": [reply]}

    def filter_node(state: AgentState) -> dict:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and filter_output(message_text(last)) is None:
            blocked = AIMessage(OUTPUT_BLOCKED_MESSAGE, id=last.id, additional_kwargs={"refused": True})
            return {"messages": [blocked], "blocked": True}  # replaces the answer in the stored history too
        return {"blocked": False}

    g = StateGraph(AgentState)
    g.add_node("guard", guard_node)
    g.add_node("refuse", refuse_node)
    g.add_node("agent", agent_node)
    g.add_node("filter", filter_node)
    g.add_node("tools", ToolNode(tools, handle_tool_errors=True))  # tool exceptions become ToolMessages
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", route_after_guard)
    g.add_conditional_edges(
        "agent", tools_condition, {"tools": "tools", END: "filter"}
    )  # tool calls -> loop, else filter
    g.add_edge("filter", END)
    g.add_edge("tools", "agent")  # the loop: tool results go back to the model
    g.add_edge("refuse", END)
    return g.compile(checkpointer=checkpointer)
