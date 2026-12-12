"""Phase 2: the agent as a LangGraph.

        START -> guard --allow--> agent <--> tools
                   |                |
                   |             (no tool call)
                   |                v
                   +--refuse--> refuse -> END (agent also -> END)

State is a dict that flows through nodes; each node returns a PARTIAL update that is merged in.
`messages` uses a reducer (add_messages) so updates append instead of overwrite.
"""

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from site_agent.pipeline import REFUSAL
from site_agent.prompts import AGENT_SYSTEM_PROMPT

OVER_CONTEXT_MESSAGE = "Sorry, I couldn't work that out. Please try a simpler question or use the contact form."


class AgentState(MessagesState):
    allowed: bool
    reason: str


def build_graph(
    guard: Runnable, llm: BaseChatModel, tools: list[BaseTool], max_context_chars: int = 30000
) -> CompiledStateGraph:
    llm_with_tools = llm.bind_tools(tools)  # advertises tool schemas to the model

    def guard_node(state: AgentState) -> dict:
        question = str(state["messages"][-1].content)
        verdict = guard.invoke({"question": question})
        allowed = verdict is not None and verdict.decision == "allow"  # anything unclear = refuse
        return {"allowed": allowed, "reason": verdict.reason if verdict else "no verdict"}

    def route_after_guard(state: AgentState) -> Literal["agent", "refuse"]:
        return "agent" if state["allowed"] else "refuse"

    def refuse_node(state: AgentState) -> dict:
        return {"messages": [AIMessage(REFUSAL)]}

    def agent_node(state: AgentState) -> dict:
        # Every loop iteration resends the whole history, so cap its size BEFORE paying for another call.
        if sum(len(str(m.content)) for m in state["messages"]) > max_context_chars:
            return {"messages": [AIMessage(OVER_CONTEXT_MESSAGE)]}
        reply = llm_with_tools.invoke([SystemMessage(AGENT_SYSTEM_PROMPT), *state["messages"]])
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
    return g.compile()
