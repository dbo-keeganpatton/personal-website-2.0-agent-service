"""Agent tools. The docstring of each tool IS the prompt the model reads to decide when to call it."""

from langchain_core.tools import BaseTool, tool

from site_agent.knowledge import KnowledgeBase


def _wrap(text: str) -> str:
    """Mark tool output as data so the model can tell it apart from instructions (mitigation, not a guarantee)."""
    return f"<knowledge_data>\n{text}\n</knowledge_data>"


def build_tools(kb: KnowledgeBase) -> list[BaseTool]:
    @tool
    def search_posts(query: str) -> str:
        """Search Keegan's blog posts by keywords. Use for questions about what he has written or thinks about."""
        return _wrap(kb.search_posts(query))

    @tool
    def get_experience() -> str:
        """Get Keegan's professional experience and skills. Use for questions about jobs, roles, or technologies."""
        return _wrap(kb.experience())

    @tool
    def get_projects() -> str:
        """Get a description of Keegan's projects. Use for questions about what he has built."""
        return _wrap(kb.projects())

    @tool
    def get_contact_info() -> str:
        """Get how to contact Keegan. Use when someone wants to reach him or hire him."""
        return _wrap(kb.contact())

    return [search_posts, get_experience, get_projects, get_contact_info]
