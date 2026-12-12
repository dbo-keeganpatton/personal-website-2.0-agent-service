"""Agent tools. The docstring of each tool IS the prompt the model reads to decide when to call it."""

from langchain_core.tools import BaseTool, tool

from site_agent.knowledge import KnowledgeBase


def build_tools(kb: KnowledgeBase) -> list[BaseTool]:
    @tool
    def search_posts(query: str) -> str:
        """Search Keegan's blog posts by keywords. Use for questions about what he has written or thinks about a topic."""
        return kb.search_posts(query)

    @tool
    def get_experience() -> str:
        """Get Keegan's professional experience and skills. Use for questions about jobs, roles, or technologies."""
        return kb.experience()

    @tool
    def get_projects() -> str:
        """Get a description of Keegan's projects. Use for questions about what he has built."""
        return kb.projects()

    @tool
    def get_contact_info() -> str:
        """Get how to contact Keegan. Use when someone wants to reach him or hire him."""
        return kb.contact()

    return [search_posts, get_experience, get_projects, get_contact_info]
