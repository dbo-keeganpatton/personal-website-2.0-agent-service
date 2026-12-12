"""Agent tools. The docstring of each tool IS the prompt the model reads to decide when to call it."""

import re

from langchain_core.tools import BaseTool, tool

from site_agent.knowledge import KnowledgeBase


def _wrap(text: str) -> str:
    """Mark tool output as data so the model can tell it apart from instructions (mitigation, not a guarantee)."""
    safe = re.sub(r"</?\s*knowledge_data\s*>", "[tag removed]", text, flags=re.I)  # content must not close our tag
    return f"<knowledge_data>\n{safe}\n</knowledge_data>"


def build_tools(kb: KnowledgeBase) -> list[BaseTool]:
    @tool
    def search_knowledge(query: str) -> str:
        """Search everything Keegan has published (blog posts, project write-ups, jobs) for a topic. Use for specific
        questions: what he wrote about X, how a project works, whether he has used a technology."""
        return _wrap(kb.search(query))

    @tool
    def get_about() -> str:
        """Get Keegan's short bio: who he is, what he does and what he likes outside work."""
        return _wrap(kb.about())

    @tool
    def get_experience() -> str:
        """Get Keegan's full work history with roles, dates and technologies. Use for career questions."""
        return _wrap(kb.experience())

    @tool
    def get_projects() -> str:
        """List Keegan's projects with a short summary of each. Use for what he built; search_knowledge for details."""
        return _wrap(kb.projects())

    @tool
    def get_contact_info() -> str:
        """Get how to contact Keegan. Use when someone wants to reach him or hire him."""
        return _wrap(kb.contact())

    return [search_knowledge, get_about, get_experience, get_projects, get_contact_info]
