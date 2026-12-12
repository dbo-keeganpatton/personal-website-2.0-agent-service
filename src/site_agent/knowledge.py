"""Knowledge access for the agent's tools: whole-document lookups plus retrieval-backed search over `knowledge/`."""

from pathlib import Path

from site_agent.retrieval import Retriever

NOT_FOUND = "(no information available)"


class KnowledgeBase:
    def __init__(self, root: Path, retriever: Retriever, max_chars: int = 2500) -> None:
        """max_chars bounds every tool result: it re-enters the model's context on each loop (input cost)."""
        self.root = root
        self.retriever = retriever
        self.max_chars = max_chars

    def _clip(self, text: str) -> str:
        return text if len(text) <= self.max_chars else text[: self.max_chars] + "\n...[truncated]"

    def _docs(self, subdir: str, summary_only: bool = False) -> str:
        files = sorted((self.root / subdir).glob("*.md"))
        texts = [f.read_text().split("\n## ", 1)[0] if summary_only else f.read_text() for f in files]
        return self._clip("\n\n".join(t.strip() for t in texts)) if texts else NOT_FOUND

    def _file(self, name: str) -> str:
        path = self.root / name
        return self._clip(path.read_text()) if path.is_file() else NOT_FOUND

    def about(self) -> str:
        return self._file("about.md")

    def contact(self) -> str:
        return self._file("contact.md")

    def experience(self) -> str:
        return self._docs("experience")

    def projects(self) -> str:
        """One summary per project (everything before its first `##` section). Details come from `search`."""
        return self._docs("projects", summary_only=True)

    def search(self, query: str, k: int = 4) -> str:
        chunks = self.retriever.search(query, k)
        if not chunks:
            return "No matching content."
        return self._clip("\n\n".join(f"[{c.kind}: {c.source}]\n{c.text}" for c in chunks))
