"""Knowledge access: a tiny keyword-searchable store over `knowledge/`. Phase 3 replaces search with BM25/embeddings."""

import re
from dataclasses import dataclass
from pathlib import Path

MAX_TOOL_CHARS = 2500  # tool output goes back into the model's context, so it must be bounded (input cost)


def _clip(text: str) -> str:
    return text if len(text) <= MAX_TOOL_CHARS else text[:MAX_TOOL_CHARS] + "\n...[truncated]"


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


@dataclass(frozen=True)
class Doc:
    name: str
    text: str


class KnowledgeBase:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _read(self, name: str) -> str:
        path = self.root / name
        return _clip(path.read_text()) if path.is_file() else "(no information available)"

    def experience(self) -> str:
        return self._read("experience.md")

    def projects(self) -> str:
        return self._read("projects.md")

    def contact(self) -> str:
        return self._read("contact.md")

    def posts(self) -> list[Doc]:
        return [Doc(f.stem, f.read_text()) for f in sorted((self.root / "posts").glob("*.md"))]

    def search_posts(self, query: str, limit: int = 3) -> str:
        q = _tokens(query)
        scored = sorted(((len(q & _tokens(d.text)), d) for d in self.posts()), key=lambda s: -s[0])
        hits = [d for score, d in scored[:limit] if score > 0]
        if not hits:
            return "No matching posts."
        return _clip("\n\n".join(f"[post: {d.name}]\n{d.text}" for d in hits))
