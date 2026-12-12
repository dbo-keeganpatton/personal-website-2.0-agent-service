from pathlib import Path

from site_agent.retrieval import BM25Retriever, Chunk, HybridRetriever, load_chunks, tokenize
from site_agent.retrieval_eval import load_cases, score

ROOT = Path(__file__).parent.parent


def write(root: Path, rel: str, text: str) -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(text)


def test_chunking_splits_sections_and_keeps_title_context(tmp_path: Path) -> None:
    write(tmp_path, "projects/p.md", "# Proj\n\nIntro text.\n\n## Purpose\n\nWhy.\n\n## Usage\n\nHow.")
    write(tmp_path, "README.md", "ignored")
    chunks = load_chunks(tmp_path)
    assert [c.title for c in chunks] == ["Proj", "Proj > Purpose", "Proj > Usage"]
    assert all(c.kind == "projects" and c.source == "projects/p.md" for c in chunks)
    assert chunks[1].text.startswith("Proj > Purpose\n")  # heading prefix gives the chunk context


def test_chunking_respects_max_chars(tmp_path: Path) -> None:
    write(tmp_path, "posts/long.md", "# Long\n\n" + "\n\n".join(["word " * 50] * 10))
    chunks = load_chunks(tmp_path, max_chars=400)
    assert len(chunks) > 1 and all(len(c.text) <= 400 + len("Long\n") for c in chunks)


def test_tokenize_drops_stopwords_and_folds_plurals() -> None:
    assert tokenize("What are the Posts about Scala?") == ["post", "scala"]


def test_bm25_prefers_rare_matching_terms() -> None:
    chunks = [Chunk("a.md", "a", "A", "a spark pipeline"), Chunk("b.md", "b", "B", "a pipeline pipeline pipeline")]
    assert BM25Retriever(chunks).search("spark pipeline", 2)[0].source == "a.md"
    assert BM25Retriever(chunks).search("nothing relevant here", 2) == []


class Fixed:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        return self.chunks[:k]


def test_hybrid_rrf_rewards_agreement() -> None:
    a, b, c = (Chunk(f"{x}.md", x, x, x) for x in "abc")
    # a: rank 1 in one list only; b: rank 2 in both lists; c: last in one list
    hybrid = HybridRetriever([Fixed([a, b]), Fixed([c, b])])
    assert hybrid.search("q", 3)[0] == b


def test_bm25_meets_quality_floor_on_real_knowledge() -> None:
    """Regression guard: re-ingesting or changing chunking must not tank lexical retrieval. (Embeddings: -m eval.)"""
    retriever = BM25Retriever(load_chunks(ROOT / "knowledge"))
    s = score(retriever, load_cases(ROOT / "evals/retrieval_cases.json"))
    assert s.hit_at_k >= 0.8, f"BM25 hit@3 fell to {s.hit_at_k:.2f}; misses: {s.misses}"
