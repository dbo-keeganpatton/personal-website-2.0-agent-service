from pathlib import Path

import pytest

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
    assert chunks[1].text == "Proj > Purpose\nWhy."  # heading becomes the label, not duplicated in the text


def test_empty_sections_produce_no_chunks(tmp_path: Path) -> None:
    write(tmp_path, "posts/p.md", "# T\n\nBody\n\n## Empty\n")
    assert [c.title for c in load_chunks(tmp_path)] == ["T"]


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


def test_every_expected_path_in_the_eval_set_exists() -> None:
    """A typo in `expect` would silently make a case unwinnable and quietly drag scores down."""
    sources = {c.source for c in load_chunks(ROOT / "knowledge")}
    for case in load_cases(ROOT / "evals/retrieval_cases.json"):
        for e in case["expect"]:
            assert any(s == e or (e.endswith("/") and s.startswith(e)) for s in sources), (case["q"], e)


def test_build_retriever_falls_back_to_bm25_when_native_libs_are_missing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import site_agent.retrieval as r

    def broken(*_: object, **__: object) -> None:
        raise OSError("libstdc++.so.6: cannot open shared object file")

    monkeypatch.setattr(r, "EmbeddingRetriever", broken)
    with caplog.at_level("WARNING"):
        retriever = r.build_retriever("hybrid", ROOT / "knowledge")
    assert isinstance(retriever, r.BM25Retriever) and "falling back to BM25" in caplog.text
    with pytest.raises(ValueError, match="unknown retriever"):
        r.build_retriever("nope", ROOT / "knowledge")
