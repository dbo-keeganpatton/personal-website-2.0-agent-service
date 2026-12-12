"""Embedding/hybrid retrieval eval. Opt-in (`uv run pytest -m eval`, inside `nix develop` on NixOS): downloads a ~130MB
model on first run and needs network, but makes no paid API calls."""

from pathlib import Path

import pytest

from site_agent.retrieval import BM25Retriever, EmbeddingRetriever, HybridRetriever, load_chunks
from site_agent.retrieval_eval import load_cases, score

ROOT = Path(__file__).parent.parent


@pytest.mark.eval
def test_hybrid_is_at_least_as_good_as_either_alone() -> None:
    chunks = load_chunks(ROOT / "knowledge")
    cases = load_cases(ROOT / "evals/retrieval_cases.json")
    bm25 = BM25Retriever(chunks)
    emb = EmbeddingRetriever(chunks, cache_dir=ROOT / ".cache/fastembed")
    hybrid = score(HybridRetriever([bm25, emb]), cases)
    assert hybrid.hit_at_k >= max(score(bm25, cases).hit_at_k, score(emb, cases).hit_at_k) - 0.05
    assert hybrid.hit_at_k >= 0.9
