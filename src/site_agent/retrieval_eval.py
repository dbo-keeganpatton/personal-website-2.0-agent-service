"""Score retrievers against `evals/retrieval_cases.json`. No LLM involved, so it is free and deterministic.

    uv run python -m site_agent.retrieval_eval            # BM25 vs embeddings (downloads a ~130MB model on first run)

Metrics: hit@k = fraction of questions with a correct chunk in the top k; MRR = mean of 1/rank of the first hit.
An `expect` entry ending in "/" matches any source under that directory.
"""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from site_agent.retrieval import (
    BM25Retriever,
    EmbeddingRetriever,
    HybridRetriever,
    Retriever,
    load_chunks,
)

CASES_PATH = Path("evals/retrieval_cases.json")


@dataclass(frozen=True)
class Score:
    hit_at_k: float
    mrr: float
    misses: list[str]


def load_cases(path: Path = CASES_PATH) -> list[dict]:  # type: ignore[type-arg]
    return json.loads(path.read_text())


def _matches(source: str, expect: list[str]) -> bool:
    return any(source == e or (e.endswith("/") and source.startswith(e)) for e in expect)


def score(retriever: Retriever, cases: list[dict], k: int = 3, only: str | None = None) -> Score:  # type: ignore[type-arg]
    selected = [c for c in cases if only is None or c["type"] == only]
    hits, rr, misses = 0, 0.0, []
    for case in selected:
        sources = [c.source for c in retriever.search(case["q"], k)]
        rank = next((i + 1 for i, s in enumerate(sources) if _matches(s, case["expect"])), None)
        if rank:
            hits += 1
            rr += 1 / rank
        else:
            misses.append(case["q"])
    n = max(len(selected), 1)
    return Score(hits / n, rr / n, misses)


def main() -> None:
    cases = load_cases()
    by_type: dict[str, int] = defaultdict(int)
    for c in cases:
        by_type[c["type"]] += 1
    print(f"{len(cases)} cases: {dict(by_type)}\n")
    chunks = load_chunks(Path("knowledge"))
    bm25, emb = BM25Retriever(chunks), EmbeddingRetriever(chunks, cache_dir=Path(".cache/fastembed"))
    for kind, r in (("bm25", bm25), ("embeddings", emb), ("hybrid", HybridRetriever([bm25, emb]))):
        for only in (None, "lexical", "paraphrase"):
            s = score(r, cases, only=only)
            print(f"{kind:10s} {only or 'all':10s} hit@3={s.hit_at_k:.2f} mrr={s.mrr:.2f}")
            if only is None:
                for q in s.misses:
                    print(f"             MISS: {q}")


if __name__ == "__main__":
    main()
