"""Retrieval (the "R" in RAG): split knowledge docs into chunks and find the ones relevant to a query.

Two interchangeable retrievers behind one Protocol so evals can compare them:
  - BM25Retriever:       lexical (word overlap, weighted by rarity). Free, instant, no model.
  - EmbeddingRetriever:  semantic (vectors from a small local model). Handles synonyms, costs a model download + CPU.
"""

import logging
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

# Words that carry no signal for lexical matching.
STOPWORDS = frozenset(
    "a an and are as at be but by do does for from has have he her him his how i if in into is it its me my of on or "
    "she so that the their them they this to was we what when where which who why will with you your about tell "
    "can".split()
)


@dataclass(frozen=True)
class Chunk:
    source: str  # path relative to the knowledge root, e.g. "projects/goquery.md"
    kind: str  # first path component: "projects", "posts", "experience", or the file stem for top-level docs
    title: str
    text: str


def load_chunks(root: Path, max_chars: int = 1200) -> list[Chunk]:
    """Split every markdown doc into chunks of at most ~max_chars, each carrying its document title as context.

    Why chunk: one score per whole document blurs topics together and wastes context window on irrelevant text.
    Why prefix the title: a section called "Purpose" means nothing alone, but "Dark Oura > Purpose" does.
    """
    chunks: list[Chunk] = []
    for path in sorted(root.rglob("*.md")):
        rel = path.relative_to(root)
        if rel.name.lower() == "readme.md":
            continue
        raw = path.read_text(encoding="utf-8")
        title_m = re.match(r"#\s+(.+)", raw)
        title = title_m.group(1).strip() if title_m else rel.stem
        kind = rel.parts[0] if len(rel.parts) > 1 else rel.stem
        body = raw[title_m.end() :] if title_m else raw
        sections = re.split(r"\n(?=## )", body)
        for section in sections:
            section = section.strip()
            if not section:
                continue
            heading = ""
            if section.startswith("## "):
                first, _, section = section.partition("\n")  # the heading moves into the label, not the text
                heading = first.removeprefix("## ").strip()
                section = section.strip()
                if not section:
                    continue
            label = f"{title} > {heading}" if heading else title
            for piece in _pack(section, max_chars):
                chunks.append(Chunk(str(rel), kind, label, f"{label}\n{piece}"))
    return chunks


def _pack(text: str, max_chars: int) -> list[str]:
    """Greedily pack paragraphs into pieces <= max_chars (a single oversized paragraph is hard-split)."""
    pieces: list[str] = []
    current = ""
    for para in re.split(r"\n{2,}", text):
        while len(para) > max_chars:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(para[:max_chars])
            para = para[max_chars:]
        if current and len(current) + len(para) + 2 > max_chars:
            pieces.append(current)
            current = ""
        current = f"{current}\n\n{para}" if current else para
    if current:
        pieces.append(current)
    return pieces


class Retriever(Protocol):
    def search(self, query: str, k: int = 4) -> list[Chunk]: ...


def tokenize(text: str) -> list[str]:
    out = []
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if tok in STOPWORDS:
            continue
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]  # crude plural folding: "posts" -> "post"
        out.append(tok)
    return out


class BM25Retriever:
    """Okapi BM25: score = sum over query words of IDF(word) * saturating term-frequency, normalised by chunk length."""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        self.tf = [Counter(tokenize(c.text)) for c in self.chunks]
        self.lengths = [sum(tf.values()) for tf in self.tf]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter[str] = Counter(w for tf in self.tf for w in tf)
        n = len(self.chunks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        q = set(tokenize(query))
        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self.tf):
            score = 0.0
            for w in q & tf.keys():
                freq = tf[w]
                norm = freq + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                score += self.idf[w] * freq * (self.k1 + 1) / norm
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda s: -s[0])
        return [self.chunks[i] for _, i in scored[:k]]


EMBED_BATCH_SIZE = 4


class EmbeddingRetriever:
    """Semantic search: embed every chunk once, embed the query, return the nearest chunks by cosine similarity.

    Uses LangChain's `InMemoryVectorStore` (brute-force cosine over a numpy array). For ~100 chunks a vector database
    (Chroma/FAISS) would only add moving parts; the `Embeddings` interface means swapping one in later is a few lines.
    """

    MODEL = "BAAI/bge-small-en-v1.5"  # ~130MB, 384 dims, MIT licence, runs on CPU

    def __init__(self, chunks: Sequence[Chunk], cache_dir: Path | None = None) -> None:
        from fastembed import TextEmbedding  # imported lazily: loads native libs and is only needed for this retriever
        from langchain_core.documents import Document
        from langchain_core.embeddings import Embeddings
        from langchain_core.vectorstores import InMemoryVectorStore

        model = TextEmbedding(self.MODEL, cache_dir=str(cache_dir) if cache_dir else None)

        class _FastEmbed(Embeddings):
            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                # Small batches: the default (256) pads every chunk and spiked memory by ~400 MB for 53 chunks.
                return [v.tolist() for v in model.embed(texts, batch_size=EMBED_BATCH_SIZE)]

            def embed_query(self, text: str) -> list[float]:
                return next(iter(model.query_embed(text))).tolist()  # bge expects a query-specific instruction prefix

        self.chunks = list(chunks)
        self.store = InMemoryVectorStore(_FastEmbed())
        self.store.add_documents([Document(c.text, id=str(i)) for i, c in enumerate(self.chunks)])

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        return [self.chunks[int(d.id)] for d in self.store.similarity_search(query, k=k) if d.id is not None]


class HybridRetriever:
    """Reciprocal Rank Fusion: score(chunk) = sum over retrievers of 1 / (60 + rank). Uses only ranks, so the two
    retrievers' incompatible score scales (BM25 vs cosine) never need normalising. Chunks both retrievers like win."""

    def __init__(self, retrievers: Sequence[Retriever], rrf_k: int = 60, depth: int = 10) -> None:
        self.retrievers, self.rrf_k, self.depth = list(retrievers), rrf_k, depth

    def search(self, query: str, k: int = 4) -> list[Chunk]:
        scores: dict[Chunk, float] = {}
        for r in self.retrievers:
            for rank, chunk in enumerate(r.search(query, self.depth), start=1):
                scores[chunk] = scores.get(chunk, 0.0) + 1 / (self.rrf_k + rank)
        return sorted(scores, key=lambda c: -scores[c])[:k]


log = logging.getLogger(__name__)


def build_retriever(kind: str, root: Path, max_chunk_chars: int = 1200) -> Retriever:
    chunks = load_chunks(root, max_chunk_chars)
    if kind == "bm25":
        return BM25Retriever(chunks)
    if kind not in ("embeddings", "hybrid"):
        raise ValueError(f"unknown retriever {kind!r} (expected 'bm25', 'embeddings' or 'hybrid')")
    try:
        emb = EmbeddingRetriever(chunks, cache_dir=Path(".cache/fastembed"))
    except (ImportError, OSError) as e:  # e.g. NixOS outside `nix develop`: no libstdc++ for onnxruntime
        log.warning("embeddings unavailable (%s); falling back to BM25", e)
        return BM25Retriever(chunks)
    return emb if kind == "embeddings" else HybridRetriever([BM25Retriever(chunks), emb])
