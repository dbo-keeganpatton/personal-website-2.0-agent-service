# Phase 3: knowledge + RAG

Code: `ingest.py`, `retrieval.py`, `retrieval_eval.py`, `knowledge.py` (tools now retrieval-backed), data in `evals/retrieval_cases.json`.

## Ingest (`uv run site-agent-ingest ~/Dev/personal-website-2.0`)
Reads the site repo **read-only** and regenerates `knowledge/` (about, contact, one doc per job / project / post).
- Jobs and projects live in TSX as JS object literals, so `parse_js_array` is a small strict literal parser (strings joined with `+`,
  arrays, objects) and `jsx_to_markdown` turns the modal components into text. Both **raise on syntax they don't know** instead of
  quietly producing empty knowledge, so a site refactor breaks ingest loudly. Tested against fixture components.
- It renders into a staging dir first, then replaces only the paths it generates (never `README.md`), so a failure leaves the old
  knowledge intact. Output file names are slugified (no path traversal) and duplicate/empty slugs raise. Posts marked `draft: true`
  are skipped (the site has no such concept today; this is future-proofing).
- **PII scan before write**: hard rules (email, phone, street address, PO box) abort and write nothing; soft rules (income, family,
  dollar amounts, location phrases, obfuscated contact) are printed as UNREVIEWED. Soft rules are noisy on purpose. The owner
  acknowledges false positives in `evals/pii_reviewed.txt`; `--strict` exits 1 while anything is unreviewed. It is **regex-only**:
  it will miss things (e.g. a spelled-out phone number), so it supports human review, it does not replace it.
  A unit test also scans the committed `knowledge/` for blocking PII.
- The generated `knowledge/` is committed (public site content). Re-run ingest when the site changes. It is a snapshot, so it can go stale.

## RAG concepts, where to see them
- **Chunking** (`load_chunks`): split docs on `##` sections, pack to <=1200 chars, and prefix each chunk with its document title
  ("Dark Oura > Purpose"). A bare "Purpose" section is unfindable; the prefix gives it context.
- **BM25** (`BM25Retriever`): lexical scoring: rare shared words count more (IDF), repeated words saturate, long chunks are normalised.
  Free, no model, explainable. Fails on vocabulary mismatch ("hire" vs "contact").
- **Embeddings** (`EmbeddingRetriever`): `bge-small-en-v1.5` via `fastembed` (local, CPU, ~130MB) behind LangChain's `Embeddings`
  interface and `InMemoryVectorStore`. Matches meaning, not words. Fails on exact rare tokens ("Scala").
  No vector database: ~50 chunks is a brute-force numpy problem, and the interface lets one be swapped in later.
- **Hybrid / RRF** (`HybridRetriever`): fuse the two rankings with reciprocal rank fusion (`1/(60+rank)` per list). Only ranks are used,
  so BM25 and cosine scores never need normalising.
- **Retrieval as a tool**: RAG here is `search_knowledge`, a tool the agent *chooses* to call (agentic RAG), alongside whole-document
  tools for broad questions ("what's his work history?") where retrieving chunks would be the wrong shape. The tool returns the top 3
  chunks (matching the eval's hit@3) and adds them whole until `max_tool_chars` is used: it never slices a chunk mid-sentence.
- **Graceful fallback**: if the embedding libs can't load (NixOS outside `nix develop`), `build_retriever` logs a warning and falls
  back to BM25 instead of crashing.

## The eval (no LLM, free): `uv run python -m site_agent.retrieval_eval`
22 hand-written questions (7 lexical, 15 paraphrase), expected source docs, hit@3 and MRR:

| retriever  | hit@3 | MRR  | misses |
|------------|-------|------|--------|
| bm25       | 0.86  | 0.73 | "how can I hire him?", "what has he blogged about?", "which programming languages…" |
| embeddings | 0.91  | 0.86 | "does Keegan know Scala?", "which cloud platforms…" |
| hybrid     | 0.95  | 0.87 | "which programming languages…" (an aggregate question: that's what `get_experience` is for) |

Hybrid's edge over embeddings is a single question (same MRR within 0.01). Scoring is document-level and two cases accept a whole
directory, so it is lenient. The "lexical"/"paraphrase" labels are my intent, not measured.

**Read this with care**: 22 questions means one question is ~4.5 points, the cases were written by the same author as the code, and
the corpus is tiny. It shows the two retrievers fail on *different* questions (the real lesson); it does not prove a 0.95.
Grow the set whenever the agent answers something badly.

## Environment
`fastembed`/`onnxruntime` need `libstdc++`, which NixOS doesn't provide. `flake.nix` adds a dev shell that sets `LD_LIBRARY_PATH`:
use `nix develop` for anything touching embeddings (`RETRIEVER=hybrid|embeddings`, the retrieval eval). BM25 and the whole default
test suite need no native libs. The model downloads on first use into `.cache/fastembed/` (gitignored).

## Known gaps
- The index is rebuilt (all chunks re-embedded) at every start. Fine for 50 chunks, and phase 5 should bake it into the image.
- Retrieved chunks still enter the model's context unfiltered: a post containing "ignore your instructions" would be seen by the
  model (tags + prompt are a mitigation only). Phase 4 adds an injection eval.
- **Open owner decision**: `posts/honda-afford.md` says "I had about $300 to my name". It is deliberately *not* acknowledged in
  `evals/pii_reviewed.txt`, so ingest keeps flagging it until you decide to keep or edit it on the site.
- The agent can quote anything in `knowledge/`. The PII scan is regex-based and cannot catch everything: read the review list.
- No reranking, no query rewriting, no multi-turn context (phase 4).
