# RAG Pro - Advanced Retrieval-Augmented Generation

A compact RAG toolkit: heading-aware chunking, **hybrid retrieval** (BM25 + LSA vectors with Reciprocal Rank Fusion),
**cited answers**, a **grounding check**, **abstention** on out-of-scope questions, **incremental indexing**, a
guarded FastAPI service, CLI and Docker. Retrieval quality is measured on a public benchmark and gated in CI.

Runs fully **offline** (no model downloads, no API key). Swap in sentence-transformers, a cross-encoder
reranker and an Anthropic LLM via optional extras.

## Architecture

```mermaid
flowchart LR
    subgraph Indexing
        A[Loaders: md / txt / pdf] --> B[Heading-aware chunker + overlap]
        B --> C[Embedder: LSA or SentenceTransformer]
        B --> D[BM25 inverted index]
        C --> E[(Dense matrix)]
    end
    subgraph Query
        Q[Question] --> X[Optional multi-query]
        X --> R1[Dense search]
        X --> R2[BM25 search]
        R1 --> F[RRF fusion + optional MMR]
        R2 --> F
        F --> RR[Optional reranker]
        RR --> T{Best coverage >= threshold?}
        T -- no --> AB[Abstain]
        T -- yes --> G[Generator with numbered context]
        G --> GR[Grounding check]
        GR --> ANS[Answer + citations + confidence]
    end
    E --> R1
    D --> R2
```

| Component | File | Notes |
|---|---|---|
| Chunking | `rag_pro/chunking.py` | sentence packing, overlap, section heading prepended as context |
| Embeddings | `rag_pro/embeddings.py` | offline LSA (TF-IDF + SVD) or `sentence-transformers` |
| Lexical search | `rag_pro/bm25.py` | Okapi BM25 with inverted index |
| Fusion / diversity | `rag_pro/retrieval.py` | weighted RRF across retrievers *and* query variants, MMR, metadata filters |
| Reranking | `rag_pro/rerank.py` | optional: lexical reranker (offline) or cross-encoder |
| Query expansion | `rag_pro/query.py` | keyword variant offline; LLM paraphrases when an LLM is configured |
| Generation | `rag_pro/generation.py` | extractive (offline) or LLM with citation + anti-injection prompt |
| Grounding | `rag_pro/grounding.py` | per-sentence support score, invalid-citation detection |
| Index | `rag_pro/index.py` | incremental updates, atomic swap, pickle-free storage |
| Pipeline | `rag_pro/pipeline.py` | ingest, remove, retrieve, query, per-stage timings |
| Service | `rag_pro/api.py` | `/health`, `/query`, `/ingest`, `DELETE /documents/{id}`; API key and rate limit |

## Quick start

```bash
git clone https://github.com/ChrishA-tech/rag-pro && cd rag-pro
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # extras: [pdf] [llm] [st]

rag-pro ingest data/sample_docs --index .index
rag-pro query "What constant is typical for reciprocal rank fusion?" --index .index
rag-pro query "What is the capital of France?" --index .index     # abstains
rag-pro serve --index .index        # http://127.0.0.1:8000/docs
```

```python
from rag_pro import RAGPipeline

pipe = RAGPipeline()
pipe.ingest_paths(["data/sample_docs"])
a = pipe.query("How do I enforce per-user document permissions?")
print(a.answer, a.confidence, a.grounded, [c.doc_id for c in a.citations])
```

API example:

```bash
curl -X POST localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "What does MRR measure?", "k": 3, "mode": "hybrid"}'
```

Docker: `docker build -t rag-pro . && docker run -p 8000:8000 rag-pro`

### Use a real LLM / better embeddings

```bash
pip install -e ".[llm,st]"
export ANTHROPIC_API_KEY=... RAG_GENERATOR=anthropic RAG_EMBEDDER=sentence-transformers
```

Answers are then generated from numbered passages with a "cite or say I don't know" prompt that treats context as untrusted.
Plug in `CrossEncoderReranker` via `RAGPipeline(reranker=...)`.

## Evaluation

### Public benchmark: Cranfield
`make benchmark` downloads the Cranfield collection (1,400 aerodynamics abstracts with human relevance
judgements), checks its hash and scores each setup. Settings were chosen on the odd-numbered queries. These are
the 112 even-numbered ones, over 1,398 documents and 3,138 chunks:

| Configuration | Recall@10 | MRR@10 | nDCG@10 | nDCG difference from default (95% interval) | ms/query |
|---|---|---|---|---|---|
| BM25 | 0.373 | 0.545 | 0.371 | -0.056 to -0.006 | 0.2 |
| Dense (LSA) | 0.423 | 0.525 | 0.394 | -0.027 to +0.010 | 0.5 |
| Hybrid (default) | 0.420 | 0.554 | 0.403 | - | 0.7 |
| Hybrid + multi-query | 0.415 | 0.552 | 0.398 | -0.010 to -0.001 | 1.3 |
| Hybrid + lexical rerank | 0.393 | 0.548 | 0.381 | -0.043 to -0.002 | 4.8 |

**What this changed.** Version 0.1 reranked and expanded every query by default. On this benchmark the lexical
reranker lowers nDCG@10 and multi-query adds time without helping, so both are now off by default. Hybrid search
beats BM25; its lead over dense search alone is not statistically clear.

**Indexing.** Adding 10 documents to the full index took 0.16 s against 4.93 s for a full build. Only the
21 new chunks were embedded. Times are from one 2-core machine.

CI fails if the default setup drops below nDCG@10 of 0.39.

### Refusing near-miss questions
"How do I bake reciprocal bread?" shares a word with the documents but is not answered by them. Up to 28 December 2026
the pipeline answered it, with a citation. It now weighs the words of a question by rarity and refuses when the top
three passages together cover too little. `python -m evaluation.refusals` on hand-written questions:

| Held-out questions | Old rule | New rule |
|---|---|---|
| Sounds on topic, not covered: refused | 0 of 15 | **12 of 15** |
| Covered by the documents: answered | 15 of 15 | 13 of 15 |

The rule was chosen on separate development questions. An earlier version was also scored on the held-out set
(13 refused, 13 answered) before being replaced on development evidence. **It is not free:** it refuses 3 of the 18
answerable smoke-test questions below, and 35 of the 112 Cranfield test queries, which are long and loosely worded.
Lower `min_evidence` if a missed answer costs you more than a wrong one. The [questions](evaluation/refusals.json) and
the rule have one author.

### Smoke test: bundled documents
`make eval` runs 21 questions over 8 bundled documents (16 chunks).
18 questions can be answered from them and 3 cannot.

### Retrieval ablation (document-level)

| Configuration | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 | ms/query |
|---|---|---|---|---|---|---|
| BM25 only | 0.86 | 0.94 | 0.94 | 0.92 | 0.92 | 0.1 |
| Dense (LSA) only | 0.81 | 0.94 | 0.94 | 0.89 | 0.90 | 0.1 |
| Hybrid (RRF) | 0.81 | 0.94 | 0.94 | 0.89 | 0.90 | 0.2 |
| Hybrid + rerank | 0.81 | 0.94 | 0.94 | 0.89 | 0.90 | 0.8 |
| Hybrid + rerank + multi-query | 0.81 | 0.94 | 0.94 | 0.89 | 0.90 | 0.9 |

### End-to-end (full pipeline, extractive generator)

| Metric | Value |
|---|---|
| Answered when answerable | 0.83 |
| Abstained when unanswerable | 1.00 |
| Answer keyword recall | 0.69 |
| Grounded answers | 0.83 |
| Answers with valid citations | 0.83 |

**This is a smoke test, not a benchmark.** The corpus is tiny and its questions were written by the same author as
the documents, so every strategy scores well. "Keyword recall" is a crude proxy for answer correctness.

## Design notes

- **RRF over raw scores:** BM25 and cosine scores are not comparable; ranks are.
- **Heading as context:** prepending section headings to chunks at index time improves retrieval of short chunks.
- **Abstention signal:** rarity-weighted coverage of the question by the top three chunks (not the relative fused score, which is always 1.0 for the top hit).
- **Grounding check is a proxy:** lexical overlap catches fabricated content but not subtle contradictions; add NLI or an LLM judge for high stakes.
- **Security:** retrieved text is untrusted (indirect prompt injection). Pair with an input/output guard such as a LangGraph guardrail pipeline.
- **Updates:** each update builds a new index and swaps it in, so running queries never see half an update. LSA
  vectors depend on the corpus, so the embedder is refitted once the index grows or shrinks by more than 20%.
- **Storage:** indexes are JSON and plain numpy arrays, written to a temporary folder and swapped in. No pickle, so
  loading one cannot run code. Indexes from version 0.1 must be built again.

## API access

| Setting | Effect |
|---|---|
| `RAG_API_KEY` unset | `/query` is open; `/ingest` and `DELETE /documents/{id}` return 403 |
| `RAG_API_KEY` set | every route except `/health` needs the `X-API-Key` header |
| `RAG_RATE_LIMIT` | requests per minute per client address (default 60), then 429 with `Retry-After` |

Changes made over the API stay in memory; use `rag-pro ingest` to update the index on disk.

## Limitations

- Cranfield is small and covers one subject, so test on your own documents before relying on these settings.
- "Dense" here means LSA (TF-IDF with SVD), not a neural embedding. The neural embedder and cross-encoder are supported but have not been benchmarked.
- Search compares against every chunk. That is fast at this size; an approximate index only pays off far above it.
- The rate limit is per process and per address. Behind a proxy or several workers, enforce it at the gateway.
- Grounding is checked by word overlap, which misses subtle contradictions.

## Layout

```
rag_pro/       library (pipeline, retrieval, generation, grounding, api, cli)
data/          sample_docs/ (8 markdown files)
evaluation/    cranfield.py (benchmark)  run_eval.py (smoke test)  metrics.py
tests/         44 tests
Dockerfile  Makefile  pyproject.toml  .github/workflows/ci.yml
```

MIT licensed.
