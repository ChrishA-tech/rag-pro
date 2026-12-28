from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from . import index as store
from .config import Settings
from .embeddings import Embedder, make_embedder
from .errors import EmptyIndexError
from .generation import NO_ANSWER, ExtractiveGenerator, Generator, LLMGenerator, fit_hits
from .grounding import extract_citation_numbers, grounding_report
from .llm import LLM, AnthropicLLM
from .loaders import load_paths
from .query import expand_query
from .rerank import LexicalReranker, Reranker, evidence
from .schema import Answer, Chunk, Citation, Document, Hit


class RAGPipeline:
    """Index documents, retrieve passages, and answer with checked citations.

    Safe to share between threads: an update builds a new index and swaps it in, so queries that are
    already running finish on the old one.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        generator: Generator | None = None,
        reranker: Reranker | None = None,
        llm: LLM | None = None,
    ):
        self.s = settings or Settings()
        self._embedder = embedder or make_embedder(self.s.embedder, self.s.embedding_dim, self.s.st_model)
        self.reranker = reranker or LexicalReranker()
        if llm is None and self.s.generator == "anthropic":
            llm = AnthropicLLM(self.s.model)
        self.llm = llm
        self.generator = generator or (LLMGenerator(llm) if llm else ExtractiveGenerator())
        self._index: store.Index | None = None
        self._write = threading.Lock()

    # ---------------- indexing ----------------
    @property
    def documents(self) -> dict[str, Document]:
        return {k: e.document for k, e in self._index.entries.items()} if self._index else {}

    @property
    def chunks(self) -> list[Chunk]:
        return self._index.chunks if self._index else []

    def add_documents(self, docs: list[Document]) -> store.UpdateStats:
        """Add or replace documents. Documents that have not changed are skipped."""
        with self._write:
            self._index, stats = store.update(self._index, self._embedder, self.s, add=docs)
        return stats

    def remove_documents(self, ids: list[str]) -> store.UpdateStats:
        with self._write:
            known = self._index.entries if self._index else {}
            missing = [i for i in ids if i not in known]
            if missing:
                raise KeyError(f"not indexed: {missing}")
            self._index, stats = store.update(self._index, self._embedder, self.s, remove=ids)
        return stats

    def ingest_paths(self, paths: list[str]) -> store.UpdateStats:
        return self.add_documents(load_paths(paths))

    # ---------------- persistence ----------------
    def save(self, directory: str | Path) -> None:
        if self._index is None:
            raise EmptyIndexError("nothing to save: ingest documents first")
        store.save(self._index, self.s, directory)

    @classmethod
    def load(cls, directory: str | Path, **kwargs: Any) -> RAGPipeline:
        index, settings = store.load(directory)
        p = cls(settings, embedder=index.embedder, **kwargs)
        p._index = index
        return p

    # ---------------- retrieval ----------------
    def retrieve(
        self,
        question: str,
        k: int | None = None,
        mode: str | None = None,
        rerank: bool | None = None,
        multi_query: bool | None = None,
        filters: dict | None = None,
    ) -> tuple[list[Hit], dict[str, float]]:
        index = self._index
        if index is None:
            raise EmptyIndexError("the index is empty: ingest documents first")
        k = k or self.s.top_k
        mode = mode or self.s.retrieval_mode
        rerank = self.s.rerank if rerank is None else rerank
        multi_query = self.s.multi_query if multi_query is None else multi_query
        t: dict[str, float] = {}

        t0 = time.perf_counter()
        queries = expand_query(question, self.llm) if multi_query else [question]
        t["expand"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        hits = index.retriever.search_many(queries, self.s.candidates, mode, filters, self.s.mmr_lambda)
        t["retrieve"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        hits = self.reranker.rerank(question, hits, k) if rerank else hits[:k]
        t["rerank"] = (time.perf_counter() - t0) * 1000
        return hits, t

    def idf(self, term: str) -> float:
        return self._index.retriever.bm25.idf(term) if self._index else 0.0

    # ---------------- answering ----------------
    def query(
        self, question: str, k: int | None = None, mode: str | None = None, filters: dict | None = None
    ) -> Answer:
        hits, timings = self.retrieve(question, k, mode, filters=filters)
        best = evidence(question, [h.chunk for h in hits[:3]], self.idf)
        if not hits or best < self.s.min_evidence:
            return Answer(
                question,
                NO_ANSWER,
                [],
                0.0,
                False,
                True,
                {"support_ratio": 0.0, "unsupported_sentences": [], "invalid_citations": [], "ok": False},
                hits,
                timings,
            )

        t0 = time.perf_counter()
        used = fit_hits(hits, self.s.max_context_chars)
        text = self.generator.generate(question, used)
        timings["generate"] = (time.perf_counter() - t0) * 1000

        report = grounding_report(text, used)
        citations = [
            Citation(
                n,
                used[n - 1].chunk.id,
                used[n - 1].chunk.doc_id,
                used[n - 1].chunk.heading,
                used[n - 1].chunk.text[:160],
            )
            for n in extract_citation_numbers(text)
            if 1 <= n <= len(used)
        ]
        abstained = not text or text.lower().startswith("i don't know")
        confidence = 0.0 if abstained else round(0.6 * min(1.0, best) + 0.4 * report["support_ratio"], 3)
        timings = {k_: round(v, 2) for k_, v in timings.items()}
        return Answer(
            question,
            text or NO_ANSWER,
            citations,
            confidence,
            report["ok"] and not abstained,
            abstained,
            report,
            used,
            timings,
        )
