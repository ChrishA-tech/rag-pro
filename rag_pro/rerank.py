from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Protocol

from .schema import Chunk, Hit
from .text import tokenize


class Reranker(Protocol):
    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]: ...


def _bigrams(toks: list[str]) -> set:
    return set(itertools.pairwise(toks))


def coverage(query: str, chunk: Chunk) -> float:
    """Share of the query's terms found in the chunk. An absolute signal, so it can drive abstention."""
    q = set(tokenize(query))
    return len(q & set(tokenize(chunk.index_text))) / len(q) if q else 0.0


def evidence(query: str, chunks: list[Chunk], idf: Callable[[str], float]) -> float:
    """Share of the question found in these chunks taken together, with rare terms counting more.

    Drives abstention. Plain coverage lets a question through when it shares one term with the documents.
    Here a word the documents never use, such as "bread", counts the most against answering.
    """
    weights = {t: idf(t) for t in tokenize(query)}
    total = sum(weights.values())
    found = {t for c in chunks for t in tokenize(c.index_text)}
    return sum(w for t, w in weights.items() if t in found) / total if total else 0.0


class LexicalReranker:
    """Cheap offline reranker: query-term coverage + phrase (bigram) match + fused retrieval score.

    Off by default: it lowered ranking quality on the Cranfield benchmark (see the README).
    """

    def __init__(self, w_cov: float = 0.55, w_bi: float = 0.15, w_ret: float = 0.30):
        self.w = (w_cov, w_bi, w_ret)

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        q = tokenize(query)
        qset, qbi = set(q), _bigrams(q)
        out = []
        for h in hits:
            c = tokenize(h.chunk.index_text)
            cov = len(qset & set(c)) / len(qset) if qset else 0.0
            bi = len(qbi & _bigrams(c)) / len(qbi) if qbi else 0.0
            score = self.w[0] * cov + self.w[1] * bi + self.w[2] * h.score
            out.append(Hit(h.chunk, score, {"coverage": cov, "bigram": bi, "retrieval": h.score}))
        out.sort(key=lambda x: x.score, reverse=True)
        return out[:top_n]


class CrossEncoderReranker:
    """Production reranker (needs `pip install 'rag-pro[st]'`). Scores (query, passage) pairs jointly."""

    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder  # lazy

        self.model = CrossEncoder(model)
        self._lex = LexicalReranker()

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        scores = self.model.predict([(query, h.chunk.index_text) for h in hits])
        feats = {id(h): self._lex.rerank(query, [h], 1)[0].features for h in hits}
        ranked = sorted(zip(hits, scores, strict=False), key=lambda x: -float(x[1]))[:top_n]
        return [Hit(h.chunk, float(s), feats[id(h)]) for h, s in ranked]
