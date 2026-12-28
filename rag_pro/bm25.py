from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np


class BM25:
    """Okapi BM25 over an inverted index, with one pair of numpy arrays per term."""

    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs_tokens)
        lengths = np.array([len(d) for d in docs_tokens], dtype=np.float32)
        average = float(lengths.mean()) if self.n else 0.0
        self.norm = k1 * (1 - b + b * lengths / (average or 1.0))
        postings: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        for i, tokens in enumerate(docs_tokens):
            for term, tf in Counter(tokens).items():
                postings[term][0].append(i)
                postings[term][1].append(tf)
        self.postings = {
            t: (np.array(ids, dtype=np.int64), np.array(tfs, dtype=np.float32))
            for t, (ids, tfs) in postings.items()
        }

    def idf(self, term: str) -> float:
        """How rare a term is. A term the corpus never uses scores highest."""
        found = len(self.postings[term][0]) if term in self.postings else 0
        return math.log(1 + (self.n - found + 0.5) / (found + 0.5))

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        for term in set(query_tokens):
            if term not in self.postings:
                continue
            ids, tf = self.postings[term]
            s[ids] += self.idf(term) * tf * (self.k1 + 1) / (tf + self.norm[ids])
        return s
