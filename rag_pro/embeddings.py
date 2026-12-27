from __future__ import annotations

import json
from collections import Counter
from itertools import pairwise
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .errors import IndexFormatError
from .text import tokenize


class Embedder(Protocol):
    """``corpus_dependent`` says whether vectors change when the corpus does (LSA yes, neural no)."""

    corpus_dependent: bool

    def fit(self, texts: list[str]) -> Embedder: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...
    def save(self, directory: Path) -> None: ...


def _analyze(text: str) -> list[str]:
    toks = tokenize(text)
    return toks + [a + "_" + b for a, b in pairwise(toks)]


def _l2(m: np.ndarray) -> np.ndarray:
    return (m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)).astype(np.float32)


class LSAEmbedder:
    """Offline dense embeddings: TF-IDF (uni+bigrams) -> truncated SVD (latent semantic analysis).

    The fitted state is three plain arrays, so it is stored without pickle and can be loaded safely.
    """

    corpus_dependent = True

    def __init__(self, dim: int = 128):
        self.dim = dim
        self.vocabulary: dict[str, int] = {}
        self.idf = np.zeros(0, dtype=np.float32)
        self.components = np.zeros((0, 0), dtype=np.float32)  # features x dimensions

    def fit(self, texts: list[str]) -> LSAEmbedder:
        """Return a new fitted embedder. ``self`` is left alone, so running queries are not disturbed."""
        vectoriser = TfidfVectorizer(analyzer=_analyze, sublinear_tf=True)
        x = vectoriser.fit_transform(texts)
        n = max(1, min(self.dim, x.shape[1] - 1, x.shape[0] - 1))
        svd = TruncatedSVD(n_components=n, random_state=0).fit(x)
        fitted = LSAEmbedder(self.dim)
        fitted.vocabulary = {t: int(i) for t, i in vectoriser.vocabulary_.items()}
        fitted.idf = vectoriser.idf_.astype(np.float32)
        fitted.components = svd.components_.T.astype(np.float32)
        return fitted

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self.vocabulary:
            raise RuntimeError("the embedder is not fitted: call fit() first")
        data: list[float] = []
        columns: list[int] = []
        starts = [0]
        for text in texts:
            for term, tf in Counter(_analyze(text)).items():
                column = self.vocabulary.get(term)
                if column is not None:
                    columns.append(column)
                    data.append((1.0 + float(np.log(tf))) * float(self.idf[column]))
            starts.append(len(columns))
        x = csr_matrix((np.array(data, dtype=np.float32), columns, starts), shape=(len(texts), len(self.idf)))
        return _l2(np.asarray(x @ self.components))

    def save(self, directory: Path) -> None:
        terms = sorted(self.vocabulary, key=self.vocabulary.__getitem__)
        (directory / "vocabulary.json").write_text(json.dumps(terms), encoding="utf-8")
        np.savez(directory / "lsa.npz", idf=self.idf, components=self.components)

    @classmethod
    def load(cls, directory: Path, dim: int) -> LSAEmbedder:
        e = cls(dim)
        terms = json.loads((directory / "vocabulary.json").read_text(encoding="utf-8"))
        with np.load(directory / "lsa.npz", allow_pickle=False) as arrays:
            e.idf, e.components = arrays["idf"], arrays["components"]
        if not len(terms) == len(e.idf) == len(e.components):
            raise IndexFormatError("embedder files do not match each other")
        e.vocabulary = {t: i for i, t in enumerate(terms)}
        return e


class SentenceTransformerEmbedder:
    corpus_dependent = False

    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise ImportError("needs: pip install 'rag-pro[st]'") from e
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> SentenceTransformerEmbedder:
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        return _l2(np.asarray(self.model.encode(texts, show_progress_bar=False)))

    def save(self, directory: Path) -> None:
        """Nothing to store: the model is named in settings.json."""


def make_embedder(kind: str, dim: int, st_model: str) -> Embedder:
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(st_model)
    if kind == "lsa":
        return LSAEmbedder(dim)
    raise ValueError(f"unknown embedder {kind!r}: use 'lsa' or 'sentence-transformers'")


def load_embedder(directory: Path, kind: str, dim: int, st_model: str) -> Embedder:
    return LSAEmbedder.load(directory, dim) if kind == "lsa" else make_embedder(kind, dim, st_model)
