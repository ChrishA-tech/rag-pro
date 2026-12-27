"""Retrieval benchmark on the public Cranfield collection.

``python -m evaluation.cranfield``                   run and write evaluation/cranfield.json
``python -m evaluation.cranfield --min-ndcg 0.38``   also fail if the default setup drops below this

Odd-numbered queries were used to choose the settings. Results are reported on the even-numbered ones.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from rag_pro import RAGPipeline, Settings
from rag_pro.schema import Document

from .metrics import doc_ranking, mrr, ndcg_at_k, recall_at_k

COMMIT = "1208e6edfb6cb2527b2c44398d3d8fefd3249144"
SOURCE = f"https://raw.githubusercontent.com/oussbenk/cranfield-trec-dataset/{COMMIT}"
FILES = {
    "cran.all.1400.xml": "369eb64e59d855b62463832f1338f471cede578571ee7fb33e3592a2a138ff47",
    "cran.qry.xml": "b609a59e980857ba59d098f33433822a5c200bcf6836a320babf2b1a5e7545eb",
    "cranqrel.trec.txt": "98a13b4913d61a02690725aee7ac4f6a1979c13fc9088ad9b4a81be58b1a6f11",
}
DEFAULT = "Hybrid (default)"
CONFIGS: dict[str, dict[str, Any]] = {
    "BM25": {"mode": "bm25"},
    "Dense (LSA)": {"mode": "dense"},
    DEFAULT: {},
    "Hybrid + multi-query": {"multi_query": True},
    "Hybrid + lexical rerank": {"rerank": True},
}


def fetch(url: str, attempts: int = 5, pause: Callable[[float], None] = time.sleep) -> bytes:
    """Read a URL, waiting and trying again on network errors and 429 or 5xx replies."""
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 (fixed https URL)
                return bytes(r.read())
        except OSError as e:
            final = isinstance(e, urllib.error.HTTPError) and e.code < 500 and e.code != 429
            if final or attempt == attempts - 1:
                raise
            pause(2**attempt)
    raise AssertionError("unreachable")


def download(folder: Path) -> dict[str, str]:
    """Fetch the pinned files once and check their hashes, so every run uses the same data."""
    folder.mkdir(parents=True, exist_ok=True)
    texts = {}
    for name, digest in FILES.items():
        path = folder / name
        if not path.exists():
            path.write_bytes(fetch(f"{SOURCE}/{name}"))
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            path.unlink()
            raise RuntimeError(f"{name} does not match its expected hash; run again to download it")
        texts[name] = raw.decode("utf-8")
    return texts


def _tag(name: str, text: str) -> str:
    found = re.search(rf"<{name}>(.*?)</{name}>", text, re.S)
    return " ".join(found[1].split()) if found else ""


def parse(texts: dict[str, str]) -> tuple[list[Document], dict[int, str], dict[int, set[str]]]:
    docs = [
        Document(_tag("docno", d), f"# {_tag('title', d)}\n\n{_tag('text', d)}")
        for d in re.findall(r"<doc>(.*?)</doc>", texts["cran.all.1400.xml"], re.S)
        if _tag("text", d)
    ]
    # relevance judgements number the queries by position, not by the <num> field
    topics = re.findall(r"<top>(.*?)</top>", texts["cran.qry.xml"], re.S)
    queries = {i: _tag("title", t) for i, t in enumerate(topics, start=1)}
    relevant: dict[int, set[str]] = {}
    for line in texts["cranqrel.trec.txt"].splitlines():
        query, _, doc, grade = line.split()
        if int(grade) > 0:
            relevant.setdefault(int(query), set()).add(doc)
    return docs, queries, relevant


def paired_interval(a: list[float], b: list[float], samples: int = 10_000) -> tuple[float, float]:
    """95% bootstrap interval for the mean per-query difference a - b."""
    diff = np.array(a) - np.array(b)
    picks = np.random.default_rng(0).integers(len(diff), size=(samples, len(diff)))
    low, high = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)


def score(pipe: RAGPipeline, queries: dict[int, str], relevant: dict[int, set[str]], **options: Any) -> dict:
    rows, ms = [], []
    for number, question in queries.items():
        start = time.perf_counter()
        hits, _ = pipe.retrieve(question, k=60, **options)
        ms.append((time.perf_counter() - start) * 1000)
        ranked = doc_ranking([h.chunk.doc_id for h in hits])
        gold = sorted(relevant[number])
        rows.append((recall_at_k(ranked, gold, 10), mrr(ranked[:10], gold), ndcg_at_k(ranked, gold, 10)))
    recall, reciprocal, ndcg = (list(c) for c in zip(*rows, strict=True))
    return {
        "recall@10": round(mean(recall), 4),
        "mrr@10": round(mean(reciprocal), 4),
        "ndcg@10": round(mean(ndcg), 4),
        "ms_per_query": round(mean(ms), 2),
        "per_query_ndcg": ndcg,
    }


def update_cost(docs: list[Document], settings: Settings) -> dict[str, Any]:
    """Time adding 10 documents to a full index against building it from scratch."""
    pipe = RAGPipeline(settings)
    start = time.perf_counter()
    pipe.add_documents(docs[:-10])
    full = time.perf_counter() - start
    start = time.perf_counter()
    stats = pipe.add_documents(docs[-10:])
    added = time.perf_counter() - start
    return {
        "full_build_s": round(full, 2),
        "add_10_docs_s": round(added, 2),
        "chunks_embedded": stats.embedded,
        "refitted": stats.refitted,
    }


def run(folder: Path) -> dict[str, Any]:
    docs, queries, relevant = parse(download(folder))
    test = {n: q for n, q in queries.items() if n % 2 == 0 and n in relevant}
    settings = Settings(candidates=100)
    pipe = RAGPipeline(settings)
    pipe.add_documents(docs)
    results = {name: score(pipe, test, relevant, **options) for name, options in CONFIGS.items()}
    base = results[DEFAULT]["per_query_ndcg"]
    for name, r in results.items():
        if name != DEFAULT:
            r["ndcg_vs_default_95ci"] = paired_interval(r["per_query_ndcg"], base)
    for r in results.values():
        del r["per_query_ndcg"]
    return {
        "documents": len(docs),
        "chunks": len(pipe.chunks),
        "test_queries": len(test),
        "results": results,
        "incremental_update": update_cost(docs, settings),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path(".cache/cranfield"))
    ap.add_argument("--out", type=Path, default=Path("evaluation/cranfield.json"))
    ap.add_argument("--min-ndcg", type=float, default=0.0)
    a = ap.parse_args()
    report = run(a.data)
    a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    got = report["results"][DEFAULT]["ndcg@10"]
    if got < a.min_ndcg:
        sys.exit(f"retrieval regression: nDCG@10 is {got}, the floor is {a.min_ndcg}")


if __name__ == "__main__":
    main()
