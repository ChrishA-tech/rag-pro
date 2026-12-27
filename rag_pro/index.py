"""The searchable index: immutable snapshots, incremental updates and safe storage."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .chunking import chunk_document
from .config import Settings
from .embeddings import Embedder, load_embedder
from .errors import IndexFormatError
from .retrieval import HybridRetriever
from .schema import Chunk, Document

FORMAT = 2
INDEX_FILES = {
    "documents.json",
    "settings.json",
    "manifest.json",
    "dense.npy",
    "vocabulary.json",
    "lsa.npz",
    "embedder.pkl",  # written by version 0.1
}


def fingerprint(doc: Document) -> str:
    raw = json.dumps([doc.text, doc.metadata], sort_keys=True, default=str).encode()
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class Entry:
    """One document with its chunks and their vectors."""

    document: Document
    digest: str
    chunks: list[Chunk]
    vectors: np.ndarray


@dataclass(frozen=True)
class Index:
    """A complete index. Updates build a new one, so a query never sees half an update."""

    entries: dict[str, Entry]
    embedder: Embedder
    fitted_chunks: int  # corpus size when the embedder was last fitted
    retriever: HybridRetriever

    @property
    def chunks(self) -> list[Chunk]:
        return self.retriever.chunks


@dataclass(frozen=True)
class UpdateStats:
    documents: int
    chunks: int
    embedded: int  # chunks that had to be embedded in this update
    unchanged: int  # submitted documents that were already indexed
    refitted: bool


def _assemble(entries: dict[str, Entry], embedder: Embedder, fitted_chunks: int, s: Settings) -> Index:
    chunks = [c for e in entries.values() for c in e.chunks]
    matrix = np.vstack([e.vectors for e in entries.values() if e.chunks])
    return Index(entries, embedder, fitted_chunks, HybridRetriever(chunks, embedder, matrix, s.rrf_k))


def update(
    current: Index | None,
    embedder: Embedder,
    s: Settings,
    add: Iterable[Document] = (),
    remove: Iterable[str] = (),
) -> tuple[Index | None, UpdateStats]:
    """Apply additions and removals, embedding only what changed.

    LSA vectors depend on the corpus, so the embedder is refitted once the number of chunks has moved
    by more than ``refit_growth`` since the last fit. Below that, new chunks use the existing fit.
    """
    old = current.entries if current else {}
    removed = set(remove)
    documents = {k: e.document for k, e in old.items() if k not in removed}
    unchanged = 0
    changed: dict[str, tuple[str, list[Chunk]]] = {}
    for doc in add:
        digest = fingerprint(doc)
        if doc.id in documents and doc.id in old and old[doc.id].digest == digest:
            changed.pop(doc.id, None)
            unchanged += 1
        else:
            changed[doc.id] = (digest, chunk_document(doc, s.chunk_size, s.chunk_overlap))
        documents[doc.id] = doc

    chunks = {k: changed[k][1] if k in changed else old[k].chunks for k in documents}
    total = sum(map(len, chunks.values()))
    if not total:
        if changed:
            raise ValueError("no text to index")
        return None, UpdateStats(0, 0, 0, unchanged, False)

    embedder = current.embedder if current else embedder
    fitted_chunks = current.fitted_chunks if current else 0
    drift = abs(total - fitted_chunks) / fitted_chunks if fitted_chunks else float("inf")
    refit = current is None or (embedder.corpus_dependent and drift > s.refit_growth)
    if refit:
        embedder = embedder.fit([c.index_text for cs in chunks.values() for c in cs])
        fitted_chunks = total

    stale = [k for k in documents if refit or k in changed]
    texts = [c.index_text for k in stale for c in chunks[k]]
    vectors = embedder.embed(texts) if texts else np.zeros((0, 0), dtype=np.float32)
    fresh: dict[str, Entry] = {}
    start = 0
    for k in stale:
        end = start + len(chunks[k])
        digest = changed[k][0] if k in changed else old[k].digest
        fresh[k] = Entry(documents[k], digest, chunks[k], vectors[start:end])
        start = end
    entries = {k: fresh[k] if k in fresh else old[k] for k in documents}
    stats = UpdateStats(len(entries), total, len(texts), unchanged, refit)
    return _assemble(entries, embedder, fitted_chunks, s), stats


def save(index: Index, s: Settings, directory: str | Path) -> None:
    """Write to a temporary folder, then swap it in, so a crash cannot leave a half-written index."""
    target = Path(directory)
    if target.exists():
        foreign = sorted({p.name for p in target.iterdir()} - INDEX_FILES)
        if foreign:
            raise IndexFormatError(f"refusing to replace {target}: it also holds {foreign[:3]}")
    target.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".rag-", dir=target.parent))
    new, backup = work / "new", work / "old"
    try:
        new.mkdir()
        documents = [asdict(e.document) for e in index.entries.values()]
        (new / "documents.json").write_text(json.dumps(documents), encoding="utf-8")
        (new / "settings.json").write_text(json.dumps(s.to_dict(), indent=2), encoding="utf-8")
        np.save(new / "dense.npy", np.vstack([e.vectors for e in index.entries.values() if e.chunks]))
        index.embedder.save(new)
        manifest = {"format": FORMAT, "fitted_chunks": index.fitted_chunks, "chunks": len(index.chunks)}
        (new / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        if target.exists():
            target.rename(backup)
        try:
            new.rename(target)
        except OSError:
            if backup.exists():
                backup.rename(target)
            raise
    finally:
        shutil.rmtree(work, ignore_errors=True)


def load(directory: str | Path) -> tuple[Index, Settings]:
    d = Path(directory)
    if not (d / "manifest.json").exists():
        hint = "was saved by version 0.1" if (d / "embedder.pkl").exists() else "is not an index"
        raise IndexFormatError(f"{d} {hint}: run `rag-pro ingest` to build it")
    try:
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if manifest["format"] != FORMAT:
            raise IndexFormatError(f"index format {manifest['format']} is not supported, expected {FORMAT}")
        s = Settings(**json.loads((d / "settings.json").read_text(encoding="utf-8")))
        documents = [Document(**x) for x in json.loads((d / "documents.json").read_text(encoding="utf-8"))]
        matrix = np.load(d / "dense.npy", allow_pickle=False)
        embedder = load_embedder(d, s.embedder, s.embedding_dim, s.st_model)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise IndexFormatError(f"cannot read the index in {d}: {e}") from e
    entries: dict[str, Entry] = {}
    start = 0
    for doc in documents:
        chunks = chunk_document(doc, s.chunk_size, s.chunk_overlap)
        end = start + len(chunks)
        entries[doc.id] = Entry(doc, fingerprint(doc), chunks, matrix[start:end])
        start = end
    if start != len(matrix) or start != manifest["chunks"]:
        raise IndexFormatError(f"{d} holds {len(matrix)} vectors for {start} chunks; build it again")
    return _assemble(entries, embedder, manifest["fitted_chunks"], s), s
