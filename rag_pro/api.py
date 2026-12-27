from __future__ import annotations

import hmac
import logging
import math
import os
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .config import Settings
from .errors import RAGError
from .pipeline import RAGPipeline
from .schema import Document

log = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(5, ge=1, le=20)
    mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    filters: dict[str, Any] | None = None


class DocIn(BaseModel):
    id: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1, max_length=1_000_000)
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    documents: list[DocIn] = Field(min_length=1, max_length=100)


class RateLimiter:
    """Sliding one-minute window per client, in memory. Several workers each keep their own count."""

    def __init__(
        self, per_minute: int, clock: Callable[[], float] = time.monotonic, max_clients: int = 10_000
    ):
        self.per_minute, self.clock, self.max_clients = per_minute, clock, max_clients
        self.calls: OrderedDict[str, deque[float]] = OrderedDict()
        self.lock = threading.Lock()

    def wait(self, client: str) -> float:
        """Record a call and return 0, or return the seconds to wait if the client is over the limit."""
        with self.lock:
            now = self.clock()
            calls = self.calls.setdefault(client, deque())
            self.calls.move_to_end(client)
            while len(self.calls) > self.max_clients:
                self.calls.popitem(last=False)
            while calls and now - calls[0] >= 60:
                calls.popleft()
            if len(calls) >= self.per_minute:
                return 60 - (now - calls[0])
            calls.append(now)
            return 0.0


def create_app(
    pipeline: RAGPipeline | None = None, api_key: str | None = None, rate_limit: int | None = None
) -> FastAPI:
    """Build the service. Options left out come from RAG_INDEX_DIR, RAG_API_KEY and RAG_RATE_LIMIT.

    With an API key, every request except /health needs it. Without one, queries are open and changing
    the index is switched off.
    """
    if pipeline is None:
        index_dir = os.getenv("RAG_INDEX_DIR", ".index")
        exists = Path(index_dir, "documents.json").exists()
        pipeline = RAGPipeline.load(index_dir) if exists else RAGPipeline(Settings.from_env())
    rag = pipeline
    key = api_key if api_key is not None else os.getenv("RAG_API_KEY", "")
    limiter = RateLimiter(rate_limit if rate_limit is not None else int(os.getenv("RAG_RATE_LIMIT", "60")))
    app = FastAPI(title="RAG Pro", version="0.2.0")

    def guard(request: Request, x_api_key: Annotated[str, Header()] = "") -> None:
        wait = limiter.wait(request.client.host if request.client else "unknown")
        if wait:
            raise HTTPException(429, "rate limit reached", {"Retry-After": str(math.ceil(wait))})
        if key and not hmac.compare_digest(x_api_key.encode(), key.encode()):
            raise HTTPException(401, "missing or wrong X-API-Key")

    def can_write() -> None:
        if not key:
            raise HTTPException(403, "changing the index is off: set RAG_API_KEY to switch it on")

    @app.exception_handler(RAGError)
    def known_error(_: Request, e: RAGError) -> JSONResponse:
        return JSONResponse({"detail": str(e)}, 503)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "indexed_chunks": len(rag.chunks)}

    @app.post("/query", dependencies=[Depends(guard)])
    def query(req: QueryRequest) -> dict[str, Any]:
        return rag.query(req.question, k=req.k, mode=req.mode, filters=req.filters).to_dict()

    @app.post("/ingest", dependencies=[Depends(guard), Depends(can_write)])
    def ingest(req: IngestRequest) -> dict[str, Any]:
        try:
            stats = rag.add_documents([Document(d.id, d.text, d.metadata) for d in req.documents])
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        log.info("indexed %d document(s), embedded %d chunk(s)", len(req.documents), stats.embedded)
        return asdict(stats)

    @app.delete("/documents/{doc_id:path}", dependencies=[Depends(guard), Depends(can_write)])
    def delete(doc_id: str) -> dict[str, Any]:
        try:
            return asdict(rag.remove_documents([doc_id]))
        except KeyError:
            raise HTTPException(404, f"document {doc_id!r} is not indexed") from None

    return app
