import pytest
from fastapi.testclient import TestClient

from rag_pro import RAGPipeline
from rag_pro.api import RateLimiter, create_app
from rag_pro.schema import Document

KEY = {"X-API-Key": "test-key"}
DOC = {"documents": [{"id": "team/b", "text": "The blue car runs on diesel fuel."}]}


@pytest.fixture
def pipe():
    p = RAGPipeline()
    p.add_documents([Document("a", "The office cat is called Biscuit."), Document("c", "Bread needs yeast.")])
    return p


def test_without_a_key_queries_work_and_writes_do_not(pipe):
    client = TestClient(create_app(pipe, api_key=""))
    assert client.post("/query", json={"question": "What is the cat called?"}).status_code == 200
    assert client.post("/ingest", json=DOC).status_code == 403
    assert client.delete("/documents/a").status_code == 403
    assert "a" in pipe.documents


def test_with_a_key_every_route_but_health_needs_it(pipe):
    client = TestClient(create_app(pipe, api_key="test-key"))
    assert client.get("/health").status_code == 200
    assert client.post("/query", json={"question": "cat?"}).status_code == 401
    assert client.post("/query", json={"question": "cat?"}, headers={"X-API-Key": "no"}).status_code == 401
    assert client.post("/ingest", json=DOC).status_code == 401
    assert client.post("/query", json={"question": "cat?"}, headers=KEY).status_code == 200


def test_ingest_then_delete(pipe):
    client = TestClient(create_app(pipe, api_key="test-key"), headers=KEY)
    assert client.post("/ingest", json=DOC).json()["documents"] == 3
    assert client.delete("/documents/team/b").json()["documents"] == 2
    assert client.delete("/documents/team/b").status_code == 404


def test_empty_index_gives_a_clear_503():
    r = TestClient(create_app(RAGPipeline())).post("/query", json={"question": "hi"})
    assert r.status_code == 503 and "ingest" in r.json()["detail"]


def test_rate_limit_applies_to_wrong_keys_too(pipe):
    client = TestClient(create_app(pipe, api_key="test-key", rate_limit=2))
    codes = [client.post("/query", json={"question": "cat?"}).status_code for _ in range(3)]
    assert codes == [401, 401, 429]


def test_rate_limiter_window_and_memory_bound():
    now = [0.0]
    limiter = RateLimiter(1, clock=lambda: now[0], max_clients=2)
    assert limiter.wait("a") == 0 and limiter.wait("a") == 60
    now[0] = 61
    assert limiter.wait("a") == 0
    for client in "bcd":
        limiter.wait(client)
    assert len(limiter.calls) == 2
