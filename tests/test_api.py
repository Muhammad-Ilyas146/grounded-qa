import pytest
from fastapi.testclient import TestClient

from grounded_qa import api
from grounded_qa.config import get_settings
from grounded_qa.generate import Answerer


@pytest.fixture
def client(corpus_dir, monkeypatch):
    monkeypatch.setenv("DOCS_DIR", str(corpus_dir))
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    get_settings.cache_clear()
    with TestClient(api.app) as c:
        yield c
    api.app.dependency_overrides.clear()
    get_settings.cache_clear()


def test_health(client):
    body = client.get("/health").json()
    assert body["documents"] == 2 and body["retriever"] == "bm25"
    assert body["llm_configured"] is False


def test_search_works_without_llm(client):
    results = client.get("/search", params={"q": "lost laptop", "k": 1}).json()
    assert results[0]["section"] == "Lost or Stolen Devices"


def test_ask_without_llm_is_503(client):
    assert client.post("/ask", json={"question": "How much leave?"}).status_code == 503


def test_ask_returns_cited_sources(client, fake_llm):
    llm = fake_llm("You get 25 days of annual leave [1].")
    api.app.dependency_overrides[api.get_answerer] = lambda: Answerer("m", client=llm)
    body = client.post("/ask", json={"question": "How many days of annual leave?", "k": 2}).json()
    assert body["refused"] is False
    assert body["citations"][0]["section"] == "Annual Leave"
    assert len(body["retrieved"]) == 2


def test_ask_refusal(client, fake_llm):
    llm = fake_llm("I don't know based on the provided documents.")
    api.app.dependency_overrides[api.get_answerer] = lambda: Answerer("m", client=llm)
    body = client.post("/ask", json={"question": "Who is the CEO?"}).json()
    assert body["refused"] is True and body["citations"] == []


def test_ask_validates_input(client, fake_llm):
    api.app.dependency_overrides[api.get_answerer] = lambda: Answerer("m", client=fake_llm("x"))
    assert client.post("/ask", json={"question": "hi"}).status_code == 422


def test_upload_document_rebuilds_index(client):
    doc = b"# Travel\n## Per Diem\nThe per diem is 60 euros."
    files = {"file": ("travel.md", doc, "text/markdown")}
    resp = client.post("/documents", files=files)
    assert resp.status_code == 201 and resp.json()["documents"] == 3
    hits = client.get("/search", params={"q": "per diem", "k": 1}).json()
    assert hits[0]["document"] == "Travel"


def test_upload_rejects_unsupported_type(client):
    files = {"file": ("x.exe", b"MZ", "application/octet-stream")}
    assert client.post("/documents", files=files).status_code == 415
