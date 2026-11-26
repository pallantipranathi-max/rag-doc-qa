from fastapi.testclient import TestClient
from main import app
from chunker import chunk_text
import rag_engine

client = TestClient(app)


def test_chuck_text_overlap():
    chucks = chunk_text("a"*900, source="sample.pdf", page=1, chunk_size=500, overlap=100)
    assert len(chucks) == 3  
    assert chucks[0]["source"] == "sample.pdf"
    assert chucks[0]["page"] == 1

def test_ask_rag_empty_index(monkeypatch):
    monkeypatch.setattr("rag_engine.search_chunks", lambda q, top_k=3: [])

    response=client.post("/rag/ask", json={"question": "What port?"})  
    assert response.json()["answer"]=="No documents have been indexed yet."

def test_ask_rag_grounded(monkeypatch):
    fake_chunks = [{"text": "HTTP runs on port 80.", "metadata": {"source": "http.pdf", "page": 1}}]
    monkeypatch.setattr(rag_engine, "search_chunks", lambda question, top_k=3: fake_chunks)
    class FakeResponse:
      text = "HTTP runs on port 80 [Source: http.pdf, Page 1]."

    monkeypatch.setattr(rag_engine.ai_client.models, "generate_content", lambda model, contents: FakeResponse())

    response = client.post("/rag/ask", json={"question": "What port does HTTP use?"})
    assert response.status_code == 200
    assert "[Source: http.pdf, Page 1]" in response.json()["answer"]
