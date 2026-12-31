from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


def test_query_returns_answer_and_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    import api

    class _StubGraph:
        async def ainvoke(self, state):
            source = {"id": 1, "snippet": "trecho", "score": 0.9, "source": "a.md", "page": None}
            return {"answer": f"eco: {state['query']} [1]", "sources_struct": [source]}

    monkeypatch.setattr(api, "_rag_graph", _StubGraph())
    monkeypatch.setattr(api.budget, "try_consume", lambda: True)

    resp = TestClient(api.app).post("/query", json={"query": "o que é RAG?"})

    assert resp.status_code == 200
    assert resp.json() == {
        "answer": "eco: o que é RAG? [1]",
        "sources": [{"id": 1, "snippet": "trecho", "score": 0.9}],
    }
