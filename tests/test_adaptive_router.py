from __future__ import annotations

import asyncio

import pytest
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.language_models import GenericFakeChatModel

import adaptive_router
from adaptive_router import build_adaptive_rag_graph, parse_query_type

CHUNKS = [
    Document(page_content=f"trecho {i} sobre {topic}", metadata={"source": f"docs/{topic}.md"})
    for i, topic in enumerate(["férias", "reembolso", "viagens", "frota", "compras"])
]


class _Semantic:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def invoke(self, query: str) -> list[Document]:
        self.queries.append(query)
        return CHUNKS


def _build(monkeypatch: pytest.MonkeyPatch, router_replies: list[str]):
    semantic = _Semantic()
    models = [
        GenericFakeChatModel(messages=iter(router_replies)),
        GenericFakeChatModel(messages=iter(["resposta final [1]"])),
    ]
    monkeypatch.setattr(adaptive_router, "build_llm", lambda: models.pop(0))
    monkeypatch.setattr(
        adaptive_router,
        "build_retrievers",
        lambda *_, **__: (semantic, BM25Retriever.from_documents(CHUNKS), CHUNKS),
    )
    monkeypatch.setattr("app.rerank", lambda _query, docs, top_n: [(d, 0.9) for d in docs[:top_n]])
    return build_adaptive_rag_graph([]), semantic


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("KEYWORD", "KEYWORD"),
        ("**multihop**.", "MULTIHOP"),
        ("Categoria: SEMANTIC", "SEMANTIC"),
        ("KEYWORD ou MULTIHOP", "SEMANTIC"),
        ("não sei", "SEMANTIC"),
        ("", "SEMANTIC"),
    ],
)
def test_parse_query_type(text: str, expected: str) -> None:
    assert parse_query_type(text) == expected


def test_keyword_uses_only_bm25(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, semantic = _build(monkeypatch, ["KEYWORD"])
    result = asyncio.run(graph.ainvoke({"query": "o que é REEMBOLSO?"}))

    assert result["query_type"] == "KEYWORD"
    assert semantic.queries == []
    assert len(result["reranked_docs"]) == 3
    assert result["sources_struct"][0]["source"] == "reembolso.md"
    assert result["answer"] == "resposta final [1]"


def test_semantic_uses_hybrid_and_rerank(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, semantic = _build(monkeypatch, ["SEMANTIC"])
    result = asyncio.run(graph.ainvoke({"query": "como funciona o reembolso?"}))

    assert semantic.queries == ["como funciona o reembolso?"]
    assert result["sources_struct"][0]["score"] == 0.9


def test_multihop_searches_each_sub_query(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, semantic = _build(monkeypatch, ["MULTIHOP", "1. um\n\n- dois\n3 carros\nquatro"])
    result = asyncio.run(graph.ainvoke({"query": "compare férias e viagens"}))

    assert semantic.queries == ["compare férias e viagens", "um", "dois", "3 carros"]
    assert result["query_type"] == "MULTIHOP"
    assert result["answer"] == "resposta final [1]"


def test_broad_query_skips_classifier(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, semantic = _build(monkeypatch, [])
    result = asyncio.run(graph.ainvoke({"query": "Faça um resumo do documento"}))

    assert semantic.queries == []
    assert result["reranked_docs"] == CHUNKS


def test_stream_emits_only_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, _ = _build(monkeypatch, ["MULTIHOP", "sub um\nsub dois"])

    async def collect() -> str:
        return "".join(
            [
                ev["data"]["chunk"].content
                async for ev in graph.astream_events({"query": "compare a e b"}, version="v2")
                if ev["event"] == "on_chat_model_stream"
            ]
        )

    assert asyncio.run(collect()) == "resposta final [1]"
