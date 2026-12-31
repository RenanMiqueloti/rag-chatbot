"""Variante do pipeline que escolhe o tipo de busca pela pergunta.

Um LLM classifica a query e o grafo segue por um de três caminhos:

  KEYWORD  → só BM25, sem rerank (termos exatos, IDs, código)
  SEMANTIC → pipeline padrão do ``app.py`` (híbrido + rerank)
  MULTIHOP → sub-perguntas + híbrido em cada uma + rerank (comparações)

Queries amplas (``is_broad_query``) vão direto pro caminho padrão, que já
devolve todos os chunks, sem gastar chamada de classificação.

Custo em chamadas de LLM: 2 em KEYWORD e SEMANTIC, 3 em MULTIHOP, contra 1 do
``build_rag_graph``.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Literal

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from app import (
    RAGState,
    _coerce_content_to_str,
    _required_api_key,
    build_llm,
    build_retrievers,
    is_broad_query,
    load_documents_from_files,
    make_generate_node,
    make_retrieve_node,
    reciprocal_rank_fusion,
    rerank_node,
)

logger = logging.getLogger(__name__)

QueryType = Literal["KEYWORD", "SEMANTIC", "MULTIHOP"]

KEYWORD_TOP_N = 3
MAX_SUB_QUERIES = 3

_QUERY_TYPE_RE = re.compile(r"\b(KEYWORD|SEMANTIC|MULTIHOP)\b")
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


class AdaptiveRAGState(RAGState, total=False):
    query_type: QueryType
    expanded_queries: list[str]


_CLASSIFIER_PROMPT = """Você é um classificador de queries para um sistema RAG.
Classifique a pergunta em UMA destas categorias:

KEYWORD   - Pergunta com termos exatos, nomes próprios, IDs ou código.
            Exemplos: "o que é o método LangGraph.invoke?", "como usar BM25Retriever?"

SEMANTIC  - Pergunta conceitual, paráfrase, definição abstrata.
            Exemplos: "como funciona retrieval híbrido?", "quando usar re-ranking?"

MULTIHOP  - Pergunta que exige combinar informação de múltiplos trechos
            ou comparar/contrastar conceitos.
            Exemplos: "compare hybrid search vs GraphRAG", "qual o trade-off
            entre rerank e latência em produção?"

Pergunta: {query}

Responda APENAS com a palavra: KEYWORD, SEMANTIC ou MULTIHOP."""

_EXPANSION_PROMPT = """Reescreva a pergunta abaixo em 3 sub-perguntas
distintas que, juntas, cobrem os aspectos necessários para respondê-la.
Retorne UMA por linha, sem numeração.

Pergunta: {query}"""


def parse_query_type(text: str) -> QueryType:
    """Extrai a categoria da resposta do classificador.

    Resposta sem categoria, ou com mais de uma, vira SEMANTIC.
    """
    found = set(_QUERY_TYPE_RE.findall(text.upper()))
    return found.pop() if len(found) == 1 else "SEMANTIC"


def make_classify_node(llm: BaseChatModel):
    async def classify(state: AdaptiveRAGState) -> AdaptiveRAGState:
        query = state["query"]
        if is_broad_query(query):
            return {**state, "query_type": "SEMANTIC"}
        response = await llm.ainvoke([HumanMessage(content=_CLASSIFIER_PROMPT.format(query=query))])
        query_type = parse_query_type(_coerce_content_to_str(response.content))
        logger.info("classify query=%r type=%s", query[:80], query_type)
        return {**state, "query_type": query_type}

    return classify


def make_expand_node(llm: BaseChatModel):
    async def expand(state: AdaptiveRAGState) -> AdaptiveRAGState:
        prompt = _EXPANSION_PROMPT.format(query=state["query"])
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        lines = _coerce_content_to_str(response.content).splitlines()
        queries = [q for line in lines if (q := _LIST_MARKER_RE.sub("", line).strip())]
        return {**state, "expanded_queries": queries[:MAX_SUB_QUERIES]}

    return expand


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def make_keyword_retrieve_node(chunks: list[Document]):
    # O BM25 do app.py separa só por espaço ("FAISS?" não casa com "FAISS").
    # Lá a busca semântica compensa; aqui o BM25 decide sozinho.
    bm25_retriever = BM25Retriever.from_documents(
        chunks, preprocess_func=_tokenize, k=KEYWORD_TOP_N
    )

    def retrieve(state: AdaptiveRAGState) -> AdaptiveRAGState:
        docs = bm25_retriever.invoke(state["query"])
        sources_struct = [
            {
                "id": i + 1,
                "snippet": d.page_content[:180],
                "score": 0.0,
                "source": Path(d.metadata.get("source", "")).name or "unknown",
                "page": d.metadata.get("page"),
            }
            for i, d in enumerate(docs)
        ]
        return {
            **state,
            "retrieved_docs": docs,
            "reranked_docs": docs,
            "sources_struct": sources_struct,
            "broad": False,
        }

    return retrieve


def make_multihop_retrieve_node(semantic_retriever: object, bm25_retriever: BM25Retriever):
    def retrieve(state: AdaptiveRAGState) -> AdaptiveRAGState:
        results: list[list[Document]] = []
        for q in [state["query"], *state.get("expanded_queries", [])]:
            results.append(semantic_retriever.invoke(q))  # type: ignore[attr-defined]
            results.append(bm25_retriever.invoke(q))
        return {**state, "retrieved_docs": reciprocal_rank_fusion(results), "broad": False}

    return retrieve


def route_by_type(state: AdaptiveRAGState) -> str:
    routes = {"KEYWORD": "keyword_retrieve", "MULTIHOP": "expand"}
    return routes.get(state.get("query_type", "SEMANTIC"), "semantic_retrieve")


def build_adaptive_rag_graph(
    documents: list[Document],
    collection_name: str = "docs",
    qdrant_url: str | None = None,
):
    """Compila o grafo com roteamento. Mesmos argumentos de ``build_rag_graph``."""
    semantic, bm25, chunks = build_retrievers(
        documents, collection_name=collection_name, qdrant_url=qdrant_url
    )
    # /stream e a demo repassam todo on_chat_model_stream; sem isso, a saída do
    # classificador e das sub-perguntas apareceria no meio da resposta.
    router_llm = build_llm()
    router_llm.disable_streaming = True

    graph = StateGraph(AdaptiveRAGState)
    graph.add_node("classify", make_classify_node(router_llm))
    graph.add_node("keyword_retrieve", make_keyword_retrieve_node(chunks))
    graph.add_node("semantic_retrieve", make_retrieve_node(semantic, bm25, chunks))
    graph.add_node("expand", make_expand_node(router_llm))
    graph.add_node("multihop_retrieve", make_multihop_retrieve_node(semantic, bm25))
    graph.add_node("rerank", rerank_node)
    graph.add_node("generate", make_generate_node(build_llm()))

    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify", route_by_type, ["keyword_retrieve", "semantic_retrieve", "expand"]
    )
    graph.add_edge("keyword_retrieve", "generate")
    graph.add_edge("semantic_retrieve", "rerank")
    graph.add_edge("expand", "multihop_retrieve")
    graph.add_edge("multihop_retrieve", "rerank")
    graph.add_edge("rerank", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


async def main() -> None:
    required_key = _required_api_key(os.getenv("LLM_PROVIDER", "openai").lower())
    if not os.getenv(required_key):
        print(f"Defina {required_key} no arquivo .env")
        return

    documents = load_documents_from_files(["data/sample_docs.txt", "data/example.md"])
    rag = build_adaptive_rag_graph(documents)
    print("RAG com roteador pronto. Digite 'sair' para encerrar.\n")

    while True:
        query = input("Você: ").strip()
        if not query or query.lower() in {"sair", "exit", "quit"}:
            break
        result = await rag.ainvoke({"query": query})
        print(f"[{result['query_type']}] Bot: {result['answer']}\n")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
