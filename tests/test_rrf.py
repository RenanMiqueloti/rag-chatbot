from __future__ import annotations

from langchain_core.documents import Document

from app import reciprocal_rank_fusion


def _docs(contents: str) -> list[Document]:
    return [Document(page_content=c) for c in contents]


def _contents(docs: list[Document]) -> list[str]:
    return [d.page_content for d in docs]


def test_rrf_identical_lists_preserves_order() -> None:
    assert _contents(reciprocal_rank_fusion([_docs("abc"), _docs("abc")])) == ["a", "b", "c"]


def test_rrf_doc_in_both_lists_ranks_first() -> None:
    fused = _contents(reciprocal_rank_fusion([_docs("abc"), _docs("dae")]))
    assert fused[0] == "a"
    assert sorted(fused) == ["a", "b", "c", "d", "e"]


def test_rrf_empty_lists_returns_empty() -> None:
    assert reciprocal_rank_fusion([[], []]) == []


def test_rrf_k_does_not_change_order_of_disjoint_lists() -> None:
    lists = [_docs("xy"), _docs("pq")]
    default = _contents(reciprocal_rank_fusion(lists, k=60))
    assert default == _contents(reciprocal_rank_fusion(lists, k=1)) == ["x", "p", "y", "q"]
