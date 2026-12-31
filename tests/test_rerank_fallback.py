from __future__ import annotations

import sys

import pytest
from langchain_core.documents import Document

from app import rerank


@pytest.mark.parametrize(("total", "top_n", "expected"), [(10, 3, 3), (2, 5, 2)])
def test_rerank_without_flashrank_keeps_order(
    monkeypatch: pytest.MonkeyPatch, total: int, top_n: int, expected: int
) -> None:
    monkeypatch.setitem(sys.modules, "flashrank", None)
    docs = [Document(page_content=f"chunk-{i}") for i in range(total)]
    assert rerank("qualquer query", docs, top_n=top_n) == [(d, 0.0) for d in docs[:expected]]
