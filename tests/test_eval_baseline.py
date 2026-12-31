"""Testes do eval com baseline: métricas e integridade do dataset rotulado.

As métricas são só stdlib, então rodam sem baixar modelo. O teste de chunks
usa o splitter do app e pula se as dependências não estiverem instaladas.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals import metrics

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "evals" / "corpus"
DATASET = json.loads((ROOT / "evals" / "baseline_dataset.json").read_text(encoding="utf-8"))
CORPUS_TEXT = {p.name: p.read_text(encoding="utf-8") for p in sorted(CORPUS.glob("*.md"))}


# ── Métricas ──────────────────────────────────────────────────────────────


def test_normalize_numbers_and_accents() -> None:
    assert metrics.normalize("R$ 2.000 até  10 %") == "r$2000 ate 10%"
    assert metrics.normalize("US$ 60.000") == "us$60000"
    assert metrics.normalize("4,5 metros [3]") == "4,5 metros"


def test_has_fact_uses_word_boundaries_and_ignores_citations() -> None:
    assert metrics.has_fact("São 30 dias corridos [1].", ["30", "trinta"])
    assert not metrics.has_fact("Veja a seção [3].", ["3"])
    assert not metrics.has_fact("Começa às 8h30.", ["8"])
    assert metrics.has_fact("Até 10% do frete.", ["10%"])
    assert metrics.has_fact("Terça, quarta e quinta-feira.", ["quinta"])


def test_abstention_detection() -> None:
    assert metrics.is_abstention("Não sei.")
    assert metrics.is_abstention("O contexto não menciona esse auxílio.")
    assert not metrics.is_abstention("Não, só se houver dolo [2].")


def test_retrieval_scores() -> None:
    chunks = ["nada aqui", "outro", "o prazo é de  45 dias", "x"]
    s = metrics.retrieval_scores(chunks, ["prazo é de 45 dias"], k=2)
    assert s["rank"] == 3
    assert s["hit@1"] == 0.0
    assert s["recall@2"] == 0.0
    assert s["rr@10"] == pytest.approx(1 / 3)


def test_score_answer_grounded() -> None:
    ctx = ["O limite é de R$ 85 por dia.", "Outro trecho com 60."]
    out = metrics.score_answer(
        "O limite é R$ 85 [1].", [["85"]], True, context=ctx, evidence=["R$ 85 por dia"]
    )
    assert out["correct"] and not out["hallucinated"]
    assert out["citation_precision"] == 1.0
    assert out["unsupported_numbers"] == []

    wrong = metrics.score_answer(
        "O limite é R$ 99 [2].", [["85"]], True, context=ctx, evidence=["R$ 85 por dia"]
    )
    assert not wrong["correct"] and wrong["hallucinated"]
    assert wrong["citation_precision"] == 0.0
    assert wrong["unsupported_numbers"] == ["99"]


def test_score_answer_unanswerable() -> None:
    assert metrics.score_answer("Não sei.", [], False)["correct"]
    out = metrics.score_answer("O auxílio é R$ 100.", [], False)
    assert not out["correct"] and out["hallucinated"]


def test_wilson_interval_bounds() -> None:
    lo, hi = metrics.wilson_interval(24, 48)
    assert 0.35 < lo < 0.5 < hi < 0.65
    assert metrics.wilson_interval(0, 0) == (0.0, 0.0)


# ── Dataset ───────────────────────────────────────────────────────────────


def test_dataset_ids_unique_and_typed() -> None:
    ids = [i["id"] for i in DATASET]
    assert len(ids) == len(set(ids))
    assert {i["type"] for i in DATASET} == {"lexical", "paraphrase", "unanswerable"}
    assert sum(i["type"] == "unanswerable" for i in DATASET) >= 5


def test_evidence_exists_once_in_corpus() -> None:
    full = metrics.squash_ws("\n".join(CORPUS_TEXT.values()))
    for item in DATASET:
        if item["type"] == "unanswerable":
            assert not item["evidence"] and not item["facts"], item["id"]
            continue
        assert item["evidence"] and item["facts"], item["id"]
        for ev in item["evidence"]:
            assert full.count(metrics.squash_ws(ev)) == 1, (item["id"], ev)


def test_facts_are_in_the_evidence_document() -> None:
    """Cada fato esperado aparece no documento que tem a evidência."""
    for item in DATASET:
        if item["type"] == "unanswerable":
            continue
        ev = metrics.squash_ws(item["evidence"][0])
        doc = next(t for t in CORPUS_TEXT.values() if ev in metrics.squash_ws(t))
        for fact in item["facts"]:
            assert metrics.has_fact(doc, fact), (item["id"], fact)


def test_questions_do_not_trigger_broad_mode() -> None:
    pytest.importorskip("langgraph")
    pytest.importorskip("langchain_qdrant")
    import app

    for item in DATASET:
        assert not app.is_broad_query(item["question"]), item["id"]


def test_evidence_survives_chunking() -> None:
    """Cada evidência cabe inteira em algum chunk do splitter do app."""
    pytest.importorskip("langchain_text_splitters")
    pytest.importorskip("langgraph")
    pytest.importorskip("langchain_qdrant")
    from langchain_core.documents import Document

    import app

    docs = [Document(page_content=t, metadata={"source": n}) for n, t in CORPUS_TEXT.items()]
    chunks = [c.page_content for c in app._split_documents(docs)]
    for item in DATASET:
        for ev in item["evidence"]:
            assert metrics.first_relevant_rank(chunks, [ev]) is not None, (item["id"], ev)


def test_grounded_prompt_matches_generate_node() -> None:
    pytest.importorskip("langgraph")
    pytest.importorskip("langchain_qdrant")
    from langchain_core.documents import Document

    import app

    prompt = app.build_grounded_prompt("Pergunta?", [Document(page_content="trecho A")])
    assert "[1] trecho A" in prompt
    assert prompt.endswith("Question: Pergunta?")
