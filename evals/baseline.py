"""Eval do rag-chatbot contra baselines medidos.

Compara, no mesmo dataset rotulado (``evals/baseline_dataset.json``) e no
mesmo corpus (``evals/corpus/``, manual de uma empresa fictícia):

Retrieval (sem LLM, determinístico):
  - ``bm25``          — só palavra-chave
  - ``semantic``      — só embeddings (multilingual-e5-small)
  - ``hybrid``        — BM25 + semântico via RRF
  - ``hybrid_rerank`` — RRF + cross-encoder FlashRank (o pipeline do app)

Geração (mesmo LLM, mesmo prompt do app):
  - ``closed_book``   — o LLM responde sem contexto nenhum (baseline sem RAG)
  - ``semantic``, ``hybrid``, ``hybrid_rerank`` — o LLM recebe o contexto
    de cada variante de retrieval

Gerador padrão: ``Qwen/Qwen2.5-1.5B-Instruct`` rodando local em CPU, de graça
e sem chave. Com ``--generator app`` usa o provider do ``.env``
(``LLM_PROVIDER``), por exemplo o free tier do Groq.

Uso:
    python -m evals.baseline                    # retrieval + geração
    python -m evals.baseline --retrieval-only   # só retrieval, ~1 min
    python -m evals.baseline --limit 5          # teste rápido

Saída: ``evals/results/baseline.json`` (por pergunta) e
``evals/results/RESULTS.md`` (tabelas).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from evals import metrics

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
DATASET_PATH = ROOT / "baseline_dataset.json"
DEFAULT_OUT = ROOT / "results"

RETRIEVAL_VARIANTS = ("bm25", "semantic", "hybrid", "hybrid_rerank")
GENERATION_CONFIGS = ("closed_book", "semantic", "hybrid", "hybrid_rerank")
CONTEXT_K = 5
DEFAULT_LOCAL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

LABELS = {
    "bm25": "Só BM25",
    "semantic": "Só semântica",
    "hybrid": "Híbrida (BM25 + semântica, RRF)",
    "hybrid_rerank": "Híbrida + re-rank (pipeline do app)",
    "closed_book": "LLM sem retrieval",
}

CLOSED_BOOK_PROMPT = (
    "Answer the question about the company Rota Clara Logística.\n"
    "Answer in the same language as the question, in one or two sentences.\n"
    'If you do not know the answer, reply only with "Não sei."\n\n'
    "Question: {query}"
)


# ── Dados ────────────────────────────────────────────────────────────────


def load_dataset(path: Path = DATASET_PATH) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def corpus_paths() -> list[Path]:
    return sorted(CORPUS_DIR.glob("*.md"))


# ── Retrieval ────────────────────────────────────────────────────────────


def run_retrieval(dataset: list[dict]) -> dict[str, dict[str, dict]]:
    """Roda as 4 variantes de retrieval e devolve, por pergunta e variante,
    o ranking completo (pra métricas) e o contexto que o LLM receberia."""
    import app

    docs = app.load_documents_from_files([str(p) for p in corpus_paths()])
    semantic_r, bm25_r, chunks = app.build_retrievers(docs, collection_name="eval", qdrant_url="")
    print(f"corpus: {len(docs)} documentos, {len(chunks)} chunks")

    out: dict[str, dict[str, dict]] = {}
    for item in dataset:
        q = item["question"]
        semantic = semantic_r.invoke(q)  # type: ignore[attr-defined]
        keyword = bm25_r.invoke(q)
        hybrid = app.reciprocal_rank_fusion([semantic, keyword])

        t0 = time.perf_counter()
        full_rerank = app.rerank(q, hybrid, top_n=len(hybrid))
        rerank_ms = (time.perf_counter() - t0) * 1000
        fell_back = all(score == 0.0 for _, score in full_rerank)
        rerank_ranking = [d for d, _ in full_rerank]
        # Mesmo contexto que o nó rerank do app entrega ao LLM: top-5 quando o
        # cross-encoder está confiante, a fusão inteira quando ele desiste.
        rerank_context = rerank_ranking if fell_back else rerank_ranking[:CONTEXT_K]

        variants = {
            "bm25": (keyword, keyword[:CONTEXT_K]),
            "semantic": (semantic, semantic[:CONTEXT_K]),
            "hybrid": (hybrid, hybrid[:CONTEXT_K]),
            "hybrid_rerank": (rerank_ranking, rerank_context),
        }
        out[item["id"]] = {
            name: {
                "ranking": [d.page_content for d in ranking],
                "context": [d.page_content for d in context],
                "sources": [Path(d.metadata.get("source", "")).name for d in context],
                **(
                    {"rerank_fallback": fell_back, "rerank_ms": rerank_ms}
                    if name == "hybrid_rerank"
                    else {}
                ),
            }
            for name, (ranking, context) in variants.items()
        }
    return out


def score_retrieval(dataset: list[dict], retrieved: dict[str, dict[str, dict]]) -> dict:
    per_question: dict[str, dict] = {}
    for item in dataset:
        if item["type"] == "unanswerable":
            continue
        per_question[item["id"]] = {}
        for name in RETRIEVAL_VARIANTS:
            r = retrieved[item["id"]][name]
            scores = metrics.retrieval_scores(r["ranking"], item["evidence"], k=CONTEXT_K)
            scores["context_recall"] = float(
                metrics.first_relevant_rank(r["context"], item["evidence"]) is not None
            )
            scores["context_chunks"] = len(r["context"])
            per_question[item["id"]][name] = scores

    summary: dict[str, dict] = {}
    types = sorted({i["type"] for i in dataset if i["type"] != "unanswerable"})
    for name in RETRIEVAL_VARIANTS:
        rows = [per_question[qid][name] for qid in per_question]
        summary[name] = {
            "n": len(rows),
            "hit@1": metrics.mean([r["hit@1"] for r in rows]),
            f"recall@{CONTEXT_K}": metrics.mean([r[f"recall@{CONTEXT_K}"] for r in rows]),
            "mrr@10": metrics.mean([r["rr@10"] for r in rows]),
            "context_recall": metrics.mean([r["context_recall"] for r in rows]),
            "avg_context_chunks": metrics.mean([r["context_chunks"] for r in rows]),
            "by_type": {
                t: metrics.mean(
                    [
                        per_question[i["id"]][name][f"recall@{CONTEXT_K}"]
                        for i in dataset
                        if i["type"] == t
                    ]
                )
                for t in types
            },
        }
    fallbacks = [retrieved[i["id"]]["hybrid_rerank"]["rerank_fallback"] for i in dataset]
    summary["hybrid_rerank"]["rerank_fallback_rate"] = sum(fallbacks) / len(fallbacks)
    return {"summary": summary, "per_question": per_question}


# ── Geração ──────────────────────────────────────────────────────────────


def build_local_generator(model_id: str, max_new_tokens: int) -> Callable[[str], str]:
    """LLM local via transformers, greedy (determinístico), em CPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(0)
    torch.set_num_threads(os.cpu_count() or 2)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    model.eval()

    def generate(prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt")
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = output[0][inputs["input_ids"].shape[1] :]
        return str(tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()

    return generate


def build_app_generator(sleep_s: float) -> Callable[[str], str]:
    """Usa o mesmo provider do app (``LLM_PROVIDER`` no .env)."""
    from langchain_core.messages import HumanMessage

    import app

    llm = app.build_llm()

    def generate(prompt: str) -> str:
        response = llm.invoke([HumanMessage(content=prompt)])
        if sleep_s:
            time.sleep(sleep_s)
        return app._coerce_content_to_str(response.content).strip()

    return generate


def run_generation(
    dataset: list[dict],
    retrieved: dict[str, dict[str, dict]],
    generate: Callable[[str], str],
    configs: Sequence[str],
) -> dict:
    from langchain_core.documents import Document

    import app

    per_question: dict[str, dict] = {}
    total = len(dataset) * len(configs)
    done = 0
    for item in dataset:
        q = item["question"]
        answerable = item["type"] != "unanswerable"
        per_question[item["id"]] = {}
        for cfg in configs:
            context: list[str] | None
            if cfg == "closed_book":
                context = None
                prompt = CLOSED_BOOK_PROMPT.format(query=q)
            else:
                context = retrieved[item["id"]][cfg]["context"]
                prompt = app.build_grounded_prompt(q, [Document(page_content=c) for c in context])
            t0 = time.perf_counter()
            answer = generate(prompt)
            latency = time.perf_counter() - t0
            scores = metrics.score_answer(
                answer,
                item["facts"],
                answerable,
                context=context,
                evidence=item["evidence"],
                question=q,
            )
            per_question[item["id"]][cfg] = {
                "answer": answer,
                "latency_s": round(latency, 2),
                **scores,
            }
            done += 1
            mark = "ok" if scores["correct"] else "--"
            print(
                f"[{done}/{total}] {item['id']} {cfg:<14} {mark} {latency:5.1f}s  {answer[:70]!r}"
            )
            sys.stdout.flush()

    summary: dict[str, dict] = {}
    for cfg in configs:
        rows = [(i, per_question[i["id"]][cfg]) for i in dataset]
        ans = [r for i, r in rows if i["type"] != "unanswerable"]
        unans = [r for i, r in rows if i["type"] == "unanswerable"]
        n_correct = sum(r["correct"] for r in ans)
        lo, hi = metrics.wilson_interval(n_correct, len(ans))
        entry: dict = {
            "n_answerable": len(ans),
            "n_unanswerable": len(unans),
            "accuracy": n_correct / len(ans) if ans else None,
            "accuracy_ci95": [round(lo, 3), round(hi, 3)],
            "fact_recall": metrics.mean([r["fact_recall"] for r in ans]),
            "false_abstention": metrics.mean(
                [float(r["abstained"] and not r["correct"]) for r in ans]
            ),
            "abstention_on_unanswerable": metrics.mean([float(r["abstained"]) for r in unans]),
            "hallucination_rate": metrics.mean([float(r["hallucinated"]) for _, r in rows]),
            "avg_latency_s": metrics.mean([r["latency_s"] for _, r in rows]),
        }
        if cfg != "closed_book":
            answered = [r for r in ans if not r["abstained"]]
            entry["citation_precision"] = metrics.mean([r["citation_precision"] for r in answered])
            entry["answers_with_citation"] = metrics.mean(
                [float(bool(r["citations"])) for r in answered]
            )
            entry["unsupported_number_rate"] = metrics.mean(
                [float(bool(r["unsupported_numbers"])) for _, r in rows if not r["abstained"]]
            )
        summary[cfg] = entry
    return {"summary": summary, "per_question": per_question}


# ── Relatório ────────────────────────────────────────────────────────────


def _pct(v: float | None) -> str:
    return "—" if v is None else f"{v * 100:.0f}%"


def render_markdown(report: dict) -> str:
    meta = report["meta"]
    lines = [
        "# Eval com baseline",
        "",
        f"Gerado em {meta['date']} (commit `{meta['commit']}`), "
        f"{meta['n_answerable']} perguntas com resposta e {meta['n_unanswerable']} sem resposta "
        "no corpus. Corpus: manual de uma empresa fictícia (`evals/corpus/`), então o LLM "
        "não tem como saber as respostas de cabeça.",
        "",
        f"Embeddings `{meta['embedding_model']}`, re-rank `{meta['reranker_model']}`, "
        f"contexto top-{CONTEXT_K}.",
        "",
        "## Retrieval",
        "",
        "| Variante | Hit@1 | Recall@5 | MRR@10 | Recall@5 (perguntas com código/nome) | Recall@5 (paráfrases) | Chunks no contexto |",
        "|---|---|---|---|---|---|---|",
    ]
    rsum = report["retrieval"]["summary"]
    for name in RETRIEVAL_VARIANTS:
        s = rsum[name]
        lines.append(
            f"| {LABELS[name]} | {_pct(s['hit@1'])} | {_pct(s[f'recall@{CONTEXT_K}'])} | "
            f"{s['mrr@10']:.3f} | {_pct(s['by_type'].get('lexical'))} | "
            f"{_pct(s['by_type'].get('paraphrase'))} | {s['avg_context_chunks']:.1f} |"
        )
    fb = rsum["hybrid_rerank"]["rerank_fallback_rate"]
    lines += [
        "",
        f"O re-rank desistiu (score abaixo de 0,5) em {_pct(fb)} das perguntas e, nesses "
        "casos, o app manda a fusão inteira pro LLM em vez do top-5.",
    ]

    gen = report.get("generation")
    if gen:
        lines += [
            "",
            f"## Geração (LLM `{meta['generator']}`)",
            "",
            "| Config | Acerto | IC 95% | Alucinação | Abstém quando não há resposta | Abstém à toa | Precisão de citação | Número sem suporte no contexto | Latência média |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for cfg, s in gen["summary"].items():
            ci = s["accuracy_ci95"]
            lines.append(
                f"| {LABELS[cfg]} | {_pct(s['accuracy'])} | {_pct(ci[0])}–{_pct(ci[1])} | "
                f"{_pct(s['hallucination_rate'])} | {_pct(s['abstention_on_unanswerable'])} | "
                f"{_pct(s['false_abstention'])} | {_pct(s.get('citation_precision'))} | "
                f"{_pct(s.get('unsupported_number_rate'))} | {s['avg_latency_s']:.1f}s |"
            )
        lines += [
            "",
            "Como ler:",
            "",
            "- **Acerto**: a resposta traz todos os fatos esperados (comparação de texto, sem LLM-juiz).",
            '- **Alucinação**: respondeu algo errado em vez de dizer "Não sei", contando as perguntas sem resposta.',
            "- **Precisão de citação**: das citações `[N]`, quantas apontam pro trecho que tem a resposta.",
            "- **Número sem suporte**: respostas com algum número que não está no contexto recebido (proxy de fidelidade).",
        ]
    return "\n".join(lines) + "\n"


# ── CLI ──────────────────────────────────────────────────────────────────


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: Sequence[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="usa só as N primeiras perguntas")
    parser.add_argument("--configs", default=",".join(GENERATION_CONFIGS))
    parser.add_argument("--generator", choices=("local", "app"), default="local")
    parser.add_argument("--model", default=os.getenv("EVAL_LOCAL_MODEL", DEFAULT_LOCAL_MODEL))
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--sleep", type=float, default=0.0, help="pausa entre chamadas (free tier)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    import app

    dataset = load_dataset()
    if args.limit:
        dataset = dataset[: args.limit]

    retrieved = run_retrieval(dataset)
    report: dict = {
        "meta": {
            "date": datetime.now(UTC).strftime("%Y-%m-%d"),
            "commit": _git_commit(),
            "n_answerable": sum(i["type"] != "unanswerable" for i in dataset),
            "n_unanswerable": sum(i["type"] == "unanswerable" for i in dataset),
            "embedding_model": os.getenv("EMBEDDING_MODEL", app.DEFAULT_EMBEDDING_MODEL),
            "reranker_model": os.getenv("RERANKER_MODEL", app.DEFAULT_RERANKER_MODEL),
            "context_k": CONTEXT_K,
        },
        "retrieval": score_retrieval(dataset, retrieved),
    }

    if not args.retrieval_only:
        configs = [c.strip() for c in args.configs.split(",") if c.strip()]
        unknown = set(configs) - set(GENERATION_CONFIGS)
        if unknown:
            raise SystemExit(f"config desconhecida: {sorted(unknown)}")
        if args.generator == "local":
            generate = build_local_generator(args.model, args.max_new_tokens)
            report["meta"]["generator"] = args.model
        else:
            generate = build_app_generator(args.sleep)
            report["meta"]["generator"] = f"app:{os.getenv('LLM_PROVIDER', 'openai')}"
        report["generation"] = run_generation(dataset, retrieved, generate, configs)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "baseline.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    md = render_markdown(report)
    (args.out / "RESULTS.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    return report


if __name__ == "__main__":
    main()
