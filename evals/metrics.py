"""Métricas determinísticas do eval com baseline (só stdlib).

Tudo aqui é comparação de texto, sem LLM-juiz: os números saem iguais em
qualquer máquina e o CI consegue testar as funções sem baixar modelo.

Convenções:
- Um chunk é **relevante** quando contém um dos trechos ``evidence`` da
  pergunta (comparação com espaços normalizados).
- Uma resposta está **correta** quando contém todos os ``facts`` da pergunta.
  Cada fato é uma lista de variantes aceitas (``["30", "trinta"]``).
- **Abstenção** é a resposta "Não sei." (e variações próximas).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence

CITATION_RE = re.compile(r"\[(\d+)\]")
_THOUSANDS_RE = re.compile(r"(?<=\d)\.(?=\d{3}(?!\d))")
_NUMBER_RE = re.compile(r"(?<![\w])\d+(?:,\d+)?(?![\w])")
_ABSTAIN_PATTERNS = (
    "nao sei",
    "nao consta",
    "nao ha informac",
    "nao encontrei",
    "nao tenho informac",
    "nao possuo informac",
    "nao e mencionad",
    "nao esta mencionad",
    "nao menciona",
    "nao informa",
    "i don't know",
    "i do not know",
)


# ── Normalização ──────────────────────────────────────────────────────────


def squash_ws(text: str) -> str:
    """Colapsa qualquer sequência de espaços em um espaço só."""
    return " ".join(text.split())


def normalize(text: str) -> str:
    """Minúsculas, sem acento, espaços colapsados e números padronizados.

    ``R$ 2.000`` vira ``r$2000``; ``10 %`` vira ``10%``. Citações ``[N]``
    são removidas pra não contarem como número da resposta.
    """
    text = CITATION_RE.sub(" ", text)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = squash_ws(text.replace("\u00a0", " ").lower())
    text = _THOUSANDS_RE.sub("", text)
    text = re.sub(r"(r\$|us\$|u\$)\s+", r"\1", text)
    text = re.sub(r"(\d)\s+%", r"\1%", text)
    return text


# ── Retrieval ─────────────────────────────────────────────────────────────


def is_relevant(chunk_text: str, evidence: Sequence[str]) -> bool:
    """True se o chunk contém algum trecho de evidência (espaços normalizados)."""
    haystack = squash_ws(chunk_text)
    return any(squash_ws(e) in haystack for e in evidence)


def first_relevant_rank(chunks: Sequence[str], evidence: Sequence[str]) -> int | None:
    """Posição (1-based) do primeiro chunk relevante, ou None."""
    for i, text in enumerate(chunks):
        if is_relevant(text, evidence):
            return i + 1
    return None


def retrieval_scores(chunks: Sequence[str], evidence: Sequence[str], k: int = 5) -> dict:
    """hit@1, recall@k e reciprocal rank (MRR@10) de uma lista ranqueada."""
    rank = first_relevant_rank(chunks[:10], evidence)
    return {
        "rank": rank,
        "hit@1": float(rank == 1),
        f"recall@{k}": float(rank is not None and rank <= k),
        "rr@10": 1.0 / rank if rank else 0.0,
    }


# ── Respostas ─────────────────────────────────────────────────────────────


def has_fact(answer: str, variants: Sequence[str]) -> bool:
    """True se alguma variante aparece como termo inteiro na resposta."""
    norm = normalize(answer)
    for v in variants:
        pattern = r"(?<![\w])" + re.escape(normalize(v)) + r"(?![\w])"
        if re.search(pattern, norm):
            return True
    return False


def fact_recall(answer: str, facts: Sequence[Sequence[str]]) -> float:
    """Fração dos fatos esperados presentes na resposta."""
    if not facts:
        return 0.0
    return sum(has_fact(answer, f) for f in facts) / len(facts)


def is_abstention(answer: str) -> bool:
    norm = normalize(answer)
    return any(p in norm for p in _ABSTAIN_PATTERNS)


def cited_ids(answer: str) -> list[int]:
    seen: list[int] = []
    for m in CITATION_RE.finditer(answer):
        n = int(m.group(1))
        if n not in seen:
            seen.append(n)
    return seen


def numbers_in(text: str) -> set[str]:
    return set(_NUMBER_RE.findall(normalize(text)))


def unsupported_numbers(answer: str, context: Sequence[str], question: str = "") -> set[str]:
    """Números da resposta que não aparecem no contexto nem na pergunta."""
    allowed = numbers_in(" ".join(context)) | numbers_in(question)
    return numbers_in(answer) - allowed


def score_answer(
    answer: str,
    facts: Sequence[Sequence[str]],
    answerable: bool,
    context: Sequence[str] | None = None,
    evidence: Sequence[str] = (),
    question: str = "",
) -> dict:
    """Pontua uma resposta. ``context=None`` significa sem retrieval (closed-book)."""
    abstained = is_abstention(answer)
    if answerable:
        correct = fact_recall(answer, facts) == 1.0
        hallucinated = not correct and not abstained
    else:
        correct = abstained
        hallucinated = not abstained

    out: dict = {
        "correct": correct,
        "fact_recall": fact_recall(answer, facts) if answerable else None,
        "abstained": abstained,
        "hallucinated": hallucinated,
    }
    if context is None:
        return out

    ids = cited_ids(answer)
    valid = [i for i in ids if 1 <= i <= len(context)]
    relevant = [i for i in valid if evidence and is_relevant(context[i - 1], evidence)]
    out.update(
        {
            "citations": ids,
            "invalid_citations": len(ids) - len(valid),
            "citation_precision": (len(relevant) / len(ids)) if ids and answerable else None,
            "unsupported_numbers": sorted(unsupported_numbers(answer, context, question))
            if not abstained
            else [],
        }
    )
    return out


# ── Agregação ─────────────────────────────────────────────────────────────


def mean(values: Sequence[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalo de confiança de Wilson (95%) pra uma proporção."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))
