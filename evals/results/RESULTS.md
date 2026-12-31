# Eval com baseline

Gerado em 2026-12-31 (código do commit `32bbbd8`, rodado no CI do PR #41), 48 perguntas com resposta e 8 sem resposta no corpus. Corpus: manual de uma empresa fictícia (`evals/corpus/`), então o LLM não tem como saber as respostas de cabeça.

Embeddings `intfloat/multilingual-e5-small`, re-rank `ms-marco-MiniLM-L-12-v2`, contexto top-5.

## Retrieval

| Variante | Hit@1 | Recall@5 | MRR@10 | Recall@5 (perguntas com código/nome) | Recall@5 (paráfrases) | Chunks no contexto |
|---|---|---|---|---|---|---|
| Só BM25 | 69% | 77% | 0.722 | 89% | 74% | 5.0 |
| Só semântica | 94% | 100% | 0.969 | 100% | 100% | 5.0 |
| Híbrida (BM25 + semântica, RRF) | 73% | 98% | 0.827 | 100% | 97% | 5.0 |
| Híbrida + re-rank (pipeline do app) | 90% | 100% | 0.938 | 100% | 100% | 6.7 |

O re-rank desistiu (score abaixo de 0,5) em 23% das perguntas e, nesses casos, o app manda a fusão inteira pro LLM em vez do top-5.

## Geração (LLM `Qwen/Qwen2.5-1.5B-Instruct`)

| Config | Acerto | IC 95% | Alucinação | Abstém quando não há resposta | Abstém à toa | Precisão de citação | Número sem suporte no contexto | Latência média |
|---|---|---|---|---|---|---|---|---|
| LLM sem retrieval | 0% | 0%–7% | 0% | 100% | 100% | — | — | 2.8s |
| Só semântica | 92% | 80%–97% | 5% | 100% | 2% | 100% | 0% | 18.0s |
| Híbrida (BM25 + semântica, RRF) | 88% | 75%–94% | 5% | 100% | 6% | 100% | 0% | 18.7s |
| Híbrida + re-rank (pipeline do app) | 90% | 78%–96% | 7% | 100% | 2% | 97% | 2% | 19.9s |

Como ler:

- **Acerto**: a resposta traz todos os fatos esperados (comparação de texto, sem LLM-juiz).
- **Alucinação**: respondeu algo errado em vez de dizer "Não sei", contando as perguntas sem resposta.
- **Precisão de citação**: das citações `[N]`, quantas apontam pro trecho que tem a resposta.
- **Número sem suporte**: respostas com algum número que não está no contexto recebido (proxy de fidelidade).
