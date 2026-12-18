# rag-eval-kit

A small kit that measures which **retrieval setup** works best for a RAG app, using a public dataset and real numbers: accuracy (Recall, MRR, nDCG), speed (query latency, index build time) and cost.

Author: **Naman Jaiswal**. Licence: MIT.

## Why

Most RAG projects pick "BM25 or embeddings or hybrid, chunk size 512" by habit. The retrieval step decides what the LLM gets to read, so a bad choice there caps answer quality no matter which LLM you use. This kit runs the options side by side on the same questions and shows the trade-offs as numbers, so the choice rests on evidence.

## What it compares

| Setup | What it is |
|---|---|
| `bm25` | Keyword search (rank_bm25, BM25Okapi) over each full document |
| `dense-bge-small` | `BAAI/bge-small-en-v1.5` embeddings, one vector per document, cosine similarity |
| `dense-minilm` | `sentence-transformers/all-MiniLM-L6-v2` embeddings, one vector per document |
| `dense-bge-small-chunk128` | bge-small over 128-token chunks (32-token overlap); a document scores as its best chunk |
| `dense-bge-small-chunk256` | bge-small over 256-token chunks (64-token overlap) |
| `hybrid-bm25+dense-bge-small` | BM25 and bge-small top-100 lists merged with reciprocal rank fusion (RRF, c = 60) |
| `hybrid-bm25+dense-minilm` | Same, with MiniLM |

Everything runs locally on CPU: embeddings through `fastembed` (ONNX, no PyTorch), search with plain numpy. Chunk tokens are counted with tiktoken `cl100k_base`.

Metrics (binary relevance from the dataset's labels):
- **Recall@k**: share of the correct documents found in the top k.
- **MRR@10**: 1 / position of the first correct document (0 if not in the top 10).
- **nDCG@10**: ranking quality that rewards putting correct documents higher.
- **p50 / p95 latency**: time per query (embedding the query + search), in ms. One warm-up query is not timed.
- **Index build time**: chunking + embedding (or BM25 indexing) of the whole corpus. Model download/load is not counted.
- **Cost**: $0 locally. Also a *calculation* of what the same embedding tokens would cost on OpenAI's embedding API.

## Dataset

**SciFact** (BEIR version): 5,183 scientific abstracts, 300 test claims, 339 labelled (claim, evidence abstract) pairs. The task: given a scientific claim, find the abstract that supports or contradicts it.

- Source: Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020 (https://github.com/allenai/scifact). BEIR packaging: Thakur et al., 2021, downloaded from `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip`.
- Licence (from the SciFact repo's LICENSE.md): claims and evidence annotations CC BY 4.0; abstracts ODC-By 1.0.

The dataset is downloaded into `data/` on first run and is not committed.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt

python -m pytest -q                                        # metric tests
python -m rageval list                                     # list setups
python -m rageval run --dataset scifact --setups all       # full run
python -m rageval run --setups bm25,dense-minilm --max-queries 20   # quick check
```

Output: `results/results-YYYY-MM-DD.json` (every number + machine info) and `results/RESULTS.md` (tables).

## Results (real run, 2026-12-18)

Command: `python -m rageval run --dataset scifact --setups all`
Machine: Windows 11 laptop, Intel CPU, 8 logical cores, Python 3.13.7, CPU only, no GPU. The laptop was busy with other work during the run, so times are slower and noisier than on an idle machine.
Whole run: **4,070 s (about 68 min)**, almost all of it embedding the corpus.

| Setup | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms | Index build s | Vectors |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.507 | 0.728 | 0.774 | 0.619 | 0.652 | 85.7 | 257.1 | 3.7 | - |
| **dense-bge-small** | **0.587** | **0.775** | **0.840** | **0.689** | **0.721** | 18.0 | 74.3 | 1209.8 | 5183 |
| dense-minilm | 0.485 | 0.741 | 0.788 | 0.607 | 0.648 | 13.7 | 40.7 | 512.0 | 5183 |
| dense-bge-small-chunk128 | 0.568 | 0.745 | 0.824 | 0.667 | 0.702 | 11.9 | 18.6 | 1144.0 | 18168 |
| dense-bge-small-chunk256 | 0.565 | 0.766 | 0.839 | 0.677 | 0.712 | 16.3 | 25.6 | 1069.6 | 9441 |
| hybrid-bm25+dense-bge-small | 0.584 | 0.766 | 0.827 | 0.684 | 0.715 | 46.7 | 88.7 | 1213.5 | 5183 |
| hybrid-bm25+dense-minilm | 0.536 | 0.754 | 0.799 | 0.651 | 0.683 | 41.4 | 80.4 | 515.7 | 5183 |

Generation eval: **not run** (no LLM calls were made).

### Cost

Local cost for every setup: **$0**.

Calculation only, nothing was spent: the same embedding work on OpenAI's API, using tokens counted with tiktoken `cl100k_base` (whole corpus + all 300 queries) and the public standard prices from https://developers.openai.com/api/docs/pricing (checked 2026-12-18: text-embedding-3-small $0.02 / 1M tokens, text-embedding-3-large $0.13 / 1M tokens).

| Setup | Tokens embedded | text-embedding-3-small | text-embedding-3-large |
|---|---|---|---|
| dense, full documents (either model) | 1,665,861 | $0.0333 | $0.2166 |
| dense-bge-small-chunk128 | 2,081,381 | $0.0416 | $0.2706 |
| dense-bge-small-chunk256 | 1,938,373 | $0.0388 | $0.2520 |

## What I learned (from these numbers only)

1. **A small embedding model beat keyword search, but not every small model did.** bge-small reached nDCG@10 0.721 vs BM25 0.652, and Recall@1 was 0.587 vs 0.507. MiniLM (0.648) was no better than BM25 on this scientific text.
2. **Hybrid search is not a free win.** RRF lifted the weaker model a lot (MiniLM 0.648 to 0.683) but slightly lowered the stronger one (bge-small 0.721 to 0.715). Test hybrid against your best single retriever before adding it.
3. **Smaller chunks hurt here.** Whole abstracts (0.721) beat 256-token chunks (0.712) and 128-token chunks (0.702). The abstracts are short (median 298 cl100k tokens, measured on this corpus), so they already fit the model; cutting them split the evidence and made 3.5x more vectors for the 128 setting.
4. **Money is not the bottleneck at this size; compute time is.** Embedding the whole corpus would cost about $0.03 on a paid API, but took 8.5 to 20 minutes per setup on a busy laptop CPU. BM25 indexed in 3.7 s.
5. **Dense queries were faster than rank_bm25 queries here** (p50 18 ms for bge-small vs 86 ms for BM25), because rank_bm25 scores every document in pure Python while dense search is one numpy matrix product.

## Limitations

- One dataset (SciFact, scientific claims). Rankings may differ on other domains (support tickets, legal, Hindi or Telugu text).
- Latency was measured on a shared, busy laptop. Treat it as rough; for example, the hybrid rows show a lower p50 than BM25 alone even though they include a BM25 search, which shows the noise between moments of the run. Re-run on an idle machine for clean speed numbers.
- One run, no repeated trials or confidence intervals. 300 queries means small differences (around 0.01 nDCG) may not be meaningful.
- Brute-force numpy search, no ANN index (fine for 5k docs, not for millions).
- No answer generation or LLM-judge scoring yet.

## Next steps

- Add a second dataset (e.g. BEIR FiQA or NFCorpus; `nfcorpus` is already wired in `rageval/data.py`).
- Add a cross-encoder re-ranker on the top 20 and measure the accuracy-vs-latency trade.
- Optional generation eval with a local Ollama model (answer faithfulness), flag `--generate` is reserved for it. No paid API calls by default.
- Cache embeddings so re-runs skip the 20-minute embedding step.

## Project layout

```
rageval/data.py        download + load BEIR datasets
rageval/retrievers.py  BM25, dense (fastembed), chunking, RRF hybrid
rageval/metrics.py     Recall@k, MRR@10, nDCG@10, percentiles
rageval/runner.py      runs setups, times them, writes results
tests/test_metrics.py  hand-made examples for every metric
results/               real run output (JSON + markdown)
```
