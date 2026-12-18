# RAG Eval Kit (Naman Jaiswal)

An open-source Python kit that benchmarks RAG retrieval setups (BM25, two embedding models, chunk sizes, hybrid RRF) on the public SciFact dataset (5,183 abstracts, 300 test queries).
It reports accuracy (Recall@1/5/10, MRR@10, nDCG@10), query latency (p50/p95), index build time and cost, so the retrieval choice rests on measured numbers.
Runs fully on a laptop CPU at $0, with a calculated paid-API cost for comparison. One command, tested metric code.

**Results (real run, 18 Dec 2026, laptop CPU):**
- bge-small embeddings beat BM25 keyword search: nDCG@10 **0.721 vs 0.652**, Recall@1 **0.587 vs 0.507**.
- Hybrid BM25 + embeddings (RRF) lifted the weaker MiniLM model from **0.648 to 0.683** nDCG@10, but did not beat bge-small alone (**0.715 vs 0.721**).
- Whole abstracts beat chunking: nDCG@10 **0.721** (full) vs **0.712** (256-token chunks) vs **0.702** (128-token chunks); embedding the corpus would cost about **$0.03** on OpenAI text-embedding-3-small (calculated, not spent).

**Stack:** Python 3.13, fastembed (ONNX), BAAI/bge-small-en-v1.5, all-MiniLM-L6-v2, rank_bm25, numpy, tiktoken, pytest. MIT licence.
