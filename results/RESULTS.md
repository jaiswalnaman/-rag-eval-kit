# Results: scifact (2026-12-18)

- Command: `python -m rageval run --dataset scifact --setups all`
- Data: 5183 docs, 300 test queries, 339 relevant pairs
- Machine: Windows-11-10.0.26300-SP0, 8 logical CPUs, Python 3.13.7, CPU only
- Whole run (download skipped if cached, model load, all indexes, all queries): 4070.4 s
- Generation eval: not run

| Setup | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms | Index build s | Vectors |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.507 | 0.728 | 0.774 | 0.619 | 0.652 | 85.7 | 257.1 | 3.7 | - |
| dense-bge-small | 0.587 | 0.775 | 0.840 | 0.689 | 0.721 | 18.0 | 74.3 | 1209.8 | 5183 |
| dense-minilm | 0.485 | 0.741 | 0.788 | 0.607 | 0.648 | 13.7 | 40.7 | 512.0 | 5183 |
| dense-bge-small-chunk128 | 0.568 | 0.745 | 0.824 | 0.667 | 0.702 | 11.9 | 18.6 | 1144.0 | 18168 |
| dense-bge-small-chunk256 | 0.565 | 0.766 | 0.839 | 0.677 | 0.712 | 16.3 | 25.6 | 1069.6 | 9441 |
| hybrid-bm25+dense-bge-small | 0.584 | 0.766 | 0.827 | 0.684 | 0.715 | 46.7 | 88.7 | 1213.5 | 5183 |
| hybrid-bm25+dense-minilm | 0.536 | 0.754 | 0.799 | 0.651 | 0.683 | 41.4 | 80.4 | 515.7 | 5183 |

## Cost

Local cost for every setup: **$0** (runs on CPU, no API calls).

Calculation only (not spent): what the same embedding work would cost on a paid API. Tokens are counted with tiktoken `cl100k_base` over every text embedded (index + all test queries). Prices: https://developers.openai.com/api/docs/pricing (checked 2026-12-18).

| Setup | Tokens embedded | text-embedding-3-small ($0.02/1M) | text-embedding-3-large ($0.13/1M) |
|---|---|---|---|
| dense-bge-small | 1,665,861 | $0.0333 | $0.2166 |
| dense-minilm | 1,665,861 | $0.0333 | $0.2166 |
| dense-bge-small-chunk128 | 2,081,381 | $0.0416 | $0.2706 |
| dense-bge-small-chunk256 | 1,938,373 | $0.0388 | $0.2520 |
| hybrid-bm25+dense-bge-small | 1,665,861 | $0.0333 | $0.2166 |
| hybrid-bm25+dense-minilm | 1,665,861 | $0.0333 | $0.2166 |
