"""Run every retrieval setup on a dataset, time it, score it, and write JSON + markdown results."""
from __future__ import annotations

import datetime as dt
import json
import os
import platform
import sys
import time
from pathlib import Path

from . import metrics
from .data import load
from .retrievers import BM25Retriever, DenseRetriever, HybridRetriever

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

MODELS = {
    "bge-small": "BAAI/bge-small-en-v1.5",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
}

# Public list prices used for the "what would this cost on a paid API" calculation.
# Source: https://developers.openai.com/api/docs/pricing (checked 2026-12-18), standard tier, per 1M input tokens.
PAID_PRICES_PER_1M = {
    "openai/text-embedding-3-small": 0.02,
    "openai/text-embedding-3-large": 0.13,
}

ALL_SETUPS = [
    "bm25",
    "dense-bge-small",
    "dense-minilm",
    "dense-bge-small-chunk128",
    "dense-bge-small-chunk256",
    "dense-minilm-chunk256",
    "hybrid-bm25+dense-bge-small",
    "hybrid-bm25+dense-minilm",
]


def make_base(name: str):
    if name == "bm25":
        return BM25Retriever()
    if name.startswith("dense-"):
        rest = name[len("dense-"):]
        chunk = None
        if "-chunk" in rest:
            rest, c = rest.split("-chunk")
            chunk = int(c)
        if rest not in MODELS:
            raise SystemExit(f"Unknown model in setup '{name}'")
        return DenseRetriever(MODELS[rest], rest, chunk_size=chunk)
    raise SystemExit(f"Unknown setup '{name}'")


def run(dataset: str, setups: list[str], max_queries: int | None = None, k: int = 10) -> dict:
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    started = time.perf_counter()
    ds = load(dataset, max_queries=max_queries)
    doc_ids = list(ds.corpus)
    docs = [ds.corpus[d] for d in doc_ids]
    print(f"{dataset}: {len(docs)} docs, {len(ds.queries)} test queries")

    built: dict[str, object] = {}

    def get(name: str):
        if name not in built:
            r = make_base(name)
            print(f"  building {name} ...", flush=True)
            r.build(doc_ids, docs)
            print(f"    done in {r.build_seconds:.1f}s", flush=True)
            built[name] = r
        return built[name]

    rows = []
    for setup in setups:
        if setup.startswith("hybrid-"):
            parts = [get(p) for p in setup[len("hybrid-"):].split("+")]
            r = HybridRetriever(parts)
        else:
            r = get(setup)

        qitems = list(ds.queries.items())
        r.search(qitems[0][1], k)  # warm-up call, not timed
        runs, lat_ms = {}, []
        for qid, qtext in qitems:
            t = time.perf_counter()
            runs[qid] = r.search(qtext, k)
            lat_ms.append((time.perf_counter() - t) * 1000)
        m = metrics.evaluate(runs, ds.qrels)

        uses_embeddings = bool(r.texts_embedded)
        n_dense_parts = len([p for p in getattr(r, "parts", [r]) if p.texts_embedded])
        index_tokens = sum(len(enc.encode(t)) for t in r.texts_embedded)
        query_tokens = sum(len(enc.encode(q)) for q in ds.queries.values()) * n_dense_parts
        total_tokens = index_tokens + query_tokens
        row = {
            "setup": setup,
            **{key: round(v, 4) for key, v in m.items()},
            "latency_p50_ms": round(metrics.percentile(lat_ms, 50), 2),
            "latency_p95_ms": round(metrics.percentile(lat_ms, 95), 2),
            "index_build_s": round(r.build_seconds, 2),
            "vectors": sum(getattr(p, "n_vectors", 0) for p in getattr(r, "parts", [r])),
            "local_cost_usd": 0.0,
            "embedding_tokens_cl100k": total_tokens if uses_embeddings else 0,
            "paid_api_cost_calc_usd": {
                name: round(total_tokens / 1e6 * price, 4) if uses_embeddings else 0.0
                for name, price in PAID_PRICES_PER_1M.items()
            },
        }
        print(f"  {setup}: nDCG@10={row['ndcg@10']:.3f} R@10={row['recall@10']:.3f} "
              f"p50={row['latency_p50_ms']}ms", flush=True)
        rows.append(row)

    total_s = time.perf_counter() - started
    return {
        "date": dt.date.today().isoformat(),
        "command": "python -m rageval " + " ".join(sys.argv[1:]),
        "dataset": {
            "name": dataset,
            "docs": len(docs),
            "queries": len(ds.queries),
            "relevant_pairs": sum(len(v) for v in ds.qrels.values()),
        },
        "machine": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
        },
        "k": k,
        "total_run_seconds": round(total_s, 1),
        "prices_source": "https://developers.openai.com/api/docs/pricing (checked 2026-12-18)",
        "generation_eval": "not run",
        "results": rows,
    }


def to_markdown(res: dict) -> str:
    d = res["dataset"]
    lines = [
        f"# Results: {d['name']} ({res['date']})",
        "",
        f"- Command: `{res['command']}`",
        f"- Data: {d['docs']} docs, {d['queries']} test queries, {d['relevant_pairs']} relevant pairs",
        f"- Machine: {res['machine']['os']}, {res['machine']['logical_cpus']} logical CPUs, "
        f"Python {res['machine']['python']}, CPU only",
        f"- Whole run (download skipped if cached, model load, all indexes, all queries): "
        f"{res['total_run_seconds']} s",
        f"- Generation eval: {res['generation_eval']}",
        "",
        "| Setup | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms | Index build s | Vectors |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in res["results"]:
        lines.append(
            f"| {r['setup']} | {r['recall@1']:.3f} | {r['recall@5']:.3f} | {r['recall@10']:.3f} | "
            f"{r['mrr@10']:.3f} | {r['ndcg@10']:.3f} | {r['latency_p50_ms']:.1f} | {r['latency_p95_ms']:.1f} | "
            f"{r['index_build_s']:.1f} | {r['vectors'] or '-'} |"
        )
    lines += [
        "",
        "## Cost",
        "",
        "Local cost for every setup: **$0** (runs on CPU, no API calls).",
        "",
        "Calculation only (not spent): what the same embedding work would cost on a paid API. "
        "Tokens are counted with tiktoken `cl100k_base` over every text embedded (index + all test queries). "
        f"Prices: {res['prices_source']}.",
        "",
        "| Setup | Tokens embedded | text-embedding-3-small ($0.02/1M) | text-embedding-3-large ($0.13/1M) |",
        "|---|---|---|---|",
    ]
    for r in res["results"]:
        if not r["embedding_tokens_cl100k"]:
            continue
        c = r["paid_api_cost_calc_usd"]
        lines.append(
            f"| {r['setup']} | {r['embedding_tokens_cl100k']:,} | "
            f"${c['openai/text-embedding-3-small']:.4f} | ${c['openai/text-embedding-3-large']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def save(res: dict) -> tuple[Path, Path]:
    RESULTS_DIR.mkdir(exist_ok=True)
    jpath = RESULTS_DIR / f"results-{res['date']}.json"
    mpath = RESULTS_DIR / "RESULTS.md"
    jpath.write_text(json.dumps(res, indent=2), encoding="utf-8")
    mpath.write_text(to_markdown(res), encoding="utf-8")
    return jpath, mpath
