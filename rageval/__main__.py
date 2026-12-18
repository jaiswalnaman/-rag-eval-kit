"""CLI: python -m rageval run --dataset scifact --setups all"""
from __future__ import annotations

import argparse

from .runner import ALL_SETUPS, run, save


def main() -> None:
    p = argparse.ArgumentParser(prog="rageval", description="Compare RAG retrieval setups on a public dataset.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the evaluation")
    r.add_argument("--dataset", default="scifact", help="scifact (default) or nfcorpus")
    r.add_argument("--setups", default="all", help="'all' or a comma list, e.g. bm25,dense-bge-small")
    r.add_argument("--max-queries", type=int, default=None, help="use only the first N test queries (quick check)")
    r.add_argument("--generate", action="store_true",
                   help="reserved: answer-generation eval is not implemented; the run records 'not run'")
    sub.add_parser("list", help="list available setups")
    a = p.parse_args()

    if a.cmd == "list":
        print("\n".join(ALL_SETUPS))
        return
    setups = ALL_SETUPS if a.setups == "all" else [s.strip() for s in a.setups.split(",") if s.strip()]
    if a.generate:
        print("Generation eval not run: not implemented in this version (no paid API calls are made).")
    res = run(a.dataset, setups, max_queries=a.max_queries)
    jpath, mpath = save(res)
    print(f"Wrote {jpath}\nWrote {mpath}\nTotal {res['total_run_seconds']} s")


if __name__ == "__main__":
    main()
