"""Download and load BEIR-format datasets (corpus.jsonl, queries.jsonl, qrels/test.tsv)."""
from __future__ import annotations

import csv
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Public BEIR mirror (Thakur et al., 2021). SciFact: 5,183 abstracts, 300 test queries.
DATASETS = {
    "scifact": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
    "nfcorpus": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip",
}


@dataclass
class Dataset:
    name: str
    corpus: dict[str, str]          # doc id -> "title. text"
    queries: dict[str, str]         # query id -> text (only queries that have test qrels)
    qrels: dict[str, set[str]]      # query id -> relevant doc ids


def download(name: str) -> Path:
    if name not in DATASETS:
        raise SystemExit(f"Unknown dataset '{name}'. Known: {', '.join(DATASETS)}")
    folder = DATA_DIR / name
    if (folder / "corpus.jsonl").exists():
        return folder
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zpath = DATA_DIR / f"{name}.zip"
    print(f"Downloading {DATASETS[name]} ...")
    urllib.request.urlretrieve(DATASETS[name], zpath)
    with zipfile.ZipFile(zpath) as z:
        for member in z.namelist():
            # only extract plain files inside the dataset folder
            if member.startswith(f"{name}/") and ".." not in member:
                z.extract(member, DATA_DIR)
    return folder


def load(name: str, split: str = "test", max_queries: int | None = None) -> Dataset:
    folder = download(name)
    corpus: dict[str, str] = {}
    with open(folder / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            title = (d.get("title") or "").strip()
            text = (d.get("text") or "").strip()
            corpus[str(d["_id"])] = f"{title}. {text}" if title else text

    qrels: dict[str, set[str]] = {}
    with open(folder / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)  # header
        for qid, did, score in reader:
            if int(score) > 0:
                qrels.setdefault(str(qid), set()).add(str(did))

    queries: dict[str, str] = {}
    with open(folder / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            if str(q["_id"]) in qrels:
                queries[str(q["_id"])] = q["text"]

    qids = sorted(queries, key=lambda x: int(x) if x.isdigit() else x)
    if max_queries:
        qids = qids[:max_queries]
    queries = {q: queries[q] for q in qids}
    qrels = {q: qrels[q] for q in qids}
    return Dataset(name, corpus, queries, qrels)
