"""Retrievers: BM25, dense (fastembed, ONNX on CPU), and hybrid via reciprocal rank fusion."""
from __future__ import annotations

import re
import time
from typing import Protocol

import numpy as np

TOKEN_RE = re.compile(r"\w+")


def bm25_tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class Retriever(Protocol):
    name: str
    build_seconds: float
    texts_embedded: list[str]  # what was sent to an embedding model (for the cost calculation)

    def build(self, doc_ids: list[str], docs: list[str]) -> None: ...
    def search(self, query: str, k: int) -> list[str]: ...


class BM25Retriever:
    def __init__(self) -> None:
        self.name = "bm25"
        self.build_seconds = 0.0
        self.texts_embedded: list[str] = []

    def build(self, doc_ids: list[str], docs: list[str]) -> None:
        from rank_bm25 import BM25Okapi

        t = time.perf_counter()
        self.doc_ids = doc_ids
        self.bm25 = BM25Okapi([bm25_tokenize(d) for d in docs])
        self.build_seconds = time.perf_counter() - t

    def search(self, query: str, k: int) -> list[str]:
        scores = self.bm25.get_scores(bm25_tokenize(query))
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [self.doc_ids[i] for i in top]


def chunk_tokens(text: str, size: int, overlap: int, enc) -> list[str]:
    """Split text into windows of `size` tokens (tiktoken cl100k_base) with `overlap` tokens shared."""
    toks = enc.encode(text)
    if len(toks) <= size:
        return [text]
    step = size - overlap
    out = []
    for start in range(0, len(toks), step):
        out.append(enc.decode(toks[start : start + size]))
        if start + size >= len(toks):
            break
    return out


class DenseRetriever:
    """Cosine similarity over normalised fastembed vectors, brute force with numpy.

    chunk_size=None embeds each whole document (the model truncates long ones at its max length).
    With chunk_size set, each doc is split into token windows and a doc's score is its best chunk.
    """

    def __init__(self, model_name: str, short: str, chunk_size: int | None = None, batch_size: int = 32):
        self.model_name = model_name
        self.chunk_size = chunk_size
        self.batch_size = batch_size
        self.name = f"dense-{short}" + (f"-chunk{chunk_size}" if chunk_size else "")
        self.build_seconds = 0.0
        self.texts_embedded: list[str] = []
        self.n_vectors = 0

    def build(self, doc_ids: list[str], docs: list[str]) -> None:
        from fastembed import TextEmbedding

        # Model download/load is not counted in build time; only chunking + embedding is.
        self.model = TextEmbedding(self.model_name)
        t = time.perf_counter()
        self.doc_ids = doc_ids
        if self.chunk_size:
            import tiktoken

            enc = tiktoken.get_encoding("cl100k_base")
            overlap = self.chunk_size // 4
            texts, owner = [], []
            for i, d in enumerate(docs):
                for c in chunk_tokens(d, self.chunk_size, overlap, enc):
                    texts.append(c)
                    owner.append(i)
        else:
            texts, owner = list(docs), list(range(len(docs)))
        # Embed in length order so each batch pads to similar lengths (less wasted compute), then restore order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_vecs = np.array(
            list(self.model.passage_embed([texts[i] for i in order], batch_size=self.batch_size)), dtype=np.float32
        )
        vecs = np.empty_like(sorted_vecs)
        vecs[order] = sorted_vecs
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        self.vecs = vecs
        self.owner = np.array(owner)
        self.n_vectors = len(texts)
        self.texts_embedded = texts
        self.build_seconds = time.perf_counter() - t

    def search(self, query: str, k: int) -> list[str]:
        q = np.array(next(iter(self.model.query_embed([query]))), dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-12
        chunk_scores = self.vecs @ q
        if self.chunk_size:
            scores = np.full(len(self.doc_ids), -np.inf, dtype=np.float32)
            np.maximum.at(scores, self.owner, chunk_scores)
        else:
            scores = chunk_scores
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [self.doc_ids[i] for i in top]


def rrf(rankings: list[list[str]], k: int, c: int = 60) -> list[str]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (c + rank). Rank starts at 1."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for r, d in enumerate(ranking, start=1):
            scores[d] = scores.get(d, 0.0) + 1.0 / (c + r)
    return sorted(scores, key=lambda d: (-scores[d], d))[:k]


class HybridRetriever:
    """BM25 + dense, fused with RRF over each one's top `depth` results. Reuses already-built parts."""

    def __init__(self, parts: list, depth: int = 100):
        self.parts = parts
        self.depth = depth
        self.name = "hybrid-" + "+".join(p.name for p in parts)
        self.texts_embedded = [t for p in parts for t in p.texts_embedded]

    @property
    def build_seconds(self) -> float:
        return sum(p.build_seconds for p in self.parts)

    def build(self, doc_ids, docs) -> None:  # parts are built already
        pass

    def search(self, query: str, k: int) -> list[str]:
        return rrf([p.search(query, self.depth) for p in self.parts], k)
