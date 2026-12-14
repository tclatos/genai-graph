"""Hybrid search over evidence records: BM25 + embeddings, fused with Reciprocal Rank Fusion.

Lexical search finds exact figures and identifiers ("30/month", "IPAM"); vector
search finds paraphrases and cross-language matches ("who owns the data centre"
→ "service provider ... owns the contract with DC provider"). Neither is reliable
alone, so both rank the same small records and RRF merges the two rankings.

Embeddings are cached on disk by record-text hash, so re-indexing an unchanged
corpus costs nothing.

Example:
    ```python
    index = RecordIndex(records, embeddings=get_embeddings(), cache_path=Path("emb.npz"))
    hits = index.search("on-site ticket volume per month", k=5, mode="hybrid")
    ```
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np
from langchain_core.embeddings import Embeddings
from loguru import logger
from pydantic import BaseModel

from genai_graph.evidence.models import EvidenceRecord

SearchMode = Literal["bm25", "vector", "hybrid"]
RRF_K = 60
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


class SearchHit(BaseModel):
    """A ranked record with its fused score."""

    record_id: str
    score: float
    rank: int


def tokenize(text: str) -> list[str]:
    """Lowercase Unicode word tokens (works for Finnish, German, French...)."""
    return _TOKEN_RE.findall(text.lower())


def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fuse ranked ID lists with Reciprocal Rank Fusion: score = Σ 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, 1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class _Bm25:
    """Minimal Okapi BM25 (k1=1.5, b=0.75)."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avg_len = (sum(self.lengths) / len(docs)) if docs else 1.0
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        out: list[float] = []
        for tf, length in zip(self.tfs, self.lengths, strict=True):
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1.0))
            for term in query:
                f = tf.get(term)
                if f:
                    s += self.idf[term] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out


def _text_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:20]


class RecordIndex:
    """BM25 and (optional) vector index over a fixed list of records."""

    def __init__(
        self,
        records: list[EvidenceRecord],
        embeddings: Embeddings | None = None,
        cache_path: Path | None = None,
        batch_size: int = 64,
    ) -> None:
        self.records = records
        self._bm25 = _Bm25([tokenize(r.text) for r in records])
        self._embeddings = embeddings
        self._matrix: np.ndarray | None = None
        if embeddings is not None and records:
            self._matrix = self._embed_records(embeddings, cache_path, batch_size)

    @property
    def has_vectors(self) -> bool:
        return self._matrix is not None

    def _embed_records(self, embeddings: Embeddings, cache_path: Path | None, batch_size: int) -> np.ndarray:
        cache: dict[str, np.ndarray] = {}
        if cache_path and cache_path.exists():
            with np.load(cache_path) as data:
                cache = {k: data[k] for k in data.files}
        keys = [_text_key(r.text) for r in self.records]
        missing = [(k, r.text) for k, r in zip(keys, self.records, strict=True) if k not in cache]
        missing = list(dict(missing).items())
        if missing:
            logger.info("Embedding {} new record(s) ({} cached)", len(missing), len(keys) - len(missing))
            for start in range(0, len(missing), batch_size):
                chunk = missing[start : start + batch_size]
                vectors = embeddings.embed_documents([t for _, t in chunk])
                for (key, _), vec in zip(chunk, vectors, strict=True):
                    cache[key] = np.asarray(vec, dtype=np.float32)
            if cache_path:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache_path, **cache)  # ty: ignore[invalid-argument-type]
        matrix = np.stack([cache[k] for k in keys])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0, 1.0, norms)

    def bm25_ranking(self, query: str, limit: int) -> list[str]:
        scores = self._bm25.scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.records[i].record_id for i in order[:limit] if scores[i] > 0]

    def vector_ranking(self, query: str, limit: int) -> list[str]:
        if self._matrix is None or self._embeddings is None:
            return []
        q = np.asarray(self._embeddings.embed_query(query), dtype=np.float32)
        q = q / (np.linalg.norm(q) or 1.0)
        sims = self._matrix @ q
        order = np.argsort(-sims)[:limit]
        return [self.records[int(i)].record_id for i in order]

    def search(self, query: str, k: int = 10, mode: SearchMode = "hybrid", candidates: int = 50) -> list[SearchHit]:
        """Return the top *k* records for *query*.

        Args:
            query: Free-text query.
            k: Number of hits to return.
            mode: ``bm25``, ``vector`` or ``hybrid`` (RRF of both; falls back to BM25 without embeddings).
            candidates: Depth of each ranking before fusion.

        Returns:
            Ranked hits.
        """
        if mode == "bm25" or (mode == "hybrid" and not self.has_vectors):
            ranked = [(rid, 1.0 / (RRF_K + i)) for i, rid in enumerate(self.bm25_ranking(query, candidates), 1)]
        elif mode == "vector":
            ranked = [(rid, 1.0 / (RRF_K + i)) for i, rid in enumerate(self.vector_ranking(query, candidates), 1)]
        else:
            ranked = rrf_fuse([self.bm25_ranking(query, candidates), self.vector_ranking(query, candidates)])
        return [SearchHit(record_id=rid, score=s, rank=i) for i, (rid, s) in enumerate(ranked[:k], 1)]
