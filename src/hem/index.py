"""Exact cosine search over the pool.

At ~50K pool images a chunked matrix product is fast enough and has no
approximation error to worry about. If the pool grows a lot, swap in FAISS and
keep test_index.py passing.
"""

from __future__ import annotations

import numpy as np


class PoolIndex:
    def __init__(self, embeddings: np.ndarray, ids: list[str]):
        assert len(embeddings) == len(ids)
        self.emb = embeddings.astype(np.float32)
        self.ids = list(ids)
        self.row = {i: r for r, i in enumerate(self.ids)}

    def __len__(self) -> int:
        return len(self.ids)

    def vectors(self, ids: list[str]) -> np.ndarray:
        return self.emb[[self.row[i] for i in ids]]

    def search(self, query: np.ndarray, k: int, exclude: set[str] | None = None) -> tuple[list[str], np.ndarray]:
        """Top-k pool ids by cosine similarity to a single (d,) query, skipping `exclude`."""
        sims = self.emb @ query.astype(np.float32)
        if exclude:
            rows = [self.row[i] for i in exclude if i in self.row]
            sims[rows] = -np.inf
        k = min(k, int(np.isfinite(sims).sum()))
        if k <= 0:
            return [], np.array([], dtype=np.float32)
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top], kind="stable")]
        return [self.ids[r] for r in top], sims[top]
