"""Nearest-neighbor search over pool embeddings.

Start with exact search (a matrix product is fine at this scale). Swap in FAISS
only if it gets slow, and test that both return the same neighbors.
"""


class PoolIndex:
    def __init__(self, embeddings, ids: list[str]):
        """TODO."""
        raise NotImplementedError

    def search(self, queries, k: int, exclude: set[str] | None = None):
        """Return (ids, scores) of the k most similar pool images per query. TODO."""
        raise NotImplementedError
