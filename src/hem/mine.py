"""The mining loop: query with failures, rerank, dedup, return a batch.

Plan:
1. Queries = embeddings of misclassified validation images in the failure slices.
2. Retrieve candidates from the pool.
3. Rerank over a few rounds: move the query toward candidates that match what I
   want and away from ones that don't (Rocchio-style relevance feedback). Decide
   up front how "what I want" is judged without peeking at pool labels.
4. Deduplicate: drop candidates too similar to each other or to already-labeled
   images (threshold on cosine similarity).
5. Return exactly `budget` ids.
"""


def mine_batch(index, query_embeddings, budget: int, rounds: int, dedup_threshold: float,
               already_labeled: set[str]):
    """Return `budget` pool ids. TODO."""
    raise NotImplementedError


def dedup(ids: list[str], embeddings, threshold: float) -> list[str]:
    """Greedy near-duplicate removal. TODO."""
    raise NotImplementedError
