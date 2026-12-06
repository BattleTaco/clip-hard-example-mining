"""CLIP image embeddings, computed once and cached.

Notes:
- Normalize embeddings so cosine similarity is a dot product.
- Cache to disk keyed by model name + image id; embedding the pool is the slow part.
- Record the exact model checkpoint and preprocessing in the cache metadata.
"""


def embed_images(image_paths: list[str], model_name: str, batch_size: int, device: str):
    """Return an (N, D) array of L2-normalized embeddings. TODO."""
    raise NotImplementedError


def load_or_compute(cache_path: str, image_paths: list[str], model_name: str, **kw):
    """Load cached embeddings if the metadata matches, else compute and save. TODO."""
    raise NotImplementedError
