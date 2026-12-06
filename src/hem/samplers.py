"""Baselines with the same budget as mining."""


def random_batch(pool_ids: list[str], budget: int, seed: int) -> list[str]:
    """TODO."""
    raise NotImplementedError


def uncertainty_batch(model, pool_ids: list[str], budget: int) -> list[str]:
    """Lowest max-softmax confidence first. TODO."""
    raise NotImplementedError
