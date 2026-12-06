"""Baselines that spend the same budget as mining."""

from __future__ import annotations

import numpy as np


def random_batch(unlabeled_ids: list[str], budget: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    ids = sorted(unlabeled_ids)
    take = rng.choice(len(ids), size=min(budget, len(ids)), replace=False)
    return [ids[i] for i in sorted(take)]


def uncertainty_batch(unlabeled_ids: list[str], probs: np.ndarray, budget: int) -> list[str]:
    """Lowest max-softmax confidence first. Ties break by id order, so it's deterministic."""
    assert len(unlabeled_ids) == len(probs)
    conf = probs.max(axis=1)
    order = np.lexsort((np.arange(len(conf)), conf))
    return [unlabeled_ids[i] for i in order[:budget]]
