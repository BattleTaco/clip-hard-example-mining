"""Dataset loading and the labeled-seed / unlabeled-pool / test split.

Design notes:
- The pool keeps its labels, but nothing outside `reveal_labels` should read them.
  That is the whole simulation: a strategy only "pays" for labels it picks.
- Split by image id with a fixed seed so every strategy starts from the same seed set.
"""

from dataclasses import dataclass


@dataclass
class Split:
    seed_ids: list[str]      # labeled from the start
    pool_ids: list[str]      # unlabeled until picked
    val_ids: list[str]       # for defining failure slices, then frozen
    test_ids: list[str]      # held out first (VMMRdb has no official split), evaluation only


def load_dataset(root: str):
    """Return image paths and labels for train and test. TODO."""
    raise NotImplementedError


def make_split(train_ids, labels, seed_frac: float, val_frac: float, seed: int) -> Split:
    """Stratified seed set, validation set, and the rest as the pool. TODO."""
    raise NotImplementedError


def reveal_labels(ids: list[str], labels: dict[str, int]) -> dict[str, int]:
    """The only place pool labels get read. Count every call against the budget. TODO."""
    raise NotImplementedError
