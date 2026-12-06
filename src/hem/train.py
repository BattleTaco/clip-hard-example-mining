"""Classifier training. Identical recipe for every strategy; only the data changes.

Log every run to MLflow: strategy, seed, round, budget, labeled-set size, metrics.
"""


def train_classifier(labeled_ids: list[str], labels: dict[str, int], config: dict, seed: int):
    """Fine-tune the backbone and return the model. TODO."""
    raise NotImplementedError
