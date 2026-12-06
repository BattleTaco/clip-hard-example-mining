"""Per-slice metrics with bootstrap confidence intervals."""


def define_failure_slices(model, val_ids, labels, n_classes: int) -> dict:
    """Pick the worst classes on validation, then freeze them to a file. TODO."""
    raise NotImplementedError


def slice_accuracy(model, test_ids, labels, slices: dict) -> dict:
    """Accuracy overall and per slice. TODO."""
    raise NotImplementedError


def bootstrap_ci(values, n_resamples: int = 10_000, alpha: float = 0.05):
    """Percentile CI. TODO."""
    raise NotImplementedError


def paired_difference_ci(a, b, n_resamples: int = 10_000, alpha: float = 0.05):
    """CI on strategy A minus strategy B, paired by seed and test image. TODO."""
    raise NotImplementedError
