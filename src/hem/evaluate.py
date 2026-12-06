"""Per-class and per-slice metrics, with bootstrap confidence intervals."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def confusion(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    m = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(m, (np.asarray(y), np.asarray(pred)), 1)
    return m


def per_class_accuracy(y: np.ndarray, pred: np.ndarray, n_classes: int) -> np.ndarray:
    m = confusion(y, pred, n_classes)
    totals = m.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(totals > 0, np.diag(m) / totals, np.nan)


def define_failure_slices(per_class_acc: np.ndarray, n_worst: int) -> list[int]:
    """The n worst classes on val. Classes with no val images are skipped; ties break by class index."""
    valid = [c for c in range(len(per_class_acc)) if not np.isnan(per_class_acc[c])]
    valid.sort(key=lambda c: (per_class_acc[c], c))
    return sorted(valid[:n_worst])


def freeze_slices(path: str | Path, slices: list[int], class_names: list[str], source: dict) -> str:
    payload = {"slice_classes": slices, "slice_names": [class_names[c] for c in slices], "source": source}
    # Round-trip through JSON first so the hash covers exactly what load_slices reads back.
    # Without this, int dict keys sort as numbers here but as text after reloading
    # (2, 15 vs "15", "2"), and the check fails on an unedited file.
    payload = json.loads(json.dumps(payload))
    digest = _slices_digest(payload)
    Path(path).write_text(json.dumps({**payload, "sha256": digest}, indent=1, sort_keys=True))
    return digest


def _slices_digest(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, indent=1, sort_keys=True).encode()).hexdigest()


def load_slices(path: str | Path) -> list[int]:
    info = json.loads(Path(path).read_text())
    body = {k: v for k, v in info.items() if k != "sha256"}
    if _slices_digest(body) != info["sha256"]:
        raise ValueError(f"{path} was edited after it was frozen")
    return info["slice_classes"]


def slice_metrics(y: np.ndarray, pred: np.ndarray, slices: list[int], n_classes: int) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    mask = np.isin(y, slices)
    pca = per_class_accuracy(y, pred, n_classes)
    return {
        "overall_acc": float((y == pred).mean()),
        "slice_acc": float((y[mask] == pred[mask]).mean()) if mask.any() else float("nan"),
        "slice_balanced_acc": float(np.nanmean(pca[slices])),
        "rest_acc": float((y[~mask] == pred[~mask]).mean()) if (~mask).any() else float("nan"),
    }


def bootstrap_ci(values: np.ndarray, n_resamples: int = 10_000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile CI of a 1-D array."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_resamples, len(v)))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_difference_ci(
    correct_a: np.ndarray, correct_b: np.ndarray, n_resamples: int = 10_000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """CI on mean accuracy(A) - accuracy(B).

    correct_a and correct_b are (n_seeds, n_images) 0/1 arrays over the same test
    images, with seeds paired (same seed, same split, same starting model). Each
    resample draws test images with replacement and uses the same draw for both
    strategies and every seed, so image difficulty cancels out.
    """
    a, b = np.asarray(correct_a, float), np.asarray(correct_b, float)
    assert a.shape == b.shape
    diff = (a - b).mean(axis=0)  # average over seeds, per image
    return bootstrap_ci(diff, n_resamples, alpha, seed)


def paired_difference_ci_two_level(
    correct_a: np.ndarray, correct_b: np.ndarray, n_resamples: int = 10_000, alpha: float = 0.05, seed: int = 0,
    chunk: int = 500,
) -> tuple[float, float, float]:
    """CI on mean accuracy(A) - accuracy(B) that also covers training randomness.

    Primary CI since the 2026-12-06 amendment. Each resample draws seeds with
    replacement and, independently, test images with replacement; both strategies
    use the same draw, so the pairing (same seed, same image) is kept. The image-only
    version above ignores seed-to-seed spread and comes out too narrow with few seeds.
    """
    a, b = np.asarray(correct_a, float), np.asarray(correct_b, float)
    assert a.shape == b.shape and a.ndim == 2
    d = a - b  # (n_seeds, n_images)
    n_s, n_i = d.shape
    rng = np.random.default_rng(seed)
    p = np.full(n_i, 1.0 / n_i)
    means = []
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        w = rng.multinomial(n_i, p, size=m).astype(float)  # image draw counts, (m, n_images)
        per_seed = w @ d.T / n_i                              # (m, n_seeds): each seed's mean diff under that draw
        pick = rng.integers(0, n_s, size=(m, n_s))            # seed draw
        means.append(np.take_along_axis(per_seed, pick, axis=1).mean(axis=1))
    means = np.concatenate(means)
    return float(d.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def per_seed_differences(correct_a: np.ndarray, correct_b: np.ndarray) -> list[float]:
    """accuracy(A) - accuracy(B) for each seed separately, in seed order."""
    a, b = np.asarray(correct_a, float), np.asarray(correct_b, float)
    assert a.shape == b.shape
    return [float(x) for x in (a - b).mean(axis=1)]
