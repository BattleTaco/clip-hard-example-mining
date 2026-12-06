import json

import numpy as np
import pytest

from hem.evaluate import (
    bootstrap_ci, define_failure_slices, freeze_slices, load_slices, paired_difference_ci, per_class_accuracy,
    slice_metrics,
)
from hem.samplers import random_batch, uncertainty_batch


def test_per_class_accuracy_and_slices():
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 0, 0])
    acc = per_class_accuracy(y, p, 4)
    assert acc[0] == 0.5 and acc[1] == 1.0 and acc[2] == 0.0 and np.isnan(acc[3])
    assert define_failure_slices(acc, 2) == [0, 2]


def test_slice_metrics():
    m = slice_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), slices=[0], n_classes=2)
    assert m["slice_acc"] == 0.5 and m["rest_acc"] == 1.0 and m["overall_acc"] == 0.75


def test_frozen_slices_detect_edits(tmp_path):
    p = tmp_path / "s.json"
    freeze_slices(p, [1, 4], [f"c{i}" for i in range(5)], {"seed": 0})
    assert load_slices(p) == [1, 4]
    info = json.loads(p.read_text())
    info["slice_classes"] = [1, 2]
    p.write_text(json.dumps(info))
    with pytest.raises(ValueError):
        load_slices(p)


def test_bootstrap_ci_brackets_mean():
    v = np.random.default_rng(0).normal(0.5, 0.1, 500)
    mean, lo, hi = bootstrap_ci(v, 2000)
    assert lo < mean < hi and hi - lo < 0.05


def test_paired_difference_zero_for_identical_and_signed_otherwise():
    a = np.random.default_rng(0).integers(0, 2, size=(3, 200)).astype(float)
    assert paired_difference_ci(a, a, 500) == (0.0, 0.0, 0.0)
    better = np.ones_like(a)
    mean, lo, _ = paired_difference_ci(better, a, 500)
    assert mean > 0 and lo > 0


def test_uncertainty_picks_least_confident():
    probs = np.array([[0.9, 0.1], [0.5, 0.5], [0.6, 0.4], [0.99, 0.01]])
    assert uncertainty_batch(["a", "b", "c", "d"], probs, 2) == ["b", "c"]


def test_random_batch_deterministic_and_sized():
    ids = [f"x{i}" for i in range(100)]
    a = random_batch(ids, 10, seed=4)
    assert a == random_batch(list(reversed(ids)), 10, seed=4)
    assert len(set(a)) == 10


def test_freeze_slices_with_mixed_digit_int_keys(tmp_path):
    # Regression: int keys 2 and 15 sort differently as numbers and as text.
    # The pilot hit this with real slice ids; an unedited file must still load.
    p = tmp_path / "slices.json"
    slices = [2, 7, 9, 15, 19]
    source = {"seed": 0, "val_acc_per_class": {c: 0.1 * i for i, c in enumerate(slices)}}
    freeze_slices(p, slices, [f"c{i}" for i in range(20)], source)
    assert load_slices(p) == slices
