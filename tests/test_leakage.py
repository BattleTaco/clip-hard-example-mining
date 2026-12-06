"""The things in this project that can go wrong without crashing."""

import numpy as np
import pandas as pd
import pytest

from hem.data import LabelOracle, Split, build_manifest, drop_test_near_duplicates, folder_to_label, make_split


def _manifest(n_classes=5, per_class=40):
    rows = [{"id": f"c{c}/{i}.jpg", "path": f"/x/c{c}/{i}.jpg", "label": f"make{c}_model{c}"}
            for c in range(n_classes) for i in range(per_class)]
    return build_manifest(pd.DataFrame(rows), n_classes=n_classes, max_per_class=per_class, seed=0)


def test_folder_label_drops_year():
    assert folder_to_label("honda_civic_2005") == "honda_civic"
    assert folder_to_label("Ford_F150_1999") == "ford_f150"
    assert folder_to_label("tesla_model_3") == "tesla_model_3"


def test_splits_are_disjoint_and_cover_everything():
    m = _manifest()
    s = make_split(m, test_frac=0.2, val_frac=0.1, seed_frac=0.1, seed=0)
    sets = [set(v) for v in s.all_sets().values()]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert not sets[i] & sets[j]
    assert set().union(*sets) == set(m["id"])


def test_same_seed_same_split_and_test_set_stable():
    m = _manifest()
    a = make_split(m, 0.2, 0.1, 0.1, seed=3)
    b = make_split(m, 0.2, 0.1, 0.1, seed=3)
    assert a.all_sets() == b.all_sets()
    c = make_split(m, 0.2, 0.1, 0.2, seed=3)  # bigger seed set must not move the test set
    assert c.test_ids == a.test_ids


def test_every_class_in_every_split():
    m = _manifest()
    y = dict(zip(m["id"], m["y"]))
    s = make_split(m, 0.2, 0.1, 0.1, seed=0)
    for ids in s.all_sets().values():
        assert {y[i] for i in ids} == set(range(5))


def test_oracle_counts_and_refuses_free_ids():
    o = LabelOracle({"a": 0, "b": 1, "s": 2}, free_ids={"s"})
    assert o.reveal(["a", "b"]) == {"a": 0, "b": 1}
    assert o.spent == 2
    with pytest.raises(ValueError):
        o.reveal(["s"])
    assert o.free_label("s") == 2
    with pytest.raises(KeyError):
        o.free_label("a")


def test_near_duplicates_dropped_from_test_only():
    v = np.eye(4, dtype=np.float32)
    emb = {"p0": v[0], "p1": v[1], "t_dup": v[0], "t_ok": v[3]}
    s = Split(seed_ids=["p1"], pool_ids=["p0"], val_ids=[], test_ids=["t_dup", "t_ok"])
    out = drop_test_near_duplicates(s, lambda ids: np.stack([emb[i] for i in ids]), threshold=0.95, max_drop_frac=0.9)
    assert out.test_ids == ["t_ok"]
    assert out.dropped_test_near_dups == ["t_dup"]
    assert out.pool_ids == ["p0"]


def test_near_duplicate_guard_stops_when_too_much_is_dropped():
    v = np.ones((1, 4), dtype=np.float32) / 2
    s = Split(seed_ids=["a"], pool_ids=[], val_ids=[], test_ids=["t1", "t2"])
    with pytest.raises(ValueError):
        drop_test_near_duplicates(s, lambda ids: np.repeat(v, len(ids), 0), threshold=0.9, max_drop_frac=0.3)
