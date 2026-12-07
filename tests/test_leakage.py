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


def test_listing_group_parses_titles_and_leaves_untitled_alone():
    from hem.data import listing_group

    a = listing_group("toyota_tundra_2007/2007 Toyota Tundra_00E0E_ai7YZfWPqcD_600x450.jpg")
    b = listing_group("toyota_tundra_2007/2007 toyota tundra_00n0n_f2kPzm5CpXr_600x450.jpg")
    assert a == b == "toyota_tundra_2007|2007 toyota tundra"
    assert listing_group("toyota_tundra_2008/2007 toyota tundra_00n0n_f2kPzm5CpXr_600x450.jpg") != a
    for untitled in ["x_2007/00M0M_iy1nSlsH78P_600x450.jpg", "x_2007/nissan_versa_2008_2.jpg"]:
        assert listing_group(untitled) == untitled


def test_group_split_keeps_groups_whole_and_classes_balanced():
    import numpy as np
    import pandas as pd

    from hem.data import make_group_split

    rng = np.random.default_rng(0)
    rows, groups = [], []
    for c in range(4):
        for g in range(60):
            for k in range(int(rng.integers(1, 6))):
                rows.append({"id": f"c{c}/g{g}_{k}", "y": c})
                groups.append(f"c{c}|g{g}")
    m = pd.DataFrame(rows)
    s = make_group_split(m, 0.15, 0.10, 0.10, seed=3, groups=groups)
    sets = s.all_sets()
    ids = [i for v in sets.values() for i in v]
    assert sorted(ids) == sorted(m["id"]) and len(ids) == len(set(ids))
    side = {i: k for k, v in sets.items() for i in v}
    for g in set(groups):
        members = [r["id"] for r, gg in zip(rows, groups) if gg == g]
        assert len({side[i] for i in members}) == 1
    y_of = dict(zip(m["id"], m["y"]))
    for c in range(4):
        n_c = int((m["y"] == c).sum())
        n_test = sum(y_of[i] == c for i in s.test_ids)
        assert abs(n_test - 0.15 * n_c) <= 6
    assert make_group_split(m, 0.15, 0.10, 0.10, seed=3, groups=groups) == s


def test_visual_groups_join_close_pairs_within_a_folder_only():
    from hem.data import visual_groups

    v = np.eye(4, dtype=np.float32)
    near = (v[0] + 0.1 * v[1]) / np.linalg.norm(v[0] + 0.1 * v[1])  # cosine ~0.995 to v[0]
    ids = ["a_2007/x.jpg", "a_2007/y.jpg", "a_2008/z.jpg", "a_2007/w.jpg", "a_2007/t1_k.jpg", "a_2007/t1_m.jpg"]
    emb = np.stack([v[0], near, v[0], v[2], v[3], v[1]])
    base = [ids[0], ids[1], ids[2], ids[3], "t1", "t1"]
    g = visual_groups(ids, emb, 0.9, base)
    assert g[0] == g[1]          # same folder, close
    assert g[2] != g[0]          # identical image but another folder (model year): not joined
    assert g[3] != g[0]          # same folder, far
    assert g[4] == g[5]          # base (listing) group kept even though far apart
    assert len(set(g)) == 4


def test_strict_group_split_hits_sizes_and_leaves_no_close_pair_across_test():
    from hem.data import cross_split_pairs, make_group_split, visual_groups

    rng = np.random.default_rng(1)
    rows, emb = [], []
    for c in range(3):
        for car in range(80):
            centre = rng.normal(size=16)
            k = 40 if car == 0 else int(rng.integers(1, 5))   # one very large group per class
            for j in range(k):
                rows.append({"id": f"c{c}/car{car}_{j}.jpg", "y": c})
                e = centre + 0.05 * rng.normal(size=16)
                emb.append(e / np.linalg.norm(e))
    m = pd.DataFrame(rows)
    emb = np.asarray(emb, dtype=np.float32)
    ids = m["id"].tolist()
    g = visual_groups(ids, emb, 0.9)
    s = make_group_split(m, 0.15, 0.10, 0.10, seed=0, groups=g, strict_sizes=True)
    sets = s.all_sets()
    side = {i: k for k, v in sets.items() for i in v}
    assert sorted(side) == sorted(ids)
    for grp in set(g):
        assert len({side[i] for i, gg in zip(ids, g) if gg == grp}) == 1
    y_of = dict(zip(ids, m["y"]))
    for name, frac in [("test", 0.15), ("val", 0.10), ("seed", 0.10)]:
        for c in range(3):
            n_c = int((m["y"] == c).sum())
            got = sum(y_of[i] == c for i in sets[name])
            assert round(frac * n_c) - 4 <= got <= round(frac * n_c)   # never over target, close under
    for c in range(3):  # the 40-image group can't fit test/val/seed targets here, so it lands in the pool
        assert side[f"c{c}/car0_0.jpg"] == "pool"
    row = {i: r for r, i in enumerate(ids)}
    emb_of = lambda xs: emb[[row[i] for i in xs]]  # noqa: E731
    assert cross_split_pairs(s, emb_of, 0.9) == 0
    leaky = Split(s.seed_ids, s.pool_ids, s.val_ids, s.test_ids + ["c0/car0_0.jpg"])
    leaky.pool_ids = [i for i in s.pool_ids if i != "c0/car0_0.jpg"]
    assert cross_split_pairs(leaky, emb_of, 0.9) == 1
