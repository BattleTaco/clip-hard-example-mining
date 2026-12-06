import numpy as np

from hem.index import PoolIndex
from hem.mine import allocate, batch_diversity, class_queries, confusers_from_matrix, greedy_dedup, mine_batch
from hem.rerank import l2n, rerank_class, rocchio, text_margin


def _unit(rng, n, d):
    x = rng.normal(size=(n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _index(n=200, d=16, seed=0):
    rng = np.random.default_rng(seed)
    emb = _unit(rng, n, d)
    return PoolIndex(emb, [f"p{i}" for i in range(n)]), emb


def test_search_matches_brute_force_and_respects_exclude():
    idx, emb = _index()
    q = emb[7]
    ids, sims = idx.search(q, 10)
    brute = np.argsort(-(emb @ q))[:10]
    assert ids == [f"p{i}" for i in brute]
    assert np.all(np.diff(sims) <= 1e-6)
    ids2, _ = idx.search(q, 10, exclude={"p7"})
    assert "p7" not in ids2 and len(ids2) == 10


def test_search_k_larger_than_pool():
    idx, emb = _index(n=5)
    ids, _ = idx.search(emb[0], 50, exclude={"p1"})
    assert len(ids) == 4


def test_rocchio_moves_toward_positives_and_away_from_negatives():
    q, pos, neg = l2n(np.array([1.0, 0, 0])), np.array([[0, 1.0, 0]]), np.array([[0, 0, 1.0]])
    q2 = rocchio(q, pos, neg, 1.0, 0.75, 0.25)
    assert q2 @ pos[0] > q @ pos[0]
    assert q2 @ neg[0] < q @ neg[0]
    assert abs(np.linalg.norm(q2) - 1) < 1e-6


def test_text_margin_sign():
    text = np.eye(3, dtype=np.float32)
    cand = np.array([[1.0, 0, 0], [0, 1.0, 0]], dtype=np.float32)
    m = text_margin(cand, text, target=0, confusers=[1])
    assert m[0] > 0 > m[1]


def test_rerank_none_is_plain_search():
    idx, emb = _index()
    res = rerank_class(idx, emb[3], exclude=set(), k=20, mode="none")
    plain, _ = idx.search(l2n(emb[3]), 20)
    assert res.ids == plain


def test_text_rerank_pulls_target_class_up():
    # Two clusters; the query sits between them, the text judge says class 0 is the target.
    rng = np.random.default_rng(1)
    a = _unit(rng, 1, 8)[0]
    b = _unit(rng, 1, 8)[0]
    pool = np.stack([l2n(a + 0.3 * r) for r in rng.normal(size=(50, 8))] +
                    [l2n(b + 0.3 * r) for r in rng.normal(size=(50, 8))]).astype(np.float32)
    idx = PoolIndex(pool, [f"a{i}" for i in range(50)] + [f"b{i}" for i in range(50)])
    text = np.stack([a, b]).astype(np.float32)
    q = l2n(a + b)
    plain = rerank_class(idx, q, set(), k=40, mode="none").ids[:20]
    text_res = rerank_class(idx, q, set(), k=40, mode="text", rounds=2, n_feedback=10,
                            text_emb=text, target=0, confusers=[1]).ids[:20]
    frac = lambda ids: sum(i.startswith("a") for i in ids) / len(ids)
    assert frac(text_res) >= frac(plain)
    assert frac(text_res) > 0.8


def test_allocate_sums_to_budget():
    q = allocate(23, [4, 1, 9])
    assert sum(q.values()) == 23 and max(q.values()) - min(q.values()) <= 1


def test_confusers_from_matrix():
    conf = np.array([[5, 3, 0, 1], [0, 9, 0, 0], [0, 0, 9, 0], [0, 0, 0, 9]])
    assert confusers_from_matrix(conf, 0, 2) == [1, 3]
    assert confusers_from_matrix(conf, 1, 2) == []


def test_class_queries_fall_back_when_nothing_is_wrong():
    emb = {"v0": np.array([1.0, 0]), "v1": np.array([0, 1.0]), "v2": np.array([1.0, 0])}
    q = class_queries(["v0", "v1", "v2"], np.array([0, 0, 1]), np.array([0, 1, 1]),
                      lambda ids: np.stack([emb[i] for i in ids]), slice_classes=[0, 1])
    assert np.allclose(q[0], [0, 1])  # only v1 was wrong
    assert np.allclose(q[1], [1, 0])  # nothing wrong in class 1, uses all its val images


def test_greedy_dedup_respects_threshold_and_anchors():
    v = np.array([[1, 0], [1, 0], [0, 1], [0.6, 0.8]], dtype=np.float32)
    kept = greedy_dedup(["a", "b", "c", "d"], v, threshold=0.95)
    assert kept == ["a", "c", "d"]
    kept2 = greedy_dedup(["a", "b", "c", "d"], v, threshold=0.95, anchors=np.array([[0, 1.0]], dtype=np.float32))
    assert "c" not in kept2


def test_mine_batch_exact_unique_and_excludes_labeled():
    idx, emb = _index(n=300, d=16)
    labeled = {f"p{i}" for i in range(0, 300, 7)}
    queries = {0: emb[1], 3: emb[2], 5: emb[3]}
    for dedup in (True, False):
        for mode in ("text", "pseudo", "none"):
            batch, diag = mine_batch(
                idx, queries, budget=31, labeled=labeled, labeled_vecs=idx.vectors(sorted(labeled)),
                rerank_cfg={"k": 60, "mode": mode, "rounds": 2, "n_feedback": 10}, dedup=dedup,
                dedup_threshold=0.97, text_emb=_unit(np.random.default_rng(2), 6, 16), confusers={0: [1]},
            )
            assert len(batch) == 31 and len(set(batch)) == 31
            assert not set(batch) & labeled
            assert diag["shortfall"] == 0
            if dedup:
                v = idx.vectors(batch)
                s = v @ v.T
                np.fill_diagonal(s, -1)
                assert s.max() < 0.97


def test_batch_diversity_bounds():
    v = np.eye(3, dtype=np.float32)
    assert abs(batch_diversity(v) - 1.0) < 1e-6
    assert abs(batch_diversity(np.repeat(v[:1], 3, 0))) < 1e-6


def test_text_only_ranks_whole_pool_by_margin_and_ignores_query():
    idx, emb = _index(n=300, d=16, seed=5)
    rng = np.random.default_rng(6)
    text = _unit(rng, 4, 16)
    exclude = {"p0", "p1", "p2"}
    a = rerank_class(idx, emb[10], exclude, k=20, mode="text_only", text_emb=text, target=1, confusers=[2, 3])
    b = rerank_class(idx, emb[200], exclude, k=20, mode="text_only", text_emb=text, target=1, confusers=[2, 3])
    assert a.ids == b.ids  # the image query plays no part
    m = text_margin(emb, text, 1, [2, 3])
    m[[0, 1, 2]] = -np.inf
    assert a.ids == [f"p{i}" for i in np.argsort(-m, kind="stable")[:20]]
    assert not exclude & set(a.ids)
    assert np.all(np.diff(a.scores) <= 1e-6)


def test_text_only_needs_text():
    idx, emb = _index()
    try:
        rerank_class(idx, emb[0], set(), k=5, mode="text_only")
    except ValueError:
        return
    raise AssertionError("text_only without text_emb should raise")


def test_mine_batch_text_only_fills_budget():
    idx, emb = _index(n=400, d=16, seed=7)
    text = _unit(np.random.default_rng(8), 3, 16)
    queries = {0: emb[0], 1: emb[1]}
    picked, diag = mine_batch(idx, queries, 30, labeled={"p5"}, labeled_vecs=None,
                              rerank_cfg={"mode": "text_only", "k": 100}, dedup=True, dedup_threshold=0.99,
                              text_emb=text, confusers={0: [2], 1: [2]})
    assert len(picked) == 30 and len(set(picked)) == 30 and "p5" not in picked
    assert diag["shortfall"] == 0
