"""The mining loop: query with failures, rerank, dedup, return exactly `budget` ids."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .index import PoolIndex
from .rerank import l2n, rerank_class


def class_queries(
    val_ids: list[str], val_y: np.ndarray, val_pred: np.ndarray, emb_of, slice_classes: list[int]
) -> dict[int, np.ndarray]:
    """One query per failing class: the mean embedding of its misclassified val images.

    If the current model gets every val image of a class right, fall back to all of
    that class's val images, so the class still gets its share of the budget.
    """
    val_y, val_pred = np.asarray(val_y), np.asarray(val_pred)
    out = {}
    for c in slice_classes:
        rows = np.where((val_y == c) & (val_pred != c))[0]
        if len(rows) == 0:
            rows = np.where(val_y == c)[0]
        if len(rows) == 0:
            continue
        out[c] = l2n(emb_of([val_ids[r] for r in rows]).mean(axis=0))
    return out


def confusers_from_matrix(conf: np.ndarray, cls: int, n: int) -> list[int]:
    """The n classes this class gets mistaken for most often on val."""
    row = conf[cls].astype(float).copy()
    row[cls] = -1
    order = [int(c) for c in np.argsort(-row, kind="stable") if row[c] > 0]
    return order[:n]


def allocate(budget: int, classes: list[int]) -> dict[int, int]:
    """Split the budget as evenly as possible; the remainder goes to classes in order."""
    if not classes:
        return {}
    base, extra = divmod(budget, len(classes))
    return {c: base + (1 if i < extra else 0) for i, c in enumerate(classes)}


def greedy_dedup(
    ranked_ids: list[str], vecs: np.ndarray, threshold: float, anchors: np.ndarray | None = None
) -> list[str]:
    """Walk the ranked list and keep an id only if it isn't a near-copy of
    anything already kept or of any anchor (images already labeled)."""
    keep_ids, keep_vecs = [], []
    anchor_max = np.full(len(ranked_ids), -1.0, dtype=np.float32)
    if anchors is not None and len(anchors) and len(ranked_ids):
        for s in range(0, len(anchors), 8192):
            anchor_max = np.maximum(anchor_max, (vecs @ anchors[s:s + 8192].T).max(axis=1))
    for i, (cid, v) in enumerate(zip(ranked_ids, vecs)):
        if anchor_max[i] >= threshold:
            continue
        if keep_vecs and float(np.max(np.stack(keep_vecs) @ v)) >= threshold:
            continue
        keep_ids.append(cid)
        keep_vecs.append(v)
    return keep_ids


def mine_batch(
    index: PoolIndex,
    queries: dict[int, np.ndarray],
    budget: int,
    labeled: set[str],
    labeled_vecs: np.ndarray | None,
    rerank_cfg: dict,
    dedup: bool,
    dedup_threshold: float,
    text_emb: np.ndarray | None = None,
    confusers: dict[int, list[int]] | None = None,
) -> tuple[list[str], dict]:
    """Return up to `budget` unlabeled pool ids plus diagnostics.

    Each failing class gets an equal share. If a class can't fill its share
    (dedup removed too much), the leftover goes to the other classes' next-best
    candidates, round robin, so the batch size never depends on the strategy.
    """
    quotas = allocate(budget, sorted(queries))
    k = max(int(rerank_cfg.get("k", 1000)), int(rerank_cfg.get("candidate_multiplier", 4)) * max(quotas.values(), default=1))
    picked: list[str] = []
    picked_set: set[str] = set()
    leftovers: dict[int, list[str]] = {}
    diag = defaultdict(dict)

    for c in sorted(queries):
        res = rerank_class(
            index, queries[c], exclude=labeled | picked_set, k=k,
            mode=rerank_cfg.get("mode", "text"), rounds=int(rerank_cfg.get("rounds", 2)),
            n_feedback=int(rerank_cfg.get("n_feedback", 50)), alpha=float(rerank_cfg.get("alpha", 1.0)),
            beta=float(rerank_cfg.get("beta", 0.75)), gamma=float(rerank_cfg.get("gamma", 0.25)),
            text_weight=float(rerank_cfg.get("text_weight", 0.5)), text_emb=text_emb, target=c,
            confusers=(confusers or {}).get(c, []),
        )
        ranked = res.ids
        if dedup and ranked:
            anchors = labeled_vecs
            if picked:
                pv = index.vectors(picked)
                anchors = pv if anchors is None else np.concatenate([anchors, pv])
            ranked = greedy_dedup(ranked, index.vectors(ranked), dedup_threshold, anchors)
        take = ranked[: quotas[c]]
        picked += take
        picked_set.update(take)
        leftovers[c] = ranked[quotas[c]:]
        diag["per_class"][c] = {
            "quota": quotas[c], "taken": len(take), "query_drift": res.query_drift, "frac_relevant": res.frac_relevant,
        }

    # Top up from other classes' leftovers, round robin, if dedup left us short.
    while len(picked) < budget and any(leftovers.values()):
        for c in sorted(leftovers):
            while leftovers[c] and leftovers[c][0] in picked_set:
                leftovers[c].pop(0)
            if leftovers[c] and len(picked) < budget:
                cid = leftovers[c].pop(0)
                if dedup and picked:
                    if float(np.max(index.vectors(picked) @ index.vectors([cid])[0])) >= dedup_threshold:
                        continue
                picked.append(cid)
                picked_set.add(cid)

    diag["shortfall"] = budget - len(picked)
    return picked, dict(diag)


def batch_diversity(vecs: np.ndarray) -> float:
    """Mean pairwise cosine distance inside a batch. Higher is more varied."""
    if len(vecs) < 2:
        return 0.0
    sims = vecs @ vecs.T
    n = len(vecs)
    return float(1.0 - (sims.sum() - np.trace(sims)) / (n * (n - 1)))
