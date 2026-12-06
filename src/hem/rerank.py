"""Relevance-feedback reranking for one failing class.

The problem: I want images of class c that the model gets wrong, but I can't look
at pool labels. So relevance has to be judged some other way. Two modes:

- "text": CLIP's text side is the judge. A candidate is relevant if it looks more
  like the target class than like the classes the model confuses it with (taken
  from the validation confusion matrix). This mirrors what I did in production,
  where I reweighted the search toward what I actually wanted.
- "pseudo": no text at all. The top neighbors count as relevant and the far end of
  the candidate list as not relevant. This is the ablation that asks whether the
  text judge is doing any work.
- "text_only": no image query at all. Every unlabeled pool image is ranked by the
  text margin alone (CLIP zero-shot targeting of the failing class). This baseline
  asks whether searching near the failures adds anything beyond CLIP already
  knowing what the failing class looks like. Added 2026-12-06 (amendments log).

Each round moves the query with the Rocchio update:
    q' = alpha*q + beta*mean(relevant) - gamma*mean(not relevant)
CLIP only steers which images get labeled. It is never the classifier being scored.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .index import PoolIndex


def l2n(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def rocchio(q: np.ndarray, pos: np.ndarray, neg: np.ndarray, alpha: float, beta: float, gamma: float) -> np.ndarray:
    out = alpha * q
    if len(pos):
        out = out + beta * pos.mean(axis=0)
    if len(neg):
        out = out - gamma * neg.mean(axis=0)
    return l2n(out)


def text_margin(cand: np.ndarray, text_emb: np.ndarray, target: int, confusers: list[int]) -> np.ndarray:
    """Similarity to the target prompt minus the best confuser prompt. Positive means 'looks like target'."""
    others = confusers or [c for c in range(len(text_emb)) if c != target]
    t = cand @ text_emb[target]
    o = (cand @ text_emb[others].T).max(axis=1)
    return t - o


@dataclass
class RerankResult:
    ids: list[str]
    scores: np.ndarray
    query_drift: list[float] = field(default_factory=list)   # cosine(original q, q after each round)
    frac_relevant: list[float] = field(default_factory=list)  # share of candidates judged relevant per round


def rerank_class(
    index: PoolIndex,
    query: np.ndarray,
    exclude: set[str],
    k: int,
    mode: str = "text",
    rounds: int = 2,
    n_feedback: int = 50,
    alpha: float = 1.0,
    beta: float = 0.75,
    gamma: float = 0.25,
    text_weight: float = 0.5,
    text_emb: np.ndarray | None = None,
    target: int | None = None,
    confusers: list[int] | None = None,
) -> RerankResult:
    if mode not in {"text", "pseudo", "none", "text_only"}:
        raise ValueError(f"unknown rerank mode {mode}")
    if mode in {"text", "text_only"} and (text_emb is None or target is None):
        raise ValueError(f"{mode} mode needs text_emb and target")
    if mode == "text_only":
        return _text_only(index, exclude, k, text_emb, target, confusers or [])
    q0 = l2n(query)
    q = q0.copy()
    drift, frac = [], []
    n_rounds = 0 if mode == "none" else rounds
    for _ in range(n_rounds):
        ids, _ = index.search(q, k, exclude)
        if not ids:
            break
        cand = index.vectors(ids)
        if mode == "text":
            m = text_margin(cand, text_emb, target, confusers or [])
            order = np.argsort(-m, kind="stable")
            pos_rows = [r for r in order[:n_feedback] if m[r] > 0]
            neg_rows = [r for r in order[::-1][:n_feedback] if m[r] < 0]
            frac.append(float((m > 0).mean()))
        else:  # pseudo
            n = min(n_feedback, len(ids) // 2)
            pos_rows, neg_rows = list(range(n)), list(range(len(ids) - n, len(ids)))
            frac.append(float("nan"))
        q = rocchio(q, cand[pos_rows], cand[neg_rows], alpha, beta, gamma)
        drift.append(float(q @ q0))

    ids, sims = index.search(q, k, exclude)
    scores = sims.astype(np.float32)
    if mode == "text" and ids:
        scores = scores + text_weight * text_margin(index.vectors(ids), text_emb, target, confusers or [])
    order = np.argsort(-scores, kind="stable")
    return RerankResult([ids[r] for r in order], scores[order], drift, frac)


def _text_only(index: PoolIndex, exclude: set[str], k: int, text_emb: np.ndarray, target: int,
               confusers: list[int]) -> RerankResult:
    """Top-k unlabeled pool images by text margin alone. The query image never enters."""
    m = text_margin(index.emb, text_emb, target, confusers).astype(np.float32)
    if exclude:
        rows = [index.row[i] for i in exclude if i in index.row]
        m[rows] = -np.inf
    finite = np.isfinite(m)
    k = min(k, int(finite.sum()))
    if k <= 0:
        return RerankResult([], np.array([], dtype=np.float32))
    top = np.argpartition(-m, k - 1)[:k]
    top = top[np.argsort(-m[top], kind="stable")]
    return RerankResult([index.ids[r] for r in top], m[top], [], [float((m[finite] > 0).mean())])
