"""The labeling loop: pick a batch, pay for its labels, retrain, evaluate. Repeat."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import LabelOracle, Split
from .embed import EmbeddingStore
from .evaluate import confusion, slice_metrics
from .index import PoolIndex
from .mine import batch_diversity, class_queries, confusers_from_matrix, mine_batch
from .samplers import random_batch, uncertainty_batch
from .tracking import Tracker
from .train import build_model, predict_proba, train_classifier

# name -> (rerank mode, dedup on?)
MINING_STRATEGIES = {
    "clip_mining": ("text", True),
    "clip_mining_no_dedup": ("text", False),
    "clip_mining_pseudo": ("pseudo", True),
    "clip_mining_no_rerank": ("none", True),
    # Baseline added 2026-12-06 before the full run's report was read: CLIP zero-shot
    # targeting of the failing classes, same confusers, quotas, dedup and top-up, no image query.
    "clip_text_only": ("text_only", True),
}
BASELINES = {"random", "uncertainty"}


@dataclass
class Context:
    cfg: dict
    manifest: pd.DataFrame
    split: Split
    store: EmbeddingStore
    text_emb: np.ndarray
    slices: list[int]
    out_dir: Path
    device: str
    tracker: Tracker

    def __post_init__(self):
        self.path_of = dict(zip(self.manifest["id"], self.manifest["path"]))
        self.y_of = dict(zip(self.manifest["id"], self.manifest["y"].astype(int)))
        self.n_classes = int(self.manifest["y"].max()) + 1
        self.pool_index = PoolIndex(self.store(self.split.pool_ids), self.split.pool_ids)
        self.pool_set = set(self.split.pool_ids)
        self.val_y = np.array([self.y_of[i] for i in self.split.val_ids])
        self.test_y = np.array([self.y_of[i] for i in self.split.test_ids])

    def paths(self, ids) -> list[str]:
        return [self.path_of[i] for i in ids]


def _train(ctx: Context, labeled: list[str], seed: int):
    labeled = sorted(labeled)
    return train_classifier(
        ctx.paths(labeled), [ctx.y_of[i] for i in labeled], ctx.n_classes, ctx.cfg["classifier"], seed, ctx.device
    )


def round0_model(ctx: Context, seed: int):
    """Seed-set model for this seed, trained once and shared by every strategy."""
    path = ctx.out_dir / "round0" / f"seed{seed}.pt"
    if path.exists():
        cfg = ctx.cfg["classifier"]
        model = build_model(cfg["backbone"], ctx.n_classes, pretrained=False)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        return model.to(ctx.device).eval()
    model = _train(ctx, ctx.split.seed_ids, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    return model


def _evaluate(ctx: Context, model) -> tuple[dict, np.ndarray]:
    pred = predict_proba(model, ctx.paths(ctx.split.test_ids), ctx.cfg["classifier"], ctx.device).argmax(1)
    return slice_metrics(ctx.test_y, pred, ctx.slices, ctx.n_classes), pred


def pick_batch(ctx: Context, strategy: str, model, labeled: set[str], unlabeled: set[str], budget: int,
               seed: int, rnd: int) -> tuple[list[str], dict]:
    if strategy == "random":
        return random_batch(list(unlabeled), budget, seed * 1000 + rnd), {}
    if strategy == "uncertainty":
        ids = sorted(unlabeled)
        probs = predict_proba(model, ctx.paths(ids), ctx.cfg["classifier"], ctx.device)
        return uncertainty_batch(ids, probs, budget), {}
    if strategy in MINING_STRATEGIES:
        mode, dedup = MINING_STRATEGIES[strategy]
        mcfg = ctx.cfg["mining"]
        val_pred = predict_proba(model, ctx.paths(ctx.split.val_ids), ctx.cfg["classifier"], ctx.device).argmax(1)
        conf = confusion(ctx.val_y, val_pred, ctx.n_classes)
        queries = class_queries(ctx.split.val_ids, ctx.val_y, val_pred, ctx.store, ctx.slices)
        confusers = {c: confusers_from_matrix(conf, c, int(mcfg["n_confusers"])) for c in queries}
        # Dedup against what's already labeled, minus the free val set (it's never trained on).
        train_labeled = sorted(labeled - set(ctx.split.val_ids))
        return mine_batch(
            ctx.pool_index, queries, budget, labeled=labeled & ctx.pool_set,
            labeled_vecs=ctx.store(train_labeled) if dedup else None,
            rerank_cfg={**mcfg["rerank"], "mode": mode}, dedup=dedup,
            dedup_threshold=float(mcfg["dedup_threshold"]), text_emb=ctx.text_emb, confusers=confusers,
        )
    raise ValueError(f"unknown strategy {strategy}")


def run_strategy(ctx: Context, strategy: str, seed: int) -> list[dict]:
    """Run every round for one (strategy, seed). Skips if the final round is already saved."""
    rounds = int(ctx.cfg["mining"]["rounds"])
    budget = int(ctx.cfg["mining"]["budget_per_round"])
    pred_dir = ctx.out_dir / "preds" / strategy
    pred_dir.mkdir(parents=True, exist_ok=True)
    if (pred_dir / f"seed{seed}_round{rounds}.npy").exists():
        return []

    oracle = LabelOracle(ctx.y_of, free_ids=set(ctx.split.seed_ids) | set(ctx.split.val_ids))
    labeled = set(ctx.split.seed_ids)
    unlabeled = set(ctx.split.pool_ids)
    model = round0_model(ctx, seed)
    records = []
    with ctx.tracker.run(f"{strategy}-seed{seed}", {"strategy": strategy, "seed": seed, "budget": budget}):
        for rnd in range(rounds + 1):
            diag = {}
            timing = {}
            if rnd > 0:
                t0 = time.time()
                batch, diag = pick_batch(ctx, strategy, model, labeled, unlabeled, budget, seed, rnd)
                timing["seconds_pick"] = round(time.time() - t0, 1)
                assert len(set(batch)) == len(batch) and not (set(batch) & labeled), "strategy picked a labeled id"
                oracle.reveal(batch)
                (pred_dir / f"seed{seed}_round{rnd}_batch.json").write_text(json.dumps(sorted(batch)))
                labeled |= set(batch)
                unlabeled -= set(batch)
                t0 = time.time()
                model = _train(ctx, sorted(labeled), seed)
                timing["seconds_train"] = round(time.time() - t0, 1)
                truth = oracle.peek_for_analysis(batch)  # analysis only, after the pick
                diag["mining_precision"] = float(np.isin(truth, ctx.slices).mean()) if batch else float("nan")
                diag["batch_diversity"] = batch_diversity(ctx.store(batch)) if batch else float("nan")
                diag["batch_size"] = len(batch)
            t0 = time.time()
            metrics, pred = _evaluate(ctx, model)
            timing["seconds_eval"] = round(time.time() - t0, 1)
            np.save(pred_dir / f"seed{seed}_round{rnd}.npy", pred.astype(np.int32))
            rec = {"strategy": strategy, "seed": seed, "round": rnd, "labels_spent": oracle.spent,
                   "n_labeled": len(labeled), **metrics,
                   **{k: v for k, v in diag.items() if not isinstance(v, dict)}, **timing}
            records.append(rec)
            ctx.tracker.log(rec, step=rnd)
            with open(ctx.out_dir / "rounds.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
    return records
