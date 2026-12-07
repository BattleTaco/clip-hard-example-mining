"""The stages, in order. Each one reads what the previous one wrote to the artifacts folder.

prepare -> embed -> slices -> run -> report
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import artifacts_dir
from .data import (
    Split, build_manifest, cross_split_pairs, drop_test_near_duplicates, listing_group, make_group_split, make_split,
    manifest_hash, scan_image_folders, visual_groups,
)
from .embed import EmbeddingStore, class_prompt, load_or_compute
from .evaluate import define_failure_slices, freeze_slices, load_slices, per_class_accuracy
from .index import PoolIndex
from .loop import Context, round0_model
from .tracking import Tracker
from .train import pick_device, predict_proba


def stage_prepare(cfg: dict) -> dict:
    out = artifacts_dir(cfg)
    d = cfg["dataset"]
    manifest = build_manifest(scan_image_folders(d["root"]), d["n_classes"], d["max_per_class"], cfg["split_seed"])
    manifest.to_csv(out / "manifest.csv", index=False)
    if d.get("group_by_listing"):
        # Whole listings to one side, so the same car is never in both train and test.
        groups = [listing_group(i) for i in manifest["id"]]
        split = make_group_split(manifest, d["test_frac"], d["val_frac"], d["seed_frac"], cfg["split_seed"], groups)
    else:
        split = make_split(manifest, d["test_frac"], d["val_frac"], d["seed_frac"], cfg["split_seed"])
    split.save(out / "split_before_dedup.json")
    info = {
        "manifest_sha256": manifest_hash(manifest), "n_images": len(manifest),
        "n_classes": int(manifest["y"].nunique()),
        "split_sizes": {k: len(v) for k, v in split.all_sets().items()},
        "class_counts": manifest.groupby("label").size().to_dict(),
    }
    (out / "prepare.json").write_text(json.dumps(info, indent=1))
    return info


def load_manifest(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(artifacts_dir(cfg) / "manifest.csv")


def stage_embed(cfg: dict, embedder) -> dict:
    """Embed every image and class prompt, drop near-duplicate test images, check neighbor purity."""
    out = artifacts_dir(cfg)
    manifest = load_manifest(cfg)
    store = load_or_compute(out / "emb_images", manifest["id"].tolist(), manifest["path"].tolist(), embedder)
    classes = sorted(manifest.drop_duplicates("y").sort_values("y")["label"].tolist())
    text = embedder.embed_texts([class_prompt(c) for c in classes])
    np.save(out / "text_emb.npy", text)

    d = cfg["dataset"]
    grouping = {}
    if d.get("visual_group_threshold"):
        # Stronger leakage control: rebuild the split so photos that may show the same car (same
        # model-year folder and close in CLIP space, or the same listing title) stay on one side.
        ids = manifest["id"].tolist()
        base = [listing_group(i) for i in ids] if d.get("group_by_listing") else None
        groups = visual_groups(ids, store(ids), float(d["visual_group_threshold"]), base)
        split = make_group_split(manifest, d["test_frac"], d["val_frac"], d["seed_frac"], cfg["split_seed"], groups,
                                 strict_sizes=True)
        check_class_shares(manifest, split, d)
        split.save(out / "split_before_dedup.json")
        sizes = pd.Series(groups).value_counts()
        grouping = {"visual_group_threshold": float(d["visual_group_threshold"]), "n_groups": int(len(sizes)),
                    "largest_group": int(sizes.max()), "images_in_multi_image_groups": int(sizes[sizes > 1].sum())}
    else:
        split = Split.load(out / "split_before_dedup.json")
    split = drop_test_near_duplicates(split, store, float(cfg["dataset"]["near_dup_threshold"]))
    split.save(out / "split.json")
    if grouping:
        # Residual check: test images that still have a same-folder image outside test this close.
        for thr in (0.85, 0.90):
            grouping[f"test_with_same_folder_neighbour_outside_test_ge_{thr}"] = cross_split_pairs(split, store, thr)

    purity = neighbor_purity(manifest, split, store, k=10)
    info = {"embedder": embedder.name, "test_dropped_near_dups": len(split.dropped_test_near_dups),
            "split_sizes": {k: len(v) for k, v in split.all_sets().items()}, "neighbor_purity": purity}
    if grouping:
        info["grouping"] = grouping
    (out / "embed.json").write_text(json.dumps(info, indent=1))
    return info


def check_class_shares(manifest: pd.DataFrame, split: Split, d: dict, min_share: float = 0.8) -> None:
    """Stop if grouping left a class with too few test, val or seed images (groups too big to place)."""
    y_of = dict(zip(manifest["id"], manifest["y"].astype(int)))
    n_c = manifest["y"].value_counts()
    for name, ids, frac in [("test", split.test_ids, d["test_frac"]), ("val", split.val_ids, d["val_frac"]),
                            ("seed", split.seed_ids, d["seed_frac"])]:
        got = pd.Series([y_of[i] for i in ids], dtype=int).value_counts()
        for c, n in n_c.items():
            if got.get(c, 0) < min_share * round(frac * n):
                raise ValueError(f"grouped split gave class {c} only {got.get(c, 0)} {name} images "
                                 f"(target {round(frac * n)}); groups are too large, check the threshold")


def neighbor_purity(manifest: pd.DataFrame, split: Split, store: EmbeddingStore, k: int) -> dict:
    """For seed images: what share of their k nearest pool neighbors share their class?

    Uses labels, so it's an analysis number only. If it's low for the classes the
    model fails on, mining has little to find and that explains the result.
    """
    y_of = dict(zip(manifest["id"], manifest["y"].astype(int)))
    index = PoolIndex(store(split.pool_ids), split.pool_ids)
    pool_y = np.array([y_of[i] for i in split.pool_ids])
    per_class: dict[int, list[float]] = {}
    for sid in split.seed_ids:
        ids, _ = index.search(store([sid])[0], k)
        same = float((pool_y[[index.row[i] for i in ids]] == y_of[sid]).mean())
        per_class.setdefault(y_of[sid], []).append(same)
    by_class = {int(c): float(np.mean(v)) for c, v in sorted(per_class.items())}
    return {"k": k, "overall": float(np.mean([x for v in per_class.values() for x in v])), "per_class": by_class}


def make_context(cfg: dict, slices: list[int] | None = None) -> Context:
    out = artifacts_dir(cfg)
    manifest = load_manifest(cfg)
    store, _ = EmbeddingStore.load(out / "emb_images")
    if slices is None:
        slices = load_slices(out / "failure_slices.json")
    t = cfg.get("tracking", {})
    return Context(
        cfg=cfg, manifest=manifest, split=Split.load(out / "split.json"), store=store,
        text_emb=np.load(out / "text_emb.npy"), slices=slices, out_dir=out,
        device=pick_device(cfg.get("device", "cuda")),
        tracker=Tracker(bool(t.get("mlflow", False)), t.get("experiment", "clip-hem"), t.get("uri")),
    )


def stage_slices(cfg: dict) -> dict:
    """Train the seed-set model once, pick the worst val classes, freeze them."""
    out = artifacts_dir(cfg)
    if (out / "failure_slices.json").exists():
        return {"slice_classes": load_slices(out / "failure_slices.json"), "reused": True}
    ctx = make_context(cfg, slices=[])
    seed = int(cfg["failure_slices"]["from_seed"])
    model = round0_model(ctx, seed)
    val_pred = predict_proba(model, ctx.paths(ctx.split.val_ids), cfg["classifier"], ctx.device).argmax(1)
    pca = per_class_accuracy(ctx.val_y, val_pred, ctx.n_classes)
    slices = define_failure_slices(pca, int(cfg["failure_slices"]["n_worst_classes"]))
    names = ctx.manifest.drop_duplicates("y").sort_values("y")["label"].tolist()
    digest = freeze_slices(out / "failure_slices.json", slices, names,
                           {"seed": seed, "val_acc_per_class": {int(c): float(pca[c]) for c in slices}})
    return {"slice_classes": slices, "sha256": digest, "val_overall_acc": float((val_pred == ctx.val_y).mean())}


def stage_run(cfg: dict, strategies: list[str] | None = None, seeds: list[int] | None = None) -> int:
    from .loop import run_strategy

    ctx = make_context(cfg)
    n = 0
    for seed in seeds or cfg["seeds"]:
        for strategy in strategies or cfg["strategies"]:
            n += len(run_strategy(ctx, strategy, int(seed)))
    return n
