"""Measure this machine's training and eval speed, then estimate how long the full run takes.

    python scripts/run_all.py --config configs/default.yaml --stage prepare   # about a minute
    python scripts/benchmark.py --config configs/default.yaml

Uses the config's real classifier settings, resource caps and images, so the numbers
match what the run will do. Takes a few minutes. Doesn't write anything to artifacts
except the manifest that prepare already wrote.

The estimate counts every image pass the run makes (training epochs, test evals,
uncertainty scoring the pool, val predictions for mining) plus a startup cost for
each data loader, which is what dominated the Windows pilot.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from hem.config import load_config  # noqa: E402
from hem.pipeline import load_manifest  # noqa: E402
from hem.resources import apply_limits  # noqa: E402
from hem.train import ImageList, build_model, make_transforms, pick_device  # noqa: E402


def time_loader(paths, labels, tf, batch_size, workers, device, model=None, train=False, max_batches=20):
    """Returns (seconds to first batch, images per second after it)."""
    loader = DataLoader(ImageList(paths, labels, tf), batch_size=batch_size, shuffle=train,
                        num_workers=workers, pin_memory=device == "cuda", persistent_workers=False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4) if train else None
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    loss_fn = torch.nn.CrossEntropyLoss()
    t0 = time.time()
    first, n, t_first = True, 0, 0.0
    model.train(train)
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device, enabled=device == "cuda"):
            if train:
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y)
            else:
                with torch.no_grad():
                    model(x)
        if train:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        if device == "cuda":
            torch.cuda.synchronize()
        if first:
            t_first, first = time.time() - t0, False
            t_steady = time.time()
        else:
            n += len(x)
        if i + 1 >= max_batches:
            break
    rate = n / max(time.time() - t_steady, 1e-9)
    return t_first, rate


def workload(cfg: dict, n_images: int) -> dict:
    d, m = cfg["dataset"], cfg["mining"]
    test, val, seed = (int(n_images * d[k]) for k in ("test_frac", "val_frac", "seed_frac"))
    pool = n_images - test - val - seed
    epochs, rounds, budget = cfg["classifier"]["epochs"], m["rounds"], m["budget_per_round"]
    seeds, strategies = len(cfg["seeds"]), list(cfg["strategies"])
    clip_like = [s for s in strategies if s.startswith("clip_mining")]

    train_imgs = seeds * epochs * seed  # round-0 model per seed, shared
    train_imgs += seeds * len(strategies) * epochs * sum(seed + budget * r for r in range(1, rounds + 1))
    eval_imgs = seeds * len(strategies) * (rounds + 1) * test
    if "uncertainty" in strategies:
        eval_imgs += seeds * rounds * pool
    eval_imgs += seeds * len(clip_like) * rounds * val

    train_loaders = seeds * (1 + len(strategies) * rounds)
    eval_loaders = seeds * len(strategies) * (rounds + 1) + seeds * rounds * (("uncertainty" in strategies) + len(clip_like))
    return {"n_images": n_images, "train_images": train_imgs, "eval_images": eval_imgs,
            "train_loaders": train_loaders, "eval_loaders": eval_loaders}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--batches", type=int, default=20)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    applied = apply_limits(cfg)
    device = pick_device(cfg.get("device", "cuda"))
    c = cfg["classifier"]
    workers = c.get("num_workers", 4)
    print(f"device {device}, {workers} workers, {applied}")

    manifest = load_manifest(cfg)
    rng = np.random.default_rng(0)
    n = min(len(manifest), (args.batches + 1) * c["eval_batch_size"])
    sample = manifest.iloc[rng.permutation(len(manifest))[:n]]
    paths, labels = sample["path"].tolist(), sample["y"].astype(int).tolist()

    model = build_model(c["backbone"], int(manifest["y"].max()) + 1, c.get("pretrained", True)).to(device)
    train_tf, eval_tf = make_transforms(c["image_size"])
    print("timing training loader...", flush=True)
    t_start_tr, r_tr = time_loader(paths, labels, train_tf, c["batch_size"], workers, device, model, True, args.batches)
    print("timing eval loader...", flush=True)
    t_start_ev, r_ev = time_loader(paths, None, eval_tf, c["eval_batch_size"], workers, device, model, False, args.batches)

    w = workload(cfg, len(manifest))
    # Training workers persist across epochs, so a training loader pays startup once.
    hours = (w["train_images"] / r_tr + w["eval_images"] / r_ev
             + w["train_loaders"] * t_start_tr + w["eval_loaders"] * t_start_ev) / 3600
    print()
    print(f"training:  {r_tr:,.0f} images/s, {t_start_tr:.1f} s loader startup")
    print(f"eval:      {r_ev:,.0f} images/s, {t_start_ev:.1f} s loader startup")
    print(f"workload:  {w['n_images']:,} images; {w['train_images']:,} training passes, {w['eval_images']:,} eval passes, "
          f"{w['train_loaders'] + w['eval_loaders']} loader starts")
    print(f"estimate:  about {hours:.1f} hours for the run stage (embed and slices add a little)")
    if r_tr < 300:
        print("note: under 300 images/s usually means image decoding is the bottleneck, not the GPU")


if __name__ == "__main__":
    main()
