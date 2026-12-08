"""Animated summary for the README: what random sampling and CLIP mining actually picked.

    python scripts/make_showcase_gif.py

Uses the visual-grouped VMMRdb run (the one with the strongest leakage control). The images
are real round-1 batches saved by the loop (`preds/<strategy>/seed0_round1_batch.json`), and
the 24 shown from each batch are drawn at random with a fixed seed, so nothing is hand-picked.
The share of failing-class images quoted is over the whole 500-image batch, averaged over the
5 seeds and 3 rounds (`rounds.jsonl`), and the accuracy differences are from `summary.json`.

Output: results/figures/showcase.gif
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "vmmrdb_visual"
RES = ROOT / "results" / "vmmrdb_visual"
OUT = ROOT / "results" / "figures" / "showcase.gif"
INK, INK2, HIT, MISS = "#191919", "#666666", "#1a7f37", "#c8c8c8"
TILE, ROWS, COLS = 200, 3, 8
HOLD_MS, FADE_MS, N_FADE = 3200, 90, 5
RNG_SEED = 2026


def tile(path: Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img.thumbnail((TILE, TILE))
    sq = Image.new("RGB", (TILE, TILE), "white")
    sq.paste(img, ((TILE - img.width) // 2, (TILE - img.height) // 2))
    return np.asarray(sq)


def precision(strategy: str) -> float:
    vals = [r["mining_precision"] for r in map(json.loads, open(RES / "rounds.jsonl"))
            if r["strategy"] == strategy and r["round"] > 0]
    return float(np.mean(vals))


def rest_gap() -> float:
    """Mining minus random on the non-failing classes, final round, mean over seeds."""
    rows = [json.loads(line) for line in open(RES / "rounds.jsonl")]
    last = max(r["round"] for r in rows)
    acc = {s: np.mean([r["rest_acc"] for r in rows if r["strategy"] == s and r["round"] == last])
           for s in ("clip_mining", "random")}
    return 100 * (acc["clip_mining"] - acc["random"])


def pretty(name: str) -> str:
    make, model = name.split("_", 1)
    return f"{make.capitalize()} {model.replace('_', ' ').title()}"


def base_fig(step: int, heading: str):
    fig = plt.figure(figsize=(12, 6.75), dpi=90, facecolor="white")
    fig.text(0.03, 0.93, "Fixing a model's failures by searching for look-alikes",
             color=INK, fontsize=17, fontweight="bold")
    fig.text(0.03, 0.885, "Vehicle classifier on VMMRdb (100 classes), same label budget for every"
             " strategy  |  pre-registered, 5 seeds", color=INK2, fontsize=10.5)
    dots = "   ".join("●" if k == step else "○" for k in range(4))
    fig.text(0.03, 0.82, f"{dots}    {heading}", color=INK, fontsize=14, fontweight="bold")
    return fig


def grid(fig, tiles: list[np.ndarray], hits: list[bool] | None, labels: list[str] | None = None):
    rows = 1 if labels else ROWS
    cols = len(tiles) if labels else COLS
    gs = fig.add_gridspec(rows, cols, left=0.03, right=0.97, top=0.77,
                          bottom=0.40 if labels else 0.18, wspace=0.05, hspace=0.06)
    for k, t in enumerate(tiles):
        ax = fig.add_subplot(gs[k // cols, k % cols])
        ax.imshow(t)
        ax.set_xticks([])
        ax.set_yticks([])
        col = (HIT if hits[k] else MISS) if hits is not None else INK2
        for s in ax.spines.values():
            s.set_color(col)
            s.set_linewidth(3 if hits is not None and hits[k] else 1.5)
        if labels:
            ax.set_xlabel(labels[k], fontsize=9, color=INK)


def to_array(fig) -> np.ndarray:
    fig.canvas.draw()
    out = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return out


def main() -> None:
    man = pd.read_csv(ART / "manifest.csv").set_index("id")
    slices = json.load(open(RES / "failure_slices.json"))
    names = dict(zip(slices["slice_classes"], slices["slice_names"]))
    split = json.load(open(ART / "split.json"))
    summ = json.load(open(RES / "summary.json"))
    rng = np.random.default_rng(RNG_SEED)
    path = lambda i: ROOT / man.at[i, "path"].replace("\\", "/")  # noqa: E731
    in_slice = lambda i: int(man.at[i, "y"]) in names  # noqa: E731
    frames = []

    # 1. where it fails: one validation photo from each of 6 failing classes, drawn at random
    cls = rng.choice(sorted(names), 6, replace=False)
    val = pd.Series(split["val_ids"])
    ys = man.loc[val, "y"].to_numpy()
    picks = [rng.choice(val[ys == c].to_numpy()) for c in cls]
    fig = base_fig(0, "Find where it fails")
    grid(fig, [tile(path(i)) for i in picks], None, [pretty(names[c]) for c in cls])
    fig.text(0.03, 0.27, "After training on 6,000 labeled photos, the model gets 61% overall but"
             " only 41% on its\n20 worst classes (6 shown). Those 20 are frozen before any"
             " new labels are picked.", color=INK, fontsize=12, linespacing=1.4)
    frames.append(to_array(fig))

    # 2 and 3. what each strategy actually picked in round 1 (seed 0)
    for step, (strategy, head, how) in enumerate([
        ("random", "Random: 500 new labels", "Picked at random from 39,000 unlabeled photos"),
        ("clip_mining", "CLIP mining: the same 500 labels",
         "Nearest CLIP neighbours of the photos it got wrong"),
    ], start=1):
        batch = json.load(open(ART / "preds" / strategy / "seed0_round1_batch.json"))
        shown = rng.choice(batch, ROWS * COLS, replace=False)
        fig = base_fig(step, head)
        grid(fig, [tile(path(i)) for i in shown], [in_slice(i) for i in shown])
        p = precision(strategy)
        fig.text(0.03, 0.075, f"{how}. Green = one of the 20 failing classes.\n"
                 f"Across all batches, {p:.0%} of the picks land on a failing class.",
                 color=INK, fontsize=12, linespacing=1.4)
        frames.append(to_array(fig))

    # 4. what it bought, with the cost
    v = summ["verdict"]["per_seed"]
    sl = 100 * np.mean(v["clip_mining_minus_random_slice"])
    ov = 100 * np.mean(v["clip_mining_minus_random_overall"])
    rest = rest_gap()
    fig = base_fig(3, "What it bought, and what it cost")
    ax = fig.add_axes([0.22, 0.26, 0.44, 0.48])
    vals = (sl, rest, ov)
    bars = ax.barh(["20 failing classes", "other 80 classes", "all 100 classes"], vals,
                   color=[HIT, "#b35900", INK2], height=0.55)
    ax.tick_params(axis="y", labelsize=12)
    ax.axvline(0, color=INK2, lw=1)
    ax.invert_yaxis()
    for b, val_ in zip(bars, vals):
        ax.text(val_ + (0.15 if val_ > 0 else -0.15), b.get_y() + b.get_height() / 2,
                f"{val_:+.1f}", va="center", ha="left" if val_ > 0 else "right", fontsize=13,
                color=INK, fontweight="bold")
    ax.set_xlim(-4, 7)
    ax.set_xlabel("accuracy points vs random, final round (mean of 5 seeds)", color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.70, 0.62, "Beats random on the failing\nclasses in all 5 runs, and\nbeats CLIP's"
             " text side alone.", color=INK, fontsize=12, linespacing=1.4, va="top")
    fig.text(0.70, 0.42, "Not free: the other 80 classes\npay for it, and the\n"
             "pre-registered guardrail fails.", color="#b35900", fontsize=12, linespacing=1.4,
             va="top")
    fig.text(0.03, 0.075, "Most of the gain comes from where the labels go, not from better"
             " images.\nFull results, a second dataset (Stanford Cars) and every check are in"
             " the README.", color=INK, fontsize=12, linespacing=1.4)
    frames.append(to_array(fig))

    seq, dur = [], []
    for k, cur in enumerate(frames):
        seq.append(cur)
        dur.append(HOLD_MS + (1200 if k == len(frames) - 1 else 0))
        nxt = frames[(k + 1) % len(frames)]
        for t in np.linspace(0, 1, N_FADE + 2)[1:-1]:
            seq.append(((1 - t) * cur + t * nxt).astype(np.uint8))
            dur.append(FADE_MS)
    pal = [Image.fromarray(f).quantize(colors=192, method=Image.Quantize.MEDIANCUT) for f in seq]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pal[0].save(OUT, save_all=True, append_images=pal[1:], duration=dur, loop=0, optimize=True)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
