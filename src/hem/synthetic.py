"""A tiny fake dataset and embedder so the whole pipeline can run on a CPU in seconds.

Nothing here produces a real result. It exists so tests can push data through
every stage and catch wiring bugs before the 5090 spends hours on them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def make_synthetic_dataset(root: str | Path, n_classes: int = 6, per_class: int = 60, size: int = 32,
                           seed: int = 0, n_reposts: int = 5) -> dict[str, tuple[float, float, float]]:
    """Folders like 'make0_model0_2010' of solid-ish color images. Classes 0 and 1 share
    nearly the same color, so the model confuses them and they become failure slices.
    A few images get reposted under a new name to exercise near-duplicate removal."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    colors = {}
    for c in range(n_classes):
        base = rng.uniform(0.1, 0.9, size=3)
        if c == 1:
            base = colors["make0_model0"] + 0.03
        label = f"make{c}_model{c}"
        colors[label] = base
        folder = root / f"{label}_{2010 + c % 3}"
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            img = np.clip(base + rng.normal(0, 0.08, size=(size, size, 3)), 0, 1)
            # A random distractor patch per image, like clutter in a listing photo,
            # so images of one class don't all embed to the same point.
            ph, pw = rng.integers(size // 4, size // 2, size=2)
            y0, x0 = rng.integers(0, size - ph), rng.integers(0, size - pw)
            img[y0:y0 + ph, x0:x0 + pw] = rng.uniform(0, 1, size=3)
            Image.fromarray((img * 255).astype(np.uint8)).save(folder / f"{i:04d}.png")
        for j in range(n_reposts if c == 0 else 0):
            src = folder / f"{j:04d}.png"
            Image.open(src).save(folder / f"repost_{j:04d}.png")
    return {k: tuple(float(x) for x in v) for k, v in colors.items()}


class FakeEmbedder:
    """Embeds an image as its mean color on a 2x2 grid plus a little noise.
    Text prompts map to the color their class was generated with."""

    name = "fake-color-embedder"

    def __init__(self, class_colors: dict[str, tuple[float, float, float]], dim: int = 16, seed: int = 0):
        self.class_colors = class_colors
        rng = np.random.default_rng(seed)
        self.proj = rng.normal(size=(12, dim)).astype(np.float32)

    def _project(self, feats: np.ndarray) -> np.ndarray:
        v = (feats - 0.5) @ self.proj
        return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)

    def embed_images(self, paths: list[str]) -> np.ndarray:
        feats = []
        for p in paths:
            a = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0
            h, w = a.shape[0] // 2, a.shape[1] // 2
            feats.append(np.concatenate([a[:h, :w].mean((0, 1)), a[:h, w:].mean((0, 1)),
                                         a[h:, :w].mean((0, 1)), a[h:, w:].mean((0, 1))]))
        return self._project(np.array(feats))

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        feats = []
        for t in texts:
            label = t.removeprefix("a photo of a ").split(",")[0].replace(" ", "_")
            feats.append(np.tile(np.array(self.class_colors[label]), 4))
        return self._project(np.array(feats))
