"""Dataset scanning, the class subset, splits, and the label oracle.

The whole experiment is a simulation of labeling: the pool has labels, but a
strategy only gets to see the ones it pays for. LabelOracle is the only object
that hands pool labels out, and it counts every one.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_YEAR_SUFFIX = re.compile(r"[_\s-]?(19|20)\d{2}$")


def folder_to_label(folder: str) -> str:
    """VMMRdb folders look like 'honda_civic_2005'. Drop the year."""
    return _YEAR_SUFFIX.sub("", folder.strip().lower())


def scan_image_folders(root: str | Path) -> pd.DataFrame:
    """One row per image: id (path relative to root), path, label."""
    root = Path(root)
    rows = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        label = folder_to_label(folder.name)
        for img in sorted(folder.rglob("*")):
            if img.suffix.lower() in IMAGE_EXTS:
                rows.append({"id": str(img.relative_to(root)), "path": str(img), "label": label})
    if not rows:
        raise FileNotFoundError(f"No images found under {root}")
    return pd.DataFrame(rows)


def build_manifest(df: pd.DataFrame, n_classes: int, max_per_class: int, seed: int) -> pd.DataFrame:
    """Keep the n most frequent classes and cap each one. Ties break by name so it's deterministic."""
    counts = df.groupby("label").size().reset_index(name="n")
    counts = counts.sort_values(["n", "label"], ascending=[False, True])
    keep = counts["label"].head(n_classes).tolist()
    parts = []
    for label in sorted(keep):
        g = df[df["label"] == label]
        parts.append(g.sample(n=min(len(g), max_per_class), random_state=seed))
    capped = pd.concat(parts).sort_values("id").reset_index(drop=True)
    classes = sorted(keep)
    capped["y"] = capped["label"].map({c: i for i, c in enumerate(classes)})
    return capped


def manifest_hash(manifest: pd.DataFrame) -> str:
    payload = "\n".join(f"{i}\t{l}" for i, l in zip(manifest["id"], manifest["label"]))
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class Split:
    seed_ids: list[str]
    pool_ids: list[str]
    val_ids: list[str]
    test_ids: list[str]
    dropped_test_near_dups: list[str] = field(default_factory=list)

    def all_sets(self) -> dict[str, list[str]]:
        return {"seed": self.seed_ids, "pool": self.pool_ids, "val": self.val_ids, "test": self.test_ids}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Split":
        return cls(**json.loads(Path(path).read_text()))


def make_split(manifest: pd.DataFrame, test_frac: float, val_frac: float, seed_frac: float, seed: int) -> Split:
    """Test first, then val and seed from what's left, then the pool. All stratified by class.

    Fractions are of the whole manifest, so changing seed_frac never moves the test set.
    """
    ids = manifest["id"].to_numpy()
    y = manifest["y"].to_numpy()
    rest, test, y_rest, _ = train_test_split(ids, y, test_size=test_frac, stratify=y, random_state=seed)
    n = len(ids)
    rest, val, y_rest, _ = train_test_split(
        rest, y_rest, test_size=round(val_frac * n), stratify=y_rest, random_state=seed + 1
    )
    pool, seed_set = train_test_split(
        rest, test_size=round(seed_frac * n), stratify=y_rest, random_state=seed + 2
    )
    return Split(sorted(seed_set.tolist()), sorted(pool.tolist()), sorted(val.tolist()), sorted(test.tolist()))


def drop_test_near_duplicates(split: Split, emb_of, threshold: float, chunk: int = 4096,
                              max_drop_frac: float = 0.3) -> Split:
    """Drop any test image with a near-twin anywhere outside test.

    emb_of(ids) -> (n, d) L2-normalized array. Listing photos get reposted, so this matters here.
    If more than max_drop_frac of test goes, stop: either the threshold is wrong or the
    dataset is mostly reposts, and both need a human look before anything trains.
    """
    others = split.seed_ids + split.val_ids + split.pool_ids
    o = emb_of(others)
    t = emb_of(split.test_ids)
    max_sim = np.full(len(t), -1.0, dtype=np.float32)
    for start in range(0, len(o), chunk):
        sims = t @ o[start:start + chunk].T
        max_sim = np.maximum(max_sim, sims.max(axis=1))
    keep = max_sim < threshold
    kept = [i for i, k in zip(split.test_ids, keep) if k]
    dropped = [i for i, k in zip(split.test_ids, keep) if not k]
    if split.test_ids and len(dropped) / len(split.test_ids) > max_drop_frac:
        raise ValueError(
            f"near-duplicate check would drop {len(dropped)}/{len(split.test_ids)} test images "
            f"at threshold {threshold}; check the threshold before going further"
        )
    return Split(split.seed_ids, split.pool_ids, split.val_ids, kept, split.dropped_test_near_dups + dropped)


class LabelOracle:
    """Hands out labels and counts what they cost.

    Seed and val labels are free (they're labeled from the start). Pool labels cost
    one unit each, and only reveal() gives them out. peek_for_analysis() exists for
    after-the-fact metrics like mining precision; strategies must never call it.
    """

    def __init__(self, labels: dict[str, int], free_ids: set[str]):
        self._labels = dict(labels)
        self._free = set(free_ids)
        self.revealed: set[str] = set()

    @property
    def spent(self) -> int:
        return len(self.revealed)

    def free_label(self, i: str) -> int:
        if i not in self._free:
            raise KeyError(f"{i} is not a free (seed/val) id; use reveal()")
        return self._labels[i]

    def reveal(self, ids: list[str]) -> dict[str, int]:
        out = {}
        for i in ids:
            if i in self._free:
                raise ValueError(f"{i} is already labeled; strategies should never pick it")
            self.revealed.add(i)
            out[i] = self._labels[i]
        return out

    def peek_for_analysis(self, ids: list[str]) -> list[int]:
        return [self._labels[i] for i in ids]
