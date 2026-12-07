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


_LISTING_SUFFIX = re.compile(r"_[0-9A-Za-z]{5}_[0-9A-Za-z]{11}_\d+x\d+\.\w+$")


def listing_group(image_id: str) -> str:
    """Best-effort listing key: model-year folder plus the listing title in the filename.

    Listing-style names look like '2007 toyota tundra_00E0E_ai7YZfWPqcD_600x450.jpg'; photos of
    one car share folder and title. Names without a title ('00E0E_ai7Y..._600x450.jpg',
    'ford_f150_2004_12.jpg') carry no listing information and stay their own group. Titles are
    generic, so different sellers can share a group: that only makes the split stricter.
    """
    p = Path(image_id)
    name = p.name
    title = _LISTING_SUFFIX.sub("", name)
    if title == name or not title.strip():
        return image_id
    return f"{p.parent.as_posix()}|{title.strip().lower()}"


def make_group_split(manifest: pd.DataFrame, test_frac: float, val_frac: float, seed_frac: float, seed: int,
                     groups: list[str] | np.ndarray, strict_sizes: bool = False) -> Split:
    """Like make_split, but whole groups (listings) go to one side, so no car is in both train and test.

    Per class, groups are shuffled and handed to test, then val, then seed until each reaches its
    share of the class; the rest is pool. Group sizes are small, so shares land within a few images.
    """
    df = pd.DataFrame({"id": manifest["id"].to_numpy(), "y": manifest["y"].to_numpy(), "g": np.asarray(groups)})
    if df.groupby("g")["y"].nunique().max() > 1:
        raise ValueError("a group spans more than one class")
    rng = np.random.default_rng(seed)
    out = {"test": [], "val": [], "seed": [], "pool": []}
    for _, cdf in df.groupby("y", sort=True):
        n_c = len(cdf)
        targets = [("test", round(test_frac * n_c)), ("val", round(val_frac * n_c)), ("seed", round(seed_frac * n_c))]
        members = cdf.groupby("g", sort=True)["id"].apply(list)
        order = rng.permutation(len(members))
        t, filled = 0, 0
        fill = {name: 0 for name, _ in targets}
        for gi in order:
            ids = members.iloc[gi]
            if strict_sizes:
                # A group goes to the first of test, val, seed it fits into without overshooting;
                # otherwise to the pool. Sizes land on target even when visual grouping makes
                # large groups; large groups end up in the pool, never split.
                name = next((n for n, cap in targets if fill[n] + len(ids) <= cap), "pool")
                if name != "pool":
                    fill[name] += len(ids)
            else:
                while t < len(targets) and filled >= targets[t][1]:
                    t, filled = t + 1, 0
                name = targets[t][0] if t < len(targets) else "pool"
                filled += len(ids)
            out[name] += ids
    return Split(sorted(out["seed"]), sorted(out["pool"]), sorted(out["val"]), sorted(out["test"]))


def visual_groups(ids: list[str], emb: np.ndarray, threshold: float, base_groups: list[str] | None = None) -> list[str]:
    """Join images that may show the same car: same model-year folder and CLIP cosine >= threshold.

    Connected components, so chains join too. Starts from base_groups (the listing titles) when
    given. Only compares within a folder: same-car photos found in the visual check always
    shared a folder, and comparing across folders would merge different model years.
    """
    n = len(ids)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    if base_groups is not None:
        first: dict[str, int] = {}
        for r, g in enumerate(base_groups):
            union(first.setdefault(g, r), r)
    folders: dict[str, list[int]] = {}
    for r, i in enumerate(ids):
        folders.setdefault(Path(i).parent.as_posix(), []).append(r)
    emb = np.asarray(emb, dtype=np.float32)
    for rows in folders.values():
        if len(rows) < 2:
            continue
        rows_a = np.array(rows)
        sims = emb[rows_a] @ emb[rows_a].T
        a, b = np.where(np.triu(sims >= threshold, 1))
        for x, y in zip(a, b):
            union(int(rows_a[x]), int(rows_a[y]))
    roots = [find(r) for r in range(n)]
    return [f"v{r}" for r in roots]


def cross_split_pairs(split: "Split", emb_of, threshold: float, chunk: int = 4096) -> int:
    """Test images with an image outside test in the same folder at cosine >= threshold (residual leakage check)."""
    others = split.seed_ids + split.val_ids + split.pool_ids
    of = {}
    for i in others:
        of.setdefault(Path(i).parent.as_posix(), []).append(i)
    mats = {f: emb_of(c) for f, c in of.items()}
    n = 0
    for tid in split.test_ids:
        m = mats.get(Path(tid).parent.as_posix())
        if m is not None and float((m @ emb_of([tid])[0]).max()) >= threshold:
            n += 1
    return n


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
