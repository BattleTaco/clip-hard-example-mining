"""Integrity checks on a run's artifacts (complete or partial). Read-only.

    python scripts/verify_run.py . configs/default.yaml

Checks split disjointness, the frozen-slice hash, that saved predictions reproduce the
logged accuracies, batch sizes and membership, labels spent, and that round 0 is the
same shared model for every strategy. A pair rerun after a crash appends a second copy
of its early rounds; that is fine when the copies agree, and the latest one is used.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

repo, cfg_path = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(repo / "src"))
from hem.evaluate import load_slices  # noqa: E402

cfg = yaml.safe_load(cfg_path.read_text())
out = repo / cfg["paths"]["artifacts"]
problems, notes = [], []
man = pd.read_csv(out / "manifest.csv")
y_of = dict(zip(man["id"], man["y"].astype(int)))
split = json.loads((out / "split.json").read_text())
sets = {k: set(split[f"{k}_ids"]) for k in ["seed", "pool", "val", "test"]}
for a in sets:
    for b in sets:
        if a < b and sets[a] & sets[b]:
            problems.append(f"split overlap {a}/{b}: {len(sets[a] & sets[b])}")
notes.append("split sizes " + str({k: len(v) for k, v in sets.items()}))
slices = load_slices(out / "failure_slices.json")  # raises if the hash is off
notes.append(f"slices hash OK, {len(slices)} classes")

test_y = np.array([y_of[i] for i in split["test_ids"]])
R, B = int(cfg["mining"]["rounds"]), int(cfg["mining"]["budget_per_round"])
recs = [json.loads(l) for l in (out / "rounds.jsonl").read_text().splitlines() if l.strip()]
keys = Counter((r["strategy"], r["seed"], r["round"]) for r in recs)
latest = {(r["strategy"], r["seed"], r["round"]): r for r in recs}
for k, n in keys.items():
    if n > 1:
        copies = [r for r in recs if (r["strategy"], r["seed"], r["round"]) == k]
        metrics = [(c["overall_acc"], c["slice_acc"]) for c in copies]
        if len(set(metrics)) > 1:
            problems.append(f"duplicate records disagree for {k}: {metrics}")
        else:
            notes.append(f"{k} recorded {n} times (resumed after a crash), identical")
done_pairs = 0
for s in cfg["strategies"]:
    for seed in cfg["seeds"]:
        d = out / "preds" / s
        if not (d / f"seed{seed}_round{R}.npy").exists():
            continue
        done_pairs += 1
        labeled = set(split["seed_ids"])
        for r in range(R + 1):
            if (s, seed, r) not in keys:
                problems.append(f"missing record {s} seed{seed} round{r}")
            p = np.load(d / f"seed{seed}_round{r}.npy")
            if len(p) != len(test_y):
                problems.append(f"pred length {s} seed{seed} r{r}")
            rec = latest.get((s, seed, r))
            if rec is not None:
                acc = float((p == test_y).mean())
                if abs(acc - rec["overall_acc"]) > 1e-9:
                    problems.append(f"saved preds don't match logged acc {s} seed{seed} r{r}: {acc} vs {rec['overall_acc']}")
                if rec["labels_spent"] != r * B:
                    problems.append(f"labels_spent {s} seed{seed} r{r}")
                for k, v in rec.items():
                    if isinstance(v, float) and np.isnan(v) and k not in ("mining_precision", "batch_diversity"):
                        problems.append(f"nan {k} in {s} seed{seed} r{r}")
            if r > 0:
                batch = json.loads((d / f"seed{seed}_round{r}_batch.json").read_text())
                bs = set(batch)
                if len(batch) != B or len(bs) != B:
                    problems.append(f"batch size {s} seed{seed} r{r}: {len(batch)} ({len(bs)} unique)")
                if bs - sets["pool"]:
                    problems.append(f"batch outside pool {s} seed{seed} r{r}")
                if bs & labeled:
                    problems.append(f"batch repeats labeled ids {s} seed{seed} r{r}")
                labeled |= bs
# Round 0 is one shared model per seed: predictions must be identical across strategies.
for seed in cfg["seeds"]:
    r0 = [np.load(out / "preds" / s / f"seed{seed}_round0.npy") for s in cfg["strategies"]
          if (out / "preds" / s / f"seed{seed}_round0.npy").exists()]
    if len(r0) > 1 and any(not np.array_equal(r0[0], x) for x in r0[1:]):
        problems.append(f"round-0 predictions differ across strategies for seed {seed}")
notes.append(f"{done_pairs} finished (strategy, seed) pairs; {len(recs)} round records")
print(json.dumps({"artifacts": str(out), "notes": notes, "problems": problems}, indent=1))
