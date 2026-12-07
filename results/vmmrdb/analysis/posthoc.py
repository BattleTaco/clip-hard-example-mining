"""Post-hoc checks B3/B4 plus label reallocation, on the main run's saved artifacts. Exploratory, not pre-registered tests."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "src"))
from hem.embed import EmbeddingStore  # noqa: E402
from hem.evaluate import paired_difference_ci_two_level  # noqa: E402

out = repo / "artifacts" / "vmmrdb"
ana = out / "analysis"
ana.mkdir(exist_ok=True)
man = pd.read_csv(out / "manifest.csv")
y_of = dict(zip(man["id"], man["y"].astype(int)))
split = json.loads((out / "split.json").read_text())
slices = json.loads((out / "failure_slices.json").read_text())["slice_classes"]
test = split["test_ids"]
ty = np.array([y_of[i] for i in test])
mask = np.isin(ty, slices)
seeds, R, B = [0, 1, 2, 3, 4], 3, 500
strategies = ["random", "uncertainty", "clip_mining", "clip_mining_no_dedup", "clip_mining_pseudo",
              "clip_mining_no_rerank", "clip_text_only"]
store, _ = EmbeddingStore.load(out / "emb_images")


def correct(s, rnd=R):
    return np.stack([(np.load(out / "preds" / s / f"seed{k}_round{rnd}.npy") == ty).astype(float) for k in seeds])


def batch(s, k, r):
    return json.loads((out / "preds" / s / f"seed{k}_round{r}_batch.json").read_text())


res = {}
T = store(test)

# 1. Where did the labels go? Slice-class labels bought per strategy (all rounds) and per-class gains.
alloc = {}
for s in strategies:
    n_slice = []
    for k in seeds:
        ids = [i for r in range(1, R + 1) for i in batch(s, k, r)]
        n_slice.append(int(np.isin([y_of[i] for i in ids], slices).sum()))
    alloc[s] = {"slice_labels_mean": float(np.mean(n_slice)), "of_total": R * B}
res["label_allocation"] = alloc
base = correct("random")
for s in strategies[1:]:
    c = correct(s)
    gain = float((c[:, mask] - base[:, mask]).mean())
    extra = alloc[s]["slice_labels_mean"] - alloc["random"]["slice_labels_mean"]
    alloc[s]["slice_gain_vs_random"] = gain
    alloc[s]["extra_slice_labels_vs_random"] = extra
    alloc[s]["slice_points_per_100_extra_labels"] = 100 * 100 * gain / extra if extra > 0 else None
    loss = float((c[:, ~mask] - base[:, ~mask]).mean())
    alloc[s]["rest_change_vs_random"] = loss

# 2. Near-duplicates of test images among picked batches (B3).
def max_cos_to_test(ids):
    if not ids:
        return np.array([])
    V = store(ids)
    m = np.full(len(ids), -1.0, dtype=np.float32)
    for st in range(0, len(T), 4096):
        m = np.maximum(m, (V @ T[st:st + 4096].T).max(axis=1))
    return m

near = {}
for s in strategies:
    vals = np.concatenate([max_cos_to_test([i for r in range(1, R + 1) for i in batch(s, k, r)]) for k in seeds])
    near[s] = {"picked_max_cos_to_test_p50": float(np.median(vals)), "share_ge_0.90": float((vals >= 0.90).mean()),
               "share_ge_0.93": float((vals >= 0.93).mean())}
res["picked_near_test"] = near

# Test images with a close pool neighbour (0.90 to 0.95; >=0.95 were already dropped). Recompute main diff without them.
P = store(split["pool_ids"])
tmax = np.full(len(test), -1.0, dtype=np.float32)
for st in range(0, len(P), 4096):
    tmax = np.maximum(tmax, (T @ P[st:st + 4096].T).max(axis=1))
keep = tmax < 0.90
sens = {"n_test_with_pool_neighbour_0.90_0.95": int((~keep).sum()),
        "n_slice_test_kept": int((keep & mask).sum()), "n_slice_test": int(mask.sum())}
cm, cr, cu = correct("clip_mining"), correct("random"), correct("uncertainty")
for name, m in [("all", mask), ("no_close_neighbour", mask & keep)]:
    for bname, b in [("random", cr), ("uncertainty", cu)]:
        mean, lo, hi = paired_difference_ci_two_level(cm[:, m], b[:, m], 4000)
        sens[f"clip_minus_{bname}_slice_{name}"] = [round(mean, 4), round(lo, 4), round(hi, 4)]
res["near_dup_sensitivity"] = sens

# 3. Mining precision vs slice gain per seed (B4).
recs = pd.DataFrame([json.loads(l) for l in (out / "rounds.jsonl").read_text().splitlines() if l.strip()])
recs = recs.drop_duplicates(["strategy", "seed", "round"], keep="last")
rows = []
for s in ["clip_mining", "clip_mining_no_dedup", "clip_mining_pseudo", "clip_mining_no_rerank", "clip_text_only",
          "uncertainty"]:
    for k in seeds:
        prec = float(recs[(recs.strategy == s) & (recs.seed == k) & (recs["round"] > 0)]["mining_precision"].mean())
        g = float((correct(s)[k, mask] - base[k, mask]).mean())
        rows.append({"strategy": s, "seed": k, "precision": prec, "slice_gain_vs_random": g})
df = pd.DataFrame(rows)
res["precision_vs_gain"] = {"pearson_r_all": float(np.corrcoef(df.precision, df.slice_gain_vs_random)[0, 1]),
                            "by_strategy": df.groupby("strategy")[["precision", "slice_gain_vs_random"]].mean().round(4).to_dict(orient="index")}
df.to_csv(ana / "precision_vs_gain.csv", index=False)

(ana / "posthoc.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
