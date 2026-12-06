"""Turn saved predictions into the results table, the verdict, and one figure.

The decision rules are the ones in docs/experiment_plan.md, applied as written,
including the 2026-12-06 amendment made before the full run's report was read:

- Primary CIs resample seeds and test images (two-level bootstrap). The image-only
  CI is kept as a secondary column for comparison.
- The verdict uses the final round. The mean over rounds 1..R (area under the slice
  curve; round 0 is the same model for every strategy) is a secondary summary.
- Per-seed paired differences are printed; if they disagree in sign while the CI
  clears zero, the report says so.
- Accuracy on the classes that were not targeted ("rest") gets its own paired CI,
  reported next to the guardrail. It does not change the verdict.
- clip_text_only (CLIP zero-shot targeting, no image query) is compared with
  clip_mining and random as a secondary finding. It does not change the verdict.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import artifacts_dir
from .data import Split
from .evaluate import load_slices, paired_difference_ci, paired_difference_ci_two_level, per_seed_differences


def _correct(out: Path, strategy: str, seeds: list[int], rnd: int, test_y: np.ndarray) -> np.ndarray | None:
    rows = []
    for s in seeds:
        p = out / "preds" / strategy / f"seed{s}_round{rnd}.npy"
        if not p.exists():
            return None
        rows.append((np.load(p) == test_y).astype(float))
    return np.stack(rows)


def _acc_ci(c: np.ndarray, n_boot: int) -> tuple[float, float, float]:
    """Accuracy with a two-level (seed and image) CI: a paired difference against all-wrong."""
    return paired_difference_ci_two_level(c, np.zeros_like(c), n_boot)


def build_report(cfg: dict) -> dict:
    out = artifacts_dir(cfg)
    manifest = pd.read_csv(out / "manifest.csv")
    split = Split.load(out / "split.json")
    slices = load_slices(out / "failure_slices.json")
    y_of = dict(zip(manifest["id"], manifest["y"].astype(int)))
    test_y = np.array([y_of[i] for i in split.test_ids])
    mask = np.isin(test_y, slices)
    seeds = [int(s) for s in cfg["seeds"]]
    rounds = int(cfg["mining"]["rounds"])
    budget = int(cfg["mining"]["budget_per_round"])
    n_boot = int(cfg.get("report", {}).get("n_resamples", 10_000))

    table = []
    final, curve = {}, {}
    for strategy in cfg["strategies"]:
        per_round = []
        for rnd in range(rounds + 1):
            c = _correct(out, strategy, seeds, rnd, test_y)
            if c is None:
                continue
            per_round.append((rnd, c))
            s_mean, s_lo, s_hi = _acc_ci(c[:, mask], n_boot)
            o_mean, o_lo, o_hi = _acc_ci(c, n_boot)
            r_mean, r_lo, r_hi = _acc_ci(c[:, ~mask], n_boot)
            table.append({"strategy": strategy, "round": rnd, "labels_spent": rnd * budget,
                          "slice_acc": s_mean, "slice_lo": s_lo, "slice_hi": s_hi,
                          "overall_acc": o_mean, "overall_lo": o_lo, "overall_hi": o_hi,
                          "rest_acc": r_mean, "rest_lo": r_lo, "rest_hi": r_hi})
            if rnd == rounds:
                final[strategy] = c
        later = [c for r, c in per_round if r > 0]
        if rounds > 0 and len(later) == rounds:
            curve[strategy] = np.mean(later, axis=0)
    df = pd.DataFrame(table)

    diag = _diagnostics(out)
    verdict = _verdict(cfg, final, curve, mask, n_boot)
    summary = {"n_seeds": len(seeds), "slice_classes": slices, "n_test": int(len(test_y)),
               "n_test_slice": int(mask.sum()), "verdict": verdict, "diagnostics": diag,
               "clip_zero_shot": _clip_zero_shot(out, split.test_ids, test_y, mask),
               "exploratory": {
                   "label_allocation": _label_allocation(out, cfg, y_of, slices, final, mask),
                   "near_copy_sensitivity": _near_copy_sensitivity(out, split, mask, final, cfg, n_boot),
               }}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    df.to_csv(out / "results_table.csv", index=False)
    _write_markdown(out / "report.md", df, summary)
    _plot(out / "slice_curve.png", df)
    return summary


def _label_allocation(out: Path, cfg: dict, y_of: dict, slices: list[int], final: dict, mask: np.ndarray) -> dict:
    """How many of each strategy's pool labels went to slice classes, and slice/rest change per label vs random.

    Added after the main run's report was read: the main run's slice gain tracked how many labels
    each strategy spent on the failing classes. Uses pool labels after the fact, analysis only.
    """
    seeds, rounds = [int(s) for s in cfg["seeds"]], int(cfg["mining"]["rounds"])
    res = {}
    for strategy in cfg["strategies"]:
        counts = []
        for s in seeds:
            ids = []
            for r in range(1, rounds + 1):
                p = out / "preds" / strategy / f"seed{s}_round{r}_batch.json"
                if not p.exists():
                    break
                ids += json.loads(p.read_text())
            else:
                counts.append(int(np.isin([y_of[i] for i in ids], slices).sum()))
        if counts:
            res[strategy] = {"slice_labels": float(np.mean(counts)), "total_labels": rounds * int(cfg["mining"]["budget_per_round"])}
    if "random" in res and "random" in final:
        base = final["random"]
        for strategy, r in res.items():
            if strategy == "random" or strategy not in final:
                continue
            extra = r["slice_labels"] - res["random"]["slice_labels"]
            gain = float((final[strategy][:, mask] - base[:, mask]).mean())
            r["slice_gain_vs_random"] = gain
            r["rest_change_vs_random"] = float((final[strategy][:, ~mask] - base[:, ~mask]).mean())
            r["slice_points_per_100_extra_slice_labels"] = 1e4 * gain / extra if extra > 0 else None
    return res


def _near_copy_sensitivity(out: Path, split: Split, mask: np.ndarray, final: dict, cfg: dict, n_boot: int) -> dict:
    """Main comparisons restricted to slice test images with no pool image at cosine >= threshold.

    Listing sites hold several photos of the same car and the split is per image, so a mining
    strategy can win by labeling pool photos of the very cars in test. Images at >= the near-dup
    threshold (0.95) are already dropped from test; this asks whether the result survives a
    stricter cut. The subset depends only on the split, never on a strategy's picks.
    """
    thr = float(cfg.get("report", {}).get("near_copy_threshold", 0.90))
    try:
        from .embed import EmbeddingStore

        store, _ = EmbeddingStore.load(out / "emb_images")
    except (FileNotFoundError, KeyError, ValueError):
        return {}
    T, P = store(split.test_ids), store(split.pool_ids)
    tmax = np.full(len(T), -1.0, dtype=np.float32)
    for st in range(0, len(P), 4096):
        tmax = np.maximum(tmax, (T @ P[st:st + 4096].T).max(axis=1))
    keep = mask & (tmax < thr)
    res = {"threshold": thr, "n_slice_test": int(mask.sum()), "n_slice_test_kept": int(keep.sum())}
    if keep.sum() == 0:
        return res
    for a, b in [("clip_mining", "random"), ("clip_mining", "uncertainty"), ("clip_mining", "clip_text_only"),
                 ("uncertainty", "random")]:
        if a in final and b in final:
            mean, lo, hi = paired_difference_ci_two_level(final[a][:, keep], final[b][:, keep], n_boot)
            res[f"{a}_minus_{b}_slice"] = {"mean": mean, "lo": lo, "hi": hi,
                                           "per_seed": per_seed_differences(final[a][:, keep], final[b][:, keep])}
    return res


def _clip_zero_shot(out: Path, test_ids: list[str], test_y: np.ndarray, mask: np.ndarray) -> dict:
    """Context only: how well CLIP's text side alone classifies the test images.

    Not a strategy and not compared statistically. A high number on the slice classes
    means CLIP already knows them, which is what the text judge and clip_text_only lean on.
    """
    try:
        from .embed import EmbeddingStore

        store, _ = EmbeddingStore.load(out / "emb_images")
        text_emb = np.load(out / "text_emb.npy")
        pred = (store(test_ids) @ text_emb.T).argmax(axis=1)
    except (FileNotFoundError, KeyError, ValueError):
        return {}
    ok = pred == test_y
    return {"overall_acc": float(ok.mean()), "slice_acc": float(ok[mask].mean()) if mask.any() else float("nan"),
            "rest_acc": float(ok[~mask].mean()) if (~mask).any() else float("nan")}


def _diagnostics(out: Path) -> dict:
    path = out / "rounds.jsonl"
    if not path.exists():
        return {}
    recs = pd.DataFrame([json.loads(l) for l in path.read_text().splitlines() if l.strip()])
    recs = recs.drop_duplicates(["strategy", "seed", "round"], keep="last")
    recs = recs[recs["round"] > 0]
    cols = [c for c in ["mining_precision", "batch_diversity"] if c in recs]
    return recs.groupby("strategy")[cols].mean().round(4).to_dict(orient="index") if cols else {}


def _verdict(cfg: dict, final: dict, curve: dict, mask: np.ndarray, n_boot: int) -> dict:
    margin = float(cfg.get("report", {}).get("guardrail_margin", 0.01))
    all_imgs = np.ones_like(mask)
    v: dict = {"ci_method": "two-level bootstrap over seeds and test images",
               "per_seed": {}, "images_only": {}, "secondary": {}}

    def diff(a, b, m, key, source=final):
        """Primary (two-level) paired CI, plus per-seed differences and the image-only CI on the side."""
        if a not in source or b not in source:
            return None
        xa, xb = source[a][:, m], source[b][:, m]
        mean, lo, hi = paired_difference_ci_two_level(xa, xb, n_boot)
        v["per_seed"][key] = per_seed_differences(xa, xb)
        i_mean, i_lo, i_hi = paired_difference_ci(xa, xb, n_boot)
        v["images_only"][key] = {"mean": i_mean, "lo": i_lo, "hi": i_hi}
        return {"mean": mean, "lo": lo, "hi": hi}

    # Primary comparisons and ablations (final round), as in the original plan.
    for base in ["random", "uncertainty"]:
        v[f"clip_mining_minus_{base}_slice"] = diff("clip_mining", base, mask, f"clip_mining_minus_{base}_slice")
        v[f"clip_mining_minus_{base}_overall"] = diff("clip_mining", base, all_imgs, f"clip_mining_minus_{base}_overall")
    v["dedup_ablation_slice"] = diff("clip_mining", "clip_mining_no_dedup", mask, "dedup_ablation_slice")
    v["rerank_text_minus_pseudo_slice"] = diff("clip_mining", "clip_mining_pseudo", mask, "rerank_text_minus_pseudo_slice")
    v["rerank_text_minus_none_slice"] = diff("clip_mining", "clip_mining_no_rerank", mask, "rerank_text_minus_none_slice")

    # Secondary, declared 2026-12-06 before the report was read. None of these change the call.
    sec = v["secondary"]
    for base in ["random", "uncertainty"]:
        sec[f"clip_mining_minus_{base}_rest"] = diff("clip_mining", base, ~mask, f"clip_mining_minus_{base}_rest")
        sec[f"clip_mining_minus_{base}_slice_curve"] = diff(
            "clip_mining", base, mask, f"clip_mining_minus_{base}_slice_curve", source=curve)
    sec["clip_mining_minus_text_only_slice"] = diff("clip_mining", "clip_text_only", mask,
                                                    "clip_mining_minus_text_only_slice")
    sec["text_only_minus_random_slice"] = diff("clip_text_only", "random", mask, "text_only_minus_random_slice")
    v["secondary_findings"] = _secondary_findings(sec, margin)

    beats = [v[f"clip_mining_minus_{b}_slice"] for b in ["random", "uncertainty"]]
    guards = [v[f"clip_mining_minus_{b}_overall"] for b in ["random", "uncertainty"]]
    if all(beats) and all(guards):
        works = all(b["lo"] > 0 for b in beats)
        guard_ok = all(g["lo"] > -margin for g in guards)
        if works and guard_ok:
            call = "CLIP mining works: beats both baselines on the failure slices, guardrail holds."
        elif works:
            call = "CLIP mining helps the slices but breaks the overall-accuracy guardrail."
        elif beats[0]["lo"] > 0:
            call = "CLIP mining beats random but not uncertainty sampling. That's the finding."
        else:
            call = "CLIP mining does not beat random on the failure slices."
        v["call"] = call
        v["guardrail_margin"] = margin
        v["caveats"] = _seed_caveats(v)
    return v


def _seed_caveats(v: dict) -> list[str]:
    """Flag primary comparisons whose CI clears zero while individual seeds disagree in sign."""
    out = []
    for key in ["clip_mining_minus_random_slice", "clip_mining_minus_uncertainty_slice"]:
        ci, seeds = v.get(key), v["per_seed"].get(key)
        if not ci or not seeds:
            continue
        clears = ci["lo"] > 0 or ci["hi"] < 0
        signs = {np.sign(s) for s in seeds}
        if clears and len(signs) > 1:
            out.append(f"{key}: the CI excludes zero but the per-seed differences disagree in sign "
                       f"({', '.join(f'{s:+.3f}' for s in seeds)}). Read the result as fragile.")
    return out


def _secondary_findings(sec: dict, margin: float) -> list[str]:
    lines = []
    t = sec.get("clip_mining_minus_text_only_slice")
    if t:
        if t["lo"] > 0:
            lines.append("Searching near the failures adds to CLIP text-only targeting on the slices.")
        elif t["hi"] < 0:
            lines.append("CLIP text-only targeting beats mining near the failures on the slices; "
                         "the image query is not what helps.")
        else:
            lines.append("Mining near the failures and CLIP text-only targeting are not distinguishable on the "
                         "slices; any gain over random can't be credited to the image search.")
    for base in ["random", "uncertainty"]:
        r = sec.get(f"clip_mining_minus_{base}_rest")
        if r and r["lo"] <= -margin:
            lines.append(f"On the untargeted classes, a drop of more than {margin:.2f} against {base} "
                         f"can't be ruled out (mean {r['mean']:+.3f}, CI lower bound {r['lo']:+.3f}).")
    return lines


def _fmt(d):
    return "n/a" if not d else f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def _seeds_fmt(v, key):
    s = v.get("per_seed", {}).get(key)
    return "" if not s else "; per seed: " + ", ".join(f"{x:+.3f}" for x in s)


def _write_markdown(path: Path, df: pd.DataFrame, summary: dict) -> None:
    v = summary["verdict"]
    sec = v.get("secondary", {})
    io = v.get("images_only", {})
    lines = ["# Results", "", f"Seeds: {summary['n_seeds']}. Test images: {summary['n_test']} "
             f"({summary['n_test_slice']} in the failure slices). 95% CIs from a two-level bootstrap "
             "(seeds and test images, resampled together, pairs kept).", ""]
    if not df.empty:
        last = df[df["round"] == df["round"].max()]
        lines += ["## Final round", "", "| strategy | slice acc | overall acc | rest acc |", "|---|---|---|---|"]
        for _, r in last.iterrows():
            lines.append(f"| {r['strategy']} | {r['slice_acc']:.3f} [{r['slice_lo']:.3f}, {r['slice_hi']:.3f}] "
                         f"| {r['overall_acc']:.3f} [{r['overall_lo']:.3f}, {r['overall_hi']:.3f}] "
                         f"| {r['rest_acc']:.3f} [{r['rest_lo']:.3f}, {r['rest_hi']:.3f}] |")
    primary = [
        ("CLIP mining minus random, slices", "clip_mining_minus_random_slice"),
        ("CLIP mining minus uncertainty, slices", "clip_mining_minus_uncertainty_slice"),
        ("CLIP mining minus random, overall", "clip_mining_minus_random_overall"),
        ("CLIP mining minus uncertainty, overall", "clip_mining_minus_uncertainty_overall"),
        ("Dedup on minus off, slices", "dedup_ablation_slice"),
        ("Text rerank minus pseudo rerank, slices", "rerank_text_minus_pseudo_slice"),
        ("Text rerank minus no rerank, slices", "rerank_text_minus_none_slice"),
    ]
    lines += ["", "## Paired differences (final round)", "",
              "Two-level CI first; image-only CI (the pre-amendment method) in brackets after it.", ""]
    for label, key in primary:
        lines.append(f"- {label}: {_fmt(v.get(key))} (image-only {_fmt(io.get(key))}){_seeds_fmt(v, key)}")
    lines += ["", f"**Verdict:** {v.get('call', 'not enough strategies finished to apply the rules')}", ""]
    for c in v.get("caveats", []):
        lines.append(f"> Caveat: {c}")
    secondary = [
        ("CLIP mining minus random, untargeted classes", "clip_mining_minus_random_rest"),
        ("CLIP mining minus uncertainty, untargeted classes", "clip_mining_minus_uncertainty_rest"),
        ("CLIP mining minus random, slices, mean over rounds 1..R", "clip_mining_minus_random_slice_curve"),
        ("CLIP mining minus uncertainty, slices, mean over rounds 1..R", "clip_mining_minus_uncertainty_slice_curve"),
        ("CLIP mining minus CLIP text-only, slices", "clip_mining_minus_text_only_slice"),
        ("CLIP text-only minus random, slices", "text_only_minus_random_slice"),
    ]
    lines += ["", "## Secondary (declared before the report was read; do not change the verdict)", ""]
    for label, key in secondary:
        lines.append(f"- {label}: {_fmt(sec.get(key))}{_seeds_fmt(v, key)}")
    lines += [""] + [f"- {s}" for s in v.get("secondary_findings", [])]
    ex = summary.get("exploratory") or {}
    alloc, nc = ex.get("label_allocation") or {}, ex.get("near_copy_sensitivity") or {}
    if alloc or nc:
        lines += ["", "## Exploratory: where the gain comes from", "",
                  "Added after the main run's report was read (amendments log). Exploratory for the main run; "
                  "declared before the split-7 replication's results existed.", ""]
    if alloc:
        lines += ["| strategy | slice-class labels (of total) | slice change vs random | rest change vs random "
                  "| slice points per 100 extra slice labels |", "|---|---|---|---|---|"]
        for s, r in alloc.items():
            ppl = r.get("slice_points_per_100_extra_slice_labels")
            lines.append(f"| {s} | {r['slice_labels']:.0f} / {r['total_labels']} | "
                         f"{r.get('slice_gain_vs_random', 0):+.3f} | {r.get('rest_change_vs_random', 0):+.3f} | "
                         f"{'n/a' if ppl is None else f'{ppl:.2f}'} |")
    if nc.get("n_slice_test_kept"):
        lines += ["", f"Slice test images with no pool image at cosine >= {nc['threshold']:.2f}: "
                      f"{nc['n_slice_test_kept']} of {nc['n_slice_test']}. Paired differences on that subset:", ""]
        for k, d in nc.items():
            if isinstance(d, dict):
                lines.append(f"- {k.replace('_', ' ')}: {_fmt(d)}; per seed: "
                             + ", ".join(f"{x:+.3f}" for x in d["per_seed"]))
    zs = summary.get("clip_zero_shot") or {}
    if zs:
        lines += ["", "## Context: CLIP zero-shot accuracy on test", "",
                  f"Slices {zs['slice_acc']:.3f}, untargeted classes {zs['rest_acc']:.3f}, overall "
                  f"{zs['overall_acc']:.3f}. CLIP is never the scored classifier; this shows how much the text "
                  "judge already knows about each group."]
    if summary.get("diagnostics"):
        lines += ["", "## Batch diagnostics (mean over rounds and seeds)", "", "| strategy | mining precision | diversity |",
                  "|---|---|---|"]
        for s, d in summary["diagnostics"].items():
            lines.append(f"| {s} | {d.get('mining_precision', float('nan')):.3f} | {d.get('batch_diversity', float('nan')):.3f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot(path: Path, df: pd.DataFrame) -> None:
    if df.empty:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for s, g in df.groupby("strategy"):
        g = g.sort_values("labels_spent")
        ax.plot(g["labels_spent"], g["slice_acc"], marker="o", label=s)
        ax.fill_between(g["labels_spent"], g["slice_lo"], g["slice_hi"], alpha=0.15)
    ax.set_xlabel("pool labels spent")
    ax.set_ylabel("failure-slice accuracy (two-level 95% CI)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
