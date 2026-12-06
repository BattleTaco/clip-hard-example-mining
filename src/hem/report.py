"""Turn saved predictions into the results table, the verdict, and one figure.

The decision rules are the ones in docs/experiment_plan.md, applied as written.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import artifacts_dir
from .data import Split
from .evaluate import bootstrap_ci, load_slices, paired_difference_ci


def _correct(out: Path, strategy: str, seeds: list[int], rnd: int, test_y: np.ndarray) -> np.ndarray | None:
    rows = []
    for s in seeds:
        p = out / "preds" / strategy / f"seed{s}_round{rnd}.npy"
        if not p.exists():
            return None
        rows.append((np.load(p) == test_y).astype(float))
    return np.stack(rows)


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
    final = {}
    for strategy in cfg["strategies"]:
        for rnd in range(rounds + 1):
            c = _correct(out, strategy, seeds, rnd, test_y)
            if c is None:
                continue
            s_mean, s_lo, s_hi = bootstrap_ci(c[:, mask].mean(axis=0), n_boot)
            o_mean, o_lo, o_hi = bootstrap_ci(c.mean(axis=0), n_boot)
            table.append({"strategy": strategy, "round": rnd, "labels_spent": rnd * budget,
                          "slice_acc": s_mean, "slice_lo": s_lo, "slice_hi": s_hi,
                          "overall_acc": o_mean, "overall_lo": o_lo, "overall_hi": o_hi})
            if rnd == rounds:
                final[strategy] = c
    df = pd.DataFrame(table)

    diag = _diagnostics(out)
    verdict = _verdict(cfg, final, mask, n_boot)
    summary = {"n_seeds": len(seeds), "slice_classes": slices, "n_test": int(len(test_y)),
               "n_test_slice": int(mask.sum()), "verdict": verdict, "diagnostics": diag}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    df.to_csv(out / "results_table.csv", index=False)
    _write_markdown(out / "report.md", df, summary)
    _plot(out / "slice_curve.png", df)
    return summary


def _diagnostics(out: Path) -> dict:
    path = out / "rounds.jsonl"
    if not path.exists():
        return {}
    recs = pd.DataFrame([json.loads(l) for l in path.read_text().splitlines() if l.strip()])
    recs = recs.drop_duplicates(["strategy", "seed", "round"], keep="last")
    recs = recs[recs["round"] > 0]
    cols = [c for c in ["mining_precision", "batch_diversity"] if c in recs]
    return recs.groupby("strategy")[cols].mean().round(4).to_dict(orient="index") if cols else {}


def _verdict(cfg: dict, final: dict, mask: np.ndarray, n_boot: int) -> dict:
    margin = float(cfg.get("report", {}).get("guardrail_margin", 0.01))
    v: dict = {}

    def diff(a, b, m):
        if a not in final or b not in final:
            return None
        mean, lo, hi = paired_difference_ci(final[a][:, m], final[b][:, m], n_boot)
        return {"mean": mean, "lo": lo, "hi": hi}

    all_imgs = np.ones_like(mask)
    for base in ["random", "uncertainty"]:
        v[f"clip_mining_minus_{base}_slice"] = diff("clip_mining", base, mask)
        v[f"clip_mining_minus_{base}_overall"] = diff("clip_mining", base, all_imgs)
    v["dedup_ablation_slice"] = diff("clip_mining", "clip_mining_no_dedup", mask)
    v["rerank_text_minus_pseudo_slice"] = diff("clip_mining", "clip_mining_pseudo", mask)
    v["rerank_text_minus_none_slice"] = diff("clip_mining", "clip_mining_no_rerank", mask)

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
    return v


def _fmt(d):
    return "n/a" if not d else f"{d['mean']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def _write_markdown(path: Path, df: pd.DataFrame, summary: dict) -> None:
    v = summary["verdict"]
    lines = ["# Results", "", f"Seeds: {summary['n_seeds']}. Test images: {summary['n_test']} "
             f"({summary['n_test_slice']} in the failure slices). 95% bootstrap CIs over test images.", ""]
    if not df.empty:
        last = df[df["round"] == df["round"].max()]
        lines += ["## Final round", "", "| strategy | slice acc | overall acc |", "|---|---|---|"]
        for _, r in last.iterrows():
            lines.append(f"| {r['strategy']} | {r['slice_acc']:.3f} [{r['slice_lo']:.3f}, {r['slice_hi']:.3f}] "
                         f"| {r['overall_acc']:.3f} [{r['overall_lo']:.3f}, {r['overall_hi']:.3f}] |")
    lines += ["", "## Paired differences (final round)", "",
              f"- CLIP mining minus random, slices: {_fmt(v.get('clip_mining_minus_random_slice'))}",
              f"- CLIP mining minus uncertainty, slices: {_fmt(v.get('clip_mining_minus_uncertainty_slice'))}",
              f"- CLIP mining minus random, overall: {_fmt(v.get('clip_mining_minus_random_overall'))}",
              f"- Dedup on minus off, slices: {_fmt(v.get('dedup_ablation_slice'))}",
              f"- Text rerank minus pseudo rerank, slices: {_fmt(v.get('rerank_text_minus_pseudo_slice'))}",
              f"- Text rerank minus no rerank, slices: {_fmt(v.get('rerank_text_minus_none_slice'))}",
              "", f"**Verdict:** {v.get('call', 'not enough strategies finished to apply the rules')}", ""]
    if summary.get("diagnostics"):
        lines += ["## Batch diagnostics (mean over rounds and seeds)", "", "| strategy | mining precision | diversity |",
                  "|---|---|---|"]
        for s, d in summary["diagnostics"].items():
            lines.append(f"| {s} | {d.get('mining_precision', float('nan')):.3f} | {d.get('batch_diversity', float('nan')):.3f} |")
    path.write_text("\n".join(lines) + "\n")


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
    ax.set_ylabel("failure-slice accuracy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
