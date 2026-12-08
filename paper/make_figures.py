"""Build the paper's summary figure from the committed results/*/summary.json files.

    python paper/make_figures.py   # writes paper/fig_effects.pdf
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RUNS = [
    ("vmmrdb", "VMMRdb main"),
    ("vmmrdb_split7", "VMMRdb split 7"),
    ("vmmrdb_grouped", "VMMRdb listing-grouped"),
    ("vmmrdb_visual", "VMMRdb visual-grouped"),
    ("vmmrdb_resnet50", "VMMRdb ResNet-50"),
    ("stanford_cars", "Stanford Cars"),
]
PANELS = [
    ("vs random (slices)", lambda v: v["clip_mining_minus_random_slice"]),
    ("vs uncertainty (slices)", lambda v: v["clip_mining_minus_uncertainty_slice"]),
    ("vs CLIP text-only (slices)", lambda v: v["secondary"]["clip_mining_minus_text_only_slice"]),
    ("vs random (overall)", lambda v: v["clip_mining_minus_random_overall"]),
]


def main():
    fig, axes = plt.subplots(1, len(PANELS), figsize=(11, 2.9), sharey=True)
    for ax, (title, get) in zip(axes, PANELS):
        for i, (run, _) in enumerate(RUNS):
            v = json.loads((ROOT / "results" / run / "summary.json").read_text())["verdict"]
            d = get(v)
            m, lo, hi = 100 * d["mean"], 100 * d["lo"], 100 * d["hi"]
            sig = lo > 0 or hi < 0
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color="black" if sig else "0.6",
                        ms=4, capsize=2, lw=1)
        ax.axvline(0, color="0.3", lw=0.8)
        if title.endswith("(overall)"):
            ax.axvline(-1, color="tab:red", lw=0.8, ls="--")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("accuracy difference (points)", fontsize=8)
        ax.tick_params(labelsize=8)
    axes[0].set_yticks(range(len(RUNS)), [label for _, label in RUNS])
    axes[0].invert_yaxis()
    fig.tight_layout()
    out = ROOT / "paper" / "fig_effects.pdf"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
