# clip-hard-example-mining

Can you fix a model's failure cases faster by searching for more examples that look like them, instead of labeling data at random?

This is a public, from-scratch version of a pipeline I built in production for license plate and vehicle recognition. That one ran on private data, so nothing here comes from it: no code, no data, no numbers. Everything in this repo uses a public dataset, and every result has to reproduce from one command.

**Status:** scaffolding. Dataset chosen (VMMRdb), experiment plan written, build order in [`docs/build_guide.md`](docs/build_guide.md). No results yet.

## The idea

1. Train a vehicle classifier on a small labeled set.
2. Find where it fails: specific classes, angles, lighting, occlusion.
3. Take a failing image, embed it with CLIP, and search a large unlabeled pool for images that look like it.
4. Refine the search over a few rounds (reweighting toward what I actually want), and drop near-duplicates so the batch stays varied.
5. "Label" that batch (labels are hidden in the pool and only revealed once an image is picked), retrain, and measure the failure slice again.

## The comparison that matters

Mining only counts if it beats the boring options with the **same labeling budget**:

- **Random sampling** from the pool
- **Uncertainty sampling** (lowest model confidence)
- **CLIP mining** (this repo)
- **CLIP mining without dedup** (ablation: does diversity matter?)

The full plan, metrics, and decision rules are in [`docs/experiment_plan.md`](docs/experiment_plan.md), written before any training run.

## Layout

```
configs/            experiment configs (dataset, budget, seeds)
docs/               experiment plan and results log
src/hem/
  data.py           dataset loading, labeled seed set, unlabeled pool
  embed.py          CLIP image embeddings, cached to disk
  index.py          nearest-neighbor search over the pool
  mine.py           query, rerank, dedup: the mining loop
  samplers.py       random and uncertainty baselines
  train.py          classifier training and retraining
  evaluate.py       per-slice metrics and bootstrap CIs
scripts/run_all.py  one command: every strategy, every seed
tests/              tests for the parts that can silently go wrong
```

## Reproducing

Not runnable yet. When it is: `python scripts/run_all.py --config configs/default.yaml`.
