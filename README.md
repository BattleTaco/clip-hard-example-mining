# clip-hard-example-mining

Can you fix a model's failure cases faster by searching for more examples that look like them, instead of labeling data at random?

This is a public, from-scratch version of a pipeline I built in production for license plate and vehicle recognition. That one ran on private data, so nothing here comes from it: no code, no data, no numbers. Everything in this repo uses a public dataset, and every result has to reproduce from one command.

**Status:** pipeline built and tested end to end on synthetic data (34 tests), with resource caps so it can share the GPU with other work. Next: the real run on VMMRdb. No results yet.

## The idea

1. Train a vehicle classifier on a small labeled set.
2. Find where it fails: the classes it gets wrong most on validation, frozen before any mining.
3. Embed the failing images with CLIP and search a large unlabeled pool for images that look like them.
4. Rerank: move the search toward images CLIP's text side says look like the failing class and away from the classes the model confuses it with (Rocchio relevance feedback, never peeking at pool labels).
5. Drop near-duplicates so the batch stays varied, "label" it (pool labels are hidden until picked), retrain, and measure the failure slices again.

## The comparison that matters

Every strategy spends the **same number of labels** per round, retrains from the same starting weights, and is scored on the same test images:

| Strategy | Picks |
|---|---|
| `random` | uniform sample from the pool |
| `uncertainty` | lowest model confidence |
| `clip_mining` | failure query, text-judged rerank, dedup |
| `clip_mining_no_dedup` | same, no dedup (ablation) |
| `clip_mining_pseudo` | rerank without text (ablation) |
| `clip_mining_no_rerank` | plain nearest neighbors (ablation) |
| `clip_text_only` | CLIP zero-shot targeting of the failing classes, no image query (baseline for what the search adds) |

5 seeds, 95% bootstrap CIs that resample both seeds and test images, and paired differences between strategies (with each seed's difference shown). The decision rules are written in [`docs/experiment_plan.md`](docs/experiment_plan.md) and applied by the report as written.

## Running it

```bash
pip install -e .
pytest                                                    # 34 tests
python scripts/run_all.py --config configs/smoke.yaml --smoke   # full pipeline on fake data, CPU
python scripts/check_capacity.py --config configs/default.yaml   # is there room on the GPU right now?

# On the GPU box: a 15-minute pilot on real data, then the real run
python scripts/run_all.py --config configs/pilot.yaml
python scripts/run_all.py --config configs/default.yaml
```

Step-by-step instructions, including what to check after each stage, are in [`docs/running.md`](docs/running.md).

Stages run in order and skip work that's already done, so a crashed run resumes where it stopped. Run one with `--stage prepare|embed|slices|run|report`. Everything lands in `artifacts/vmmrdb/`:

| File | What it is |
|---|---|
| `prepare.json` | class counts, split sizes, manifest hash |
| `embed.json` | near-duplicates dropped from test, CLIP neighbor purity |
| `failure_slices.json` | the frozen slice classes, hashed so edits are caught |
| `rounds.jsonl` | every round of every run: accuracy, labels spent, mining precision, batch diversity |
| `preds/<strategy>/` | test predictions and the picked batch for every seed and round |
| `resources.jsonl` | time and peak GPU memory per stage |
| `report.md`, `summary.json` | final table, paired differences, the verdict |
| `slice_curve.png` | failure-slice accuracy vs labels spent, with CI bands |

Runs also log to MLflow (`mlflow ui` to browse).

## Layout

```
configs/          default.yaml (real run), pilot.yaml (quick real-data check), smoke.yaml (CPU, fake data)
docs/             experiment plan with amendments log, build guide, running.md
src/hem/
  data.py         scan, class subset, splits, near-duplicate removal, label oracle
  embed.py        CLIP image and text embeddings, cached
  index.py        exact cosine search over the pool
  rerank.py       Rocchio relevance feedback (text-judged or pseudo)
  mine.py         failure queries, per-class budget, dedup, top-up
  samplers.py     random and uncertainty baselines
  train.py        classifier training and prediction
  evaluate.py     slice metrics, frozen slices, bootstrap and paired CIs
  loop.py         pick, pay, retrain, evaluate, for one strategy and seed
  pipeline.py     the stages
  resources.py    GPU memory cap, worker limits, free-memory check
  report.py       results table, decision rules, figure
  synthetic.py    fake dataset and embedder for tests
scripts/run_all.py
tests/
```

## Data

VMMRdb (Tafazzoli et al., CVPR 2017 workshops), MIT license per its repo. The images come from used-car listings, so they are not redistributed here; the repo holds code only.
