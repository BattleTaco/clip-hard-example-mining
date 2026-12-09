# clip-hard-example-mining

[![tests](https://github.com/BattleTaco/clip-hard-example-mining/actions/workflows/tests.yml/badge.svg)](https://github.com/BattleTaco/clip-hard-example-mining/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24983331.svg)](https://doi.org/10.5281/zenodo.24983331)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![Pre-registered](https://img.shields.io/badge/analysis-pre--registered-success.svg)
![Runs: 6](https://img.shields.io/badge/runs-6%20%C3%97%205%20seeds-informative.svg)

Can you fix a model's failure cases faster by searching for more examples that look like them, instead of labeling data at random?

![What random sampling and CLIP mining picked, and what it bought](results/figures/showcase.gif)

## At a glance

| | |
|---|---|
| **Question** | Does labeling look-alikes of a model's failures beat labeling at random, for the same budget? |
| **Data** | VMMRdb (100 classes, 60,000 photos) and Stanford Cars (196 classes, 16,185 photos) |
| **Setup** | 7 strategies × 5 seeds × 3 rounds, every analysis rule written down before the run |
| **Answer** | Yes on the failing classes (+2 to +5 points on VMMRdb, about +10 on Stanford Cars), but the other classes lose about 2 points and the guardrail on overall accuracy fails |
| **Why** | Mostly where the labels go (about half land on failing classes, against 20% at random), not better images |
| **Reproduce** | `python scripts/run_all.py --config configs/<run>.yaml`, then `python scripts/verify_run.py . configs/<run>.yaml` (see [running](docs/running.md)); animation from `python scripts/make_showcase_gif.py` |

The animation uses real saved round-1 batches from the visual-grouped run, 24 images drawn at random from each, so none are hand-picked.

This is a public, from-scratch version of a pipeline I built in production for license plate and vehicle recognition. That one ran on private data, so nothing here comes from it: no code, no data, no numbers. Everything in this repo uses a public dataset, and every result has to reproduce from one command.

**Status:** done. Five full runs on VMMRdb (100 classes, 60,000 images, 5 seeds each) and one on Stanford Cars (196 classes, 16,185 images), with every analysis rule written down before the run it applies to. Results below; raw reports, per-round logs and checks in [`results/`](results/).

**Write-up:** [`paper/main.pdf`](paper/main.pdf) (LaTeX source in [`paper/`](paper/)). **Tool:** the method that did best here, plain CLIP nearest neighbours of the failures, is packaged as a small open-source app with a CLI and a local web UI: [clip-failure-search](https://github.com/BattleTaco/clip-failure-search), and you can try it in your browser on the [Hugging Face Space](https://huggingface.co/spaces/battletaco/clip-failure-search).

## Results

**Short answer:** searching near the failures does raise accuracy on the failing classes, and it does more than CLIP's text knowledge alone. But it gets there mostly by spending more of the label budget on those classes, at a cost of about 2 points on the other 80 classes. It is not a free win, and the pre-registered guardrail on overall accuracy fails in all five runs. The advantage held, and grew, in the run with the strongest leakage control. With a ResNet-50 classifier it still beats random and CLIP text-only, but its edge over uncertainty sampling is no longer significant. On a second dataset, Stanford Cars, the edge over random and uncertainty is much larger (+10 points) and holds, but there it can't be told apart from CLIP's text knowledge alone, and the guardrail fails again (see [below](#second-dataset-stanford-cars)).

Five runs, each 7 strategies × 5 seeds × 3 rounds of 500 labels, scored on the 20 classes the starting model got most wrong on validation ("slices"). Numbers are paired differences in accuracy at the final round, with 95% CIs from a bootstrap over seeds and test images.

| Comparison | Main (split 42) | Replication (split 7) | Listing-grouped (split 42) | Visual-grouped (split 42) | ResNet-50, visual-grouped |
|---|---|---|---|---|---|
| CLIP mining − random, slices | **+3.2** [+1.5, +4.8] | **+2.0** [+0.4, +3.6] | **+3.3** [+1.6, +4.8] | **+4.9** [+3.1, +6.7] | **+2.9** [+0.6, +5.2]* |
| CLIP mining − uncertainty, slices | **+1.9** [+0.3, +3.6] | +1.1 [−0.5, +2.7] | **+2.3** [+0.6, +4.0] | **+2.9** [+1.0, +4.9] | +1.4 [−0.3, +3.1] |
| CLIP mining − CLIP text-only, slices | **+1.9** [+0.1, +3.6] | **+1.9** [+0.3, +3.5] | **+2.7** [+0.8, +4.7] | **+2.4** [+0.7, +4.1] | **+2.6** [+0.8, +4.4] |
| CLIP mining − random, overall | −0.9 [−1.6, −0.3] | −0.9 [−1.6, −0.3] | −0.9 [−1.7, −0.1] | −0.5 [−1.1, +0.1] | −1.2 [−2.0, −0.5] |
| CLIP mining − uncertainty, overall | −1.9 [−2.5, −1.2] | −1.4 [−2.2, −0.6] | −1.7 [−2.4, −1.0] | −1.9 [−2.8, −1.1] | −3.2 [−3.9, −2.5] |
| CLIP mining − random, the other 80 classes | −2.0 | −1.7 | −1.9 | −1.8 | −2.2 |
| Verdict (rules applied as written) | helps slices, breaks guardrail | beats random, not uncertainty | helps slices, breaks guardrail | helps slices, breaks guardrail | beats random, not uncertainty |

The listing-grouped run keeps all photos of a listing on one side of every split. It was added after a visual check found that about 1 in 5 test/pool pairs at CLIP cosine 0.90 to 0.95 were the same car from the same listing, and it was declared, with how it would be read, before it ran. The visual-grouped run goes further: photos in the same model-year folder at CLIP cosine ≥ 0.90 are also kept on one side, titled or not, so no test image has such a photo in training (the main split had 2,096). It too was declared before it ran; its test set leans toward cars with fewer similar photos, because groups too large for a class's test share went to the pool. The ResNet-50 run uses the same images and the same visual-grouped split with a larger classifier (training batch 64 to fit the GPU cap, nothing tuned); it too was declared before it ran. \* One of its five seeds is slightly negative (−0.4), so the report flags that result as fragile.

### Second dataset: Stanford Cars

Stanford Cars (196 make-model-year classes, mostly press photos) from a pinned Hugging Face copy (`scripts/prepare_stanford_cars.py`). Settings were scaled to the smaller dataset before any model was trained on it: 3 rounds of 150 labels, the 40 worst classes as slices, the same visual grouping with its threshold re-chosen by a stated rule (0.93). Everything else is as in the visual-grouped VMMRdb run. Test has 2,412 images (473 in the slices), so CIs are wider. Reported next to the VMMRdb runs, not pooled.

| Comparison | Stanford Cars |
|---|---|
| CLIP mining − random, slices | **+10.4** [+6.0, +14.8] |
| CLIP mining − uncertainty, slices | **+10.4** [+7.0, +13.9] |
| CLIP mining − CLIP text-only, slices | +2.7 [−0.8, +6.2] |
| CLIP mining − random, overall | +0.6 [−1.4, +2.3] |
| CLIP mining − uncertainty, overall | +0.2 [−1.3, +1.7] |
| CLIP mining − random, the other 156 classes | −1.8 [−3.6, −0.2] |
| Verdict (rules applied as written) | helps slices, breaks guardrail |

- **Holds on a second dataset:** beating random and uncertainty on the failing classes, all 5 seeds positive in both. Uncertainty sampling did no better than random here, plausibly because the starting model is weak (0.38 val accuracy from about 8 images per class).
- **Not shown beyond VMMRdb:** the edge over CLIP text-only. CLIP already knows these classes far better (0.52 zero-shot on the slices, against about 0.3 on VMMRdb), and text-only targeting alone beat random by +7.8 [+2.5, +13.1].
- **Guardrail:** fails, but because of width, not a measured loss: overall accuracy is level with both baselines, and the lower bounds (−1.4, −1.3) are below −1. The other classes still lose about 2 points, as on VMMRdb.
- **Label allocation:** unlike on VMMRdb, mining gained more per extra failing-class label than uncertainty (7.1 vs 0.0 points per 100), though less than text-only (10.8).
- Text-judged reranking was again no help: it was worse than both the pseudo rerank (−4.4) and plain nearest neighbours (−3.5), both significant.

**What this does show**

- Beating random on the failing classes holds in all five runs; 24 of the 25 seeds agree in sign.
- The image search adds something CLIP's text side can't: mining beats ranking the pool by CLIP's zero-shot score for the failing class in all five runs, including with ResNet-50. CLIP zero-shot accuracy on these classes is only about 0.26 to 0.31, so it doesn't know them well.
- Beating uncertainty sampling on the failing classes holds in 3 of 5 runs and is positive in all 5 (with ResNet-50, +1.4 with all 5 seeds positive, but the CI spans zero). It is largest in the visual-grouped run (+2.9, all 5 seeds positive), so it does not come from photos of the same car on both sides of the split, at least not from same-folder look-alikes at cosine ≥ 0.90.

**What it doesn't show**

- **That mining picks better images.** Mining spent 666 to 775 of its 1,500 labels on the failing classes (random: about 300). Per extra label spent on those classes it gained 0.5 to 1.0 points per 100 labels, less than uncertainty sampling (0.9 to 4.0) in every run. The gain comes mainly from where the labels go.
- **A free improvement.** The other 80 classes lose about 2 points against random in every run (2.2 with ResNet-50); the 1-point guardrail fails every time (against both baselines; in the visual-grouped run the overall loss against random is −0.5, but its CI reaches −1.1).
- **That the extras matter.** Dedup made no difference in any run. Text-judged reranking never significantly beat the pseudo or no-rerank versions (with ResNet-50 it trailed no rerank by 1.4), and in the grouped run it was worse than plain nearest neighbours (−1.7 [−3.3, −0.1]). The simplest version, plain nearest neighbours of the misclassified validation images, did as well as anything.
- **That leakage is fully ruled out.** The visual-grouped split removes same-folder pairs at cosine ≥ 0.90, but below that CLIP can't tell the same car from a similar one, and 5,645 test images still have a same-folder training photo at ≥ 0.85. On test images with no pool photo at cosine ≥ 0.90 anywhere, the edge over uncertainty is not significant in any run (main −0.4, split 7 −1.8, grouped +0.9, visual-grouped +1.9, ResNet-50 −1.7; all CIs span zero), though that subset is about half the size. In the visual-grouped run the edge over CLIP text-only also shrinks to +0.5 [−1.7, +2.9] on that subset.
- **Generality.** Two datasets (on the second, Stanford Cars, the edge over uncertainty held but the edge over CLIP text-only did not); one ResNet-18 budget schedule per dataset; two backbones (ResNet-18, and ResNet-50 in one run, where the edge over uncertainty shrank to non-significance); 20 frozen slice classes per run; four of five runs share the same 600 images per class. About half the remaining errors on the failing classes are near-identical sibling models (F-250 vs F-350, Tahoe vs Yukon) that more labels may not fix; label noise is small (about 4 to 10% of errors in a spot check).

**Checks:** each run's saved predictions reproduce its logged accuracies, batches are always exactly 500 unseen pool images, splits are disjoint, and frozen slices pass their hash (`scripts/verify_run.py`). A pair interrupted by a machine restart reran bit-identically. The order of events (plan, amendments, results) is in the amendments log of [`docs/experiment_plan.md`](docs/experiment_plan.md) and in this repo's commit history.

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
pytest                                                    # 53 tests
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

Stanford Cars (Krause et al., 3DRR 2013), for non-commercial research use per its original terms, downloaded by `scripts/prepare_stanford_cars.py` from a pinned Hugging Face copy; not redistributed here.
