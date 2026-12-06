# Experiment plan

Written before any training run. If I change something after seeing results, it goes in the amendments log at the bottom with a date and a reason.

## Question

With a fixed labeling budget, does CLIP similarity mining around failure cases improve accuracy on those failure slices more than random sampling or uncertainty sampling does, without hurting overall accuracy?

## Data

- **Dataset:** a public vehicle make/model dataset. Check the license before downloading and record it here. Stanford Cars is the obvious first choice (196 classes); have a backup in case access or licensing is a problem.
- **Splits:**
  - Labeled seed set: a small slice of train (start around 10%), stratified by class.
  - Unlabeled pool: the rest of train. Labels are hidden and only revealed when a strategy picks an image.
  - Test set: the official test split, never touched until evaluation.
- **Leakage check:** no image (or near-duplicate) appears in both the pool and the test set. Check with CLIP embedding similarity before running anything.

## Model

- A small pretrained backbone fine-tuned on the seed set (ResNet-18 or a small ViT). Same architecture and training recipe for every strategy, so the only thing that changes is which images get added.
- CLIP is only used to search. It is never the classifier, so it can't leak its own knowledge into the scores.

## Failure slices

Defined from the seed-set model on a held-out validation split, then frozen before mining:

- The N classes with the lowest per-class accuracy
- Optional: condition slices (night, occlusion, unusual angle) if they can be tagged reliably

## Strategies (same budget B per round)

| Strategy | How it picks B images from the pool |
|---|---|
| Random | uniform sample |
| Uncertainty | lowest max-softmax confidence |
| CLIP mining | nearest neighbors of failing images, reranked, deduplicated |
| CLIP mining, no dedup | same, without the dedup step (ablation) |

## Metrics

- **Primary:** accuracy on the frozen failure slices, on the test set
- **Guardrail:** overall test accuracy must not drop by more than a set margin
- **Secondary:** diversity of each picked batch (mean pairwise embedding distance), labeling budget to reach a target slice accuracy

## Uncertainty

- At least 5 seeds per strategy
- 95% bootstrap CIs on every metric; paired comparisons between strategies on the same seed

## Decision rules (fixed now)

- CLIP mining "works" only if its failure-slice gain beats **both** random and uncertainty, with the CI of the paired difference above zero, and the guardrail holds.
- If it ties uncertainty sampling, that's the finding, and it gets reported as one.
- If dedup doesn't matter (ablation CI overlaps zero), I say so.

## Amendments log

(empty)
