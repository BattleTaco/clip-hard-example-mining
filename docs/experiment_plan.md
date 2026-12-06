# Experiment plan

Written before any training run. If I change something after seeing results, it goes in the amendments log at the bottom with a date and a reason.

## Question

With a fixed labeling budget, does CLIP similarity mining around failure cases improve accuracy on those failure slices more than random sampling or uncertainty sampling does, without hurting overall accuracy?

## Data

- **Dataset:** VMMRdb (Tafazzoli et al., CVPR 2017 workshops), MIT license per its GitHub repo. 291,752 used-car listing photos labeled make_model_year. Images come from online listings, so I won't redistribute them; the repo only holds code and the manifest of image ids.
  - Label: `make_model` (year collapsed). Keep the 100 most frequent classes, capped per class. Exact list frozen in a hashed manifest.
  - Why not Stanford Cars: the official download is gone and torchvision can no longer fetch it.
- **Splits:**
  - Test set: VMMRdb has no official split, so I hold out a stratified test set first, before anything else, and never touch it until evaluation.
  - Labeled seed set: a small slice of the rest (start around 10%), stratified by class.
  - Validation: a small stratified slice, used only to define failure slices and tune the recipe.
  - Unlabeled pool: everything left. Labels are hidden and only revealed when a strategy picks an image.
- **Leakage check:** listing photos get reposted, so near-duplicates are expected. Any test image with a near-twin (CLIP cosine above ~0.95) in seed, validation, or pool is dropped from test, and the count is logged.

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
