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
| CLIP mining, pseudo rerank | relevance judged by neighbor rank, no text (ablation) |
| CLIP mining, no rerank | plain nearest neighbors of the failure query (ablation) |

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
- Same for reranking: if text rerank doesn't beat pseudo rerank and no rerank, the reranker isn't earning its place, and I say so.
- Guardrail margin: overall accuracy, paired against each baseline, must have a CI lower bound above -1 point.

## Amendments log

**2026-12-05, before any real run.** Pinning down details the plan left open, now that the code exists:

- **Reranking rule.** Pool labels can't be used, so relevance is judged by CLIP's text side. For a failing class c, the confusers are the 3 classes the current model most often predicts for c on val. A candidate's margin is cos(image, prompt for c) minus the max cos(image, prompt for a confuser). Each feedback round takes the top 50 candidates by margin with margin > 0 as relevant and the bottom 50 with margin < 0 as not relevant, then updates the query with Rocchio (alpha 1.0, beta 0.75, gamma 0.25). Two rounds. Final ranking is cosine to the updated query plus 0.5 x margin. CLIP never classifies anything that gets scored.
- **Two rerank ablations added:** pseudo rerank (top neighbors relevant, far end not relevant, no text) and no rerank. They answer whether the text judge does any work.
- **Queries.** One per failing class: the mean embedding of its misclassified val images under the current model. If none are wrong, all of that class's val images.
- **Budget.** Split evenly across failing classes. If dedup leaves a class short, the leftover goes to other classes' next-best candidates, round robin, so every strategy spends exactly the same number of labels.
- **Dedup.** Drop a candidate if its cosine to anything already picked or already labeled (seed plus earlier picks) is at or above 0.95.
- **Near-duplicate guard.** If removing near-duplicates from test would drop more than 30% of it, the pipeline stops instead of continuing.
- **Splits are fixed across seeds** (split_seed 42); seeds vary only training. Failure slices come from the seed-0 seed-set model and are frozen with a hash.

**2026-12-06, after the pilot, before the full run.** Infrastructure only; no method setting changed.

- The pilot (20 classes, 1 seed, 1 round) ran end to end. Its results are not reported and were not used for any decision here: it is one seed on a subset that overlaps the real run's images, so tuning on it would be tuning on test data.
- **Bug fix:** frozen failure slices failed their hash check on an unedited file when class ids mixed one and two digits (int keys sort differently from the reloaded string keys). Both sides now hash the same JSON text.
- **GPU cap lowered** from 40% to 20% (about 6.4 GB) and the free-memory check from 10 to 7 GB, because the pilot peaked at 2.2 GB.
- **Training data loader workers now persist across epochs.** The pilot ran at roughly 30 images a second on Windows, mostly from restarting workers every epoch. This changes the augmentation random stream (workers are seeded once per training instead of once per epoch), which is fine because no real run exists yet, and it is the same for every strategy.
- Per-round timing (pick, train, eval seconds) is now logged.

**2026-12-06, during the full run, before its report was generated or read.** Statistics and one baseline, from the validity review (`docs/review_2026-12-06.md`, items A1 to A5). When this was written, the run stage had finished part of its (strategy, seed) pairs; only `rounds.jsonl` progress lines were seen in passing (random, seed 0), and no comparison between strategies had been computed or looked at.

- **Primary CIs are two-level.** Each bootstrap resample draws seeds with replacement and test images with replacement, and both strategies share the draw (`paired_difference_ci_two_level`). The decision rules above are unchanged but are now applied to these CIs. The old image-only CI ignores seed-to-seed variance (training randomness, and for mining, a different picked batch per seed), so it is too narrow with 5 seeds. It stays in the report as a secondary column.
- **Per-seed paired differences are reported** for every comparison. If a primary CI excludes zero but the seeds disagree in sign, the report adds a caveat and the result is described as fragile.
- **The final round (after 3 × 500 labels) is primary.** This was what the report code did; it is now written down. Secondary: the paired difference in slice accuracy averaged over rounds 1 to 3 (area under the curve; round 0 is the same model for every strategy).
- **Untargeted classes.** A paired CI on accuracy over the 80 classes outside the slices is reported against random and uncertainty, flagged if it can't rule out a drop of more than the 1-point guardrail margin. Secondary: it does not change the verdict.
- **New baseline, `clip_text_only`.** Ranks the whole unlabeled pool by CLIP's text margin for each failing class (prompt for the class minus the best of its 3 val confusers), with the same quotas, dedup and top-up as `clip_mining`, and no image query or Rocchio. It answers whether searching near the failures adds anything beyond CLIP already knowing the class. Reported as secondary: `clip_mining` minus `clip_text_only` and `clip_text_only` minus random on the slices. If `clip_mining` does not beat it, the write-up credits CLIP zero-shot targeting, not similarity mining.
- **Context, not a test:** CLIP's own zero-shot accuracy on the test images (slices, untargeted, overall).
- **Interpretation rule (A5):** the slices were chosen as the worst on val, so they regress toward the mean under every strategy. Results are stated as differences between strategies, never as gains from round 0.
- Infrastructure: `peak_gpu_reserved_gb` is logged next to `peak_gpu_gb`; the CLIP Hub revision is pinned in the configs (the commit the full run's embeddings came from); every invocation appends git commit, dirty flag and versions to `provenance.jsonl`.

**2026-12-06, before any full-run result was read.** Robustness replication (review item B1), declared now so it can't be chosen after the fact.

- `configs/replicate_split7.yaml` reruns the whole pipeline with `split_seed: 7` (a different per-class sample of 600 images and a different seed/pool/val/test split) and nothing else changed. Its failure slices are frozen from its own seed-0 model, so they may differ from the main run's.
- It is reported **separately**, as a replication, with the same decision rules and the same two-level CIs. It does not pool with the main run and cannot rescue or overturn the main verdict on its own. What gets reported is whether the sign and the verdict on the main comparisons (CLIP mining vs random, vs uncertainty, and vs `clip_text_only`) agree between the two splits.
- If they disagree, the write-up says the result depends on the split.

**2026-12-06, after the main run's report was read (about 14:00).** Nothing above changes, and the main verdict stands as generated: "CLIP mining helps the slices but breaks the overall-accuracy guardrail." Two exploratory analyses were run on the main run afterwards and are now built into the report. They are **exploratory for the main run**. For the split-7 replication (started 14:35; its report not generated or read when this was written) they are **declared in advance**, with these readings fixed now:

- **Label allocation.** For each strategy: how many of its pool labels went to slice classes, its slice and rest change against random, and slice points gained per 100 extra slice-class labels. Main run: CLIP mining spent about 775 of 1,500 labels on slice classes (random about 300) and gained 0.66 points per 100 extra slice labels; uncertainty gained 1.4. Reading: if mining's per-label efficiency is again below uncertainty's, the slice gain is described as coming from spending more labels on the failing classes, not from picking better images within them.
- **Near-copy sensitivity.** Listing sites hold several photos of one car, and the split is per image. Main comparisons are rerun on slice test images with no pool image at CLIP cosine >= 0.90 (the subset depends only on the split, not on any strategy). Main run: 832 of 1,748 slice test images kept. CLIP mining minus uncertainty fell from +0.019 [+0.003, +0.036] to -0.004 [-0.027, +0.021], and minus random from +0.032 to +0.020 [-0.004, +0.044]. Reading: if the replication shows the same pattern, the advantage over uncertainty is attributed to labeling near-copies of test images, and the write-up says so.
- A visual check of test-pool pairs at cosine 0.85 to 0.95 (same vehicle or not) and a label spot-check of four slice classes are in `artifacts/vmmrdb/analysis/`.

**2026-12-06, evening, before the listing-grouped run exists.** A leakage-controlled rerun, declared in advance.

- Why: a visual check (`artifacts/vmmrdb/analysis/neardup_pairs.md`) found that about 1 in 5 sampled test/pool pairs at CLIP cosine 0.90 to 0.95 is the same physical car from the same listing, photographed from another angle. The 0.95 near-duplicate filter does not catch these, and a tighter cosine cut would remove half the test set without isolating them. On the main run, the advantage of CLIP mining over uncertainty vanished on slice test images without a close pool neighbour (exploratory, previous entry).
- What: `configs/grouped_split.yaml` is `default.yaml` with `group_by_listing: true`. Images sharing a model-year folder and a listing title in the filename are kept on one side of every split. Images without a title stay their own group; their leakage can't be controlled from filenames and is limited by the 0.95 filter only. Same seeds, strategies, rules and CIs. Its failure slices are frozen from its own seed-0 model.
- Readings fixed now: this run is the better-controlled test of the main question. If CLIP mining beats both baselines here with the guardrail holding, that is the headline. If its advantage over uncertainty does not reproduce here, the write-up attributes the main run's advantage to labeling photos of test-set cars, and reports the main run as a cautionary result.

**2026-12-07, all three runs finished.** How each pre-declared reading came out. Nothing here changes a rule or a verdict.

- **Main run (split 42):** "CLIP mining helps the slices but breaks the overall-accuracy guardrail."
- **Replication (split 7):** "CLIP mining beats random but not uncertainty sampling." Against the replication reading (sign and verdict agreement): CLIP mining minus random and minus `clip_text_only` agree in sign and significance; minus uncertainty agrees in sign (+1.1) but not significance, so that comparison is reported as split-dependent.
- **Label allocation (declared for split 7, and for the grouped run by the same rule):** mining's slice gain per 100 extra slice-class labels was below uncertainty's in all three runs (0.66 / 0.54 / 0.77 against 1.38 / 0.91 / 1.29). As declared, the slice gain is described as coming from spending more labels on the failing classes, not from picking better images within them.
- **Near-copy subset (declared for split 7):** split 7 showed the same pattern as the main run (minus uncertainty −1.8 [−4.2, +0.7]).
- **Listing-grouped run (declared reading: "if its advantage over uncertainty does not reproduce here, attribute the main run's advantage to labeling photos of test-set cars"):** verdict "helps the slices but breaks the overall-accuracy guardrail". CLIP mining minus uncertainty on the slices was +2.3 [+0.6, +4.0], so the advantage did reproduce, and the leakage attribution is **not** made. Its near-copy subset: +0.9 [−1.5, +3.3]. Grouping only covers filenames with a listing title (about 35%), so leakage is reduced, not ruled out, and the write-up says so.
- **Not declared in advance, reported as observed:** in the grouped run, text-judged reranking was worse than plain nearest neighbours (−1.7 [−3.3, −0.1]). Dedup had no effect in any run.
- **Operational:** the machine restarted during the grouped run's last (strategy, seed) pair; it was rerun from round 0 and reproduced the interrupted rounds bit-identically. `scripts/verify_run.py` passes on all three runs. Result files are committed under `results/`.

**2026-12-07, before the visual-grouped run exists.** A stronger leakage control, declared in advance. All three earlier reports have been read; this entry fixes how the new run will be read before it starts.

- Why: listing-title grouping covers only about 35% of filenames. Untitled photos of one car can still sit on both sides of the split, and the 0.95 filter misses same-car pairs at cosine 0.90 to 0.95 (about 1 in 5 sampled pairs there was the same car).
- What: `configs/visual_grouped.yaml` is `grouped_split.yaml` plus `visual_group_threshold: 0.90`. In the embed stage the split is rebuilt: images in the same model-year folder at CLIP cosine >= 0.90 are joined into one group (connected components, on top of the listing groups), and whole groups go to one side. Only same-folder pairs are compared, because every confirmed same-car pair shared a folder and cross-folder pairs would join different model years. The split fills test, then val, then seed per class with whole groups that fit without overshooting; groups that fit nowhere go to the pool. The 0.95 filter still runs afterwards. Same manifest (split_seed 42), seeds, strategies, rules and CIs; failure slices are frozen from this run's own seed-0 model.
- Known before the run, from the embeddings only (no labels or results used): 35,055 groups, largest 109 images; split sizes land on target (seed 6,000, val 6,000, test 9,000 before the 0.95 filter, 8,925 after). Test images with a same-folder image outside test at cosine >= 0.90: 0 here, against 2,096 in the main run's split and 1,506 in the listing-grouped split. At >= 0.85: 5,645 (main 6,515); below 0.90 the cut can't tell the same car from a similar one, so leakage is reduced, not ruled out. `embed.json` records these counts under `grouping`.
- Bias to state in the write-up: groups too large for a class's test share go to the pool, so test leans toward cars photographed less often or less alike. Every strategy is scored on the same test set, so the comparison stays paired.
- Readings fixed now. Primary: CLIP mining minus uncertainty on the slices, two-level CI. If its lower bound is above 0, the advantage over uncertainty is described as robust to this leakage control. If not, the advantage over uncertainty is reported as not established, and the main and grouped results are described as possibly helped by leakage. The same rule applies to CLIP mining minus random and minus `clip_text_only`. The overall-accuracy guardrail and the label-allocation reading apply unchanged. This run does not pool with the others.

**2026-12-07, evening, visual-grouped run finished.** How the readings declared in the previous entry came out. Nothing here changes a rule or a verdict.

- Verdict as generated: "CLIP mining helps the slices but breaks the overall-accuracy guardrail." `scripts/verify_run.py` passes. The split and the grouping counts in `embed.json` match the ones stated before the run.
- **Primary (CLIP mining minus uncertainty, slices):** +2.9 [+1.0, +4.9], all 5 seeds positive. Lower bound above 0, so as declared, the advantage over uncertainty is described as robust to this leakage control.
- **Minus random:** +4.9 [+3.1, +6.7]. **Minus `clip_text_only`:** +2.4 [+0.7, +4.1]. Both robust by the same rule.
- **Guardrail:** fails. Overall minus uncertainty −1.9 [−2.8, −1.1]; minus random −0.5 [−1.07, +0.1], lower bound just past the −1 margin. Untargeted classes minus random −1.8 [−2.4, −1.2].
- **Label allocation:** 1.03 slice points per 100 extra slice-class labels against uncertainty's 3.48, so the slice gain is again described as coming mainly from where the labels go.
- **Observed, not declared in advance:** on slice test images with no pool image at cosine >= 0.90 (930 of 1,791), minus uncertainty +1.9 [−0.6, +4.4] and minus `clip_text_only` +0.5 [−1.7, +2.9], both not significant. Same pattern as the earlier runs for uncertainty. The machine slept for about 2.5 hours mid-run; the run paused and resumed without loss.

**2026-12-07, late evening, before the ResNet-50 run exists.** A generality check on the classifier, declared in advance.

- Why: every run so far trained ResNet-18. Whether the result is about the method or about a small classifier is open.
- What: `configs/resnet50_visual.yaml` is `visual_grouped.yaml` (same 60,000 images, same visual-grouped split, same seeds, strategies, rules and CIs) with `backbone: resnet50`. Two settings had to change to stay inside the unchanged 20% GPU cap: training batch 128 -> 64 (ResNet-50 at 128 reserved 6.83 GB against a 6.83 GB cap) and eval batch 512 -> 256 (no effect on results). Learning rate, epochs and everything else are kept as they are; nothing was tuned for ResNet-50, so it may be under-trained or over-trained relative to its best, and the write-up says so. Failure slices are frozen from this run's own seed-0 model, so they can differ from the ResNet-18 slices. `tests/test_configs.py` checks that each config differs from `default.yaml` only in the keys its header declares.
- Readings fixed now. Primary: CLIP mining minus uncertainty on the slices, two-level CI. If its lower bound is above 0, the advantage over uncertainty is described as carrying over to a larger backbone. If not, it is described as not shown beyond ResNet-18. The same rule applies to CLIP mining minus random and minus `clip_text_only`. Guardrail and label-allocation readings apply unchanged. This run is reported next to the ResNet-18 visual-grouped run, not pooled with it; differences between the two backbones' absolute accuracies are context, not a test.

**2026-12-08, ResNet-50 run finished.** How the readings declared in the previous entry came out. Nothing here changes a rule or a verdict.

- Verdict as generated: "CLIP mining beats random but not uncertainty sampling." `scripts/verify_run.py` passes; the split is byte-identical to the ResNet-18 visual-grouped run, and 17 of the 20 frozen slice classes are shared with it. The seed-0 starting model reached 0.685 val accuracy (ResNet-18: 0.607), so the untuned settings trained it normally.
- **Primary (CLIP mining minus uncertainty, slices):** +1.4 [−0.3, +3.1]; all 5 seeds positive, but the lower bound is below 0. As declared, the advantage over uncertainty is described as **not shown beyond ResNet-18**. Secondary, mean over rounds 1 to 3: +1.4 [+0.2, +2.6].
- **Minus random:** +2.9 [+0.6, +5.2], lower bound above 0, so it carries over; one seed is −0.4, and the report's caveat marks it as fragile. **Minus `clip_text_only`:** +2.6 [+0.8, +4.4], carries over.
- **Guardrail:** fails. Overall minus random −1.2 [−2.0, −0.5], minus uncertainty −3.2 [−3.9, −2.5]. Untargeted classes minus random −2.2.
- **Label allocation:** 0.64 slice points per 100 extra slice-class labels against uncertainty's 4.00; same description as before.
- **Observed, not declared:** plain nearest neighbours again did best among the mining variants (text rerank minus no rerank −1.4 [−2.9, +0.1]). On slice test images with no pool image at cosine >= 0.90, minus uncertainty −1.7 [−4.1, +0.8].

**2026-12-08, before the Stanford Cars run exists.** A second dataset, declared in advance.

- Why: every run so far used VMMRdb. Whether the result is about the method or about this one dataset is open.
- Data: Stanford Cars, 16,185 images in the 196 official make-model-year classes (48 to 136 per class), from the Hugging Face copy `tanganke/stanford_cars` at a pinned commit with pinned file hashes (`scripts/prepare_stanford_cars.py`; the original host is gone). The original train/test split is ignored; the pipeline makes its own (split_seed 42, same fractions).
- Scaled to the smaller dataset, chosen before any model was trained on it: all 196 classes, 150 labels per round × 3 rounds (about 1.4% of the 10,500-image pool per round, against 1.3% on VMMRdb), and the worst 40 classes on val as slices (20% of classes, as on VMMRdb). Everything else as in `visual_grouped.yaml`: ResNet-18, seeds, strategies, mining settings, rules and CIs. `tests/test_configs.py` lists exactly which keys differ.
- Leakage control: same method, threshold re-chosen from embeddings only. At 0.90, photos of the same model chain into groups of up to 84% of a class and the split guard stops the run (as designed). A visual check of 16 same-class pairs found mostly the same car from one press shoot at 0.95 to 0.97, and about half at 0.92 to 0.95. The rule: the lowest cut, in steps of 0.01, at which every class keeps at least 80% of its test, val and seed shares. That is 0.93. Test images with a same-class image outside test: 0 at >= 0.93, 273 at >= 0.92 (plain split: 409), 849 at >= 0.90 (plain: 911). Leakage below 0.93 is reduced little, and the write-up says so.
- Known limits before the run: test has about 2,400 images, about 480 of them in the slices, so CIs will be wider than on VMMRdb; CLIP's pretraining very likely includes Stanford Cars-like press photos.
- Readings fixed now. Primary: CLIP mining minus uncertainty on the slices, two-level CI. If its lower bound is above 0, the advantage over uncertainty is described as holding on a second dataset; if not, as not shown beyond VMMRdb. The same rule applies to CLIP mining minus random and minus `clip_text_only`. Guardrail and label-allocation readings apply unchanged. Reported next to the VMMRdb runs, not pooled.

**2026-12-08, Stanford Cars run finished.** How the readings declared in the previous entry came out. Nothing here changes a rule or a verdict.

- Verdict as generated: "CLIP mining helps the slices but breaks the overall-accuracy guardrail." `scripts/verify_run.py` passes. The split matched the declared one exactly (seed 1,616, pool 10,518, val 1,616, test 2,412; 473 test images in the 40 slice classes). The seed-0 starting model reached 0.382 val accuracy (about 8 starting images per class).
- **Primary (CLIP mining minus uncertainty, slices):** +10.4 [+7.0, +13.9], all 5 seeds positive. As declared, the advantage over uncertainty is described as **holding on a second dataset**. Mean over rounds 1 to 3: +7.5 [+5.1, +9.8].
- **Minus random:** +10.4 [+6.0, +14.8], all seeds positive, holds. **Minus `clip_text_only`:** +2.7 [−0.8, +6.2], lower bound below 0, so the advantage over CLIP text-only is **not shown beyond VMMRdb**. CLIP text-only alone beat random by +7.8 [+2.5, +13.1]; CLIP's zero-shot accuracy here is 0.52 on the slices (VMMRdb: about 0.26 to 0.31), as the known-limits line expected.
- **Guardrail:** fails, but differently from VMMRdb. Overall minus random +0.6 [−1.4, +2.3], minus uncertainty +0.2 [−1.3, +1.7]: the means are not negative, but the small test set leaves the lower bounds below −1. Untargeted classes minus random −1.8 [−3.6, −0.2], minus uncertainty −2.2 [−3.9, −0.5].
- **Label allocation:** mining 7.1 slice points per 100 extra slice-class labels; uncertainty 0.0 (it moved 18 extra labels to the slices and gained nothing); `clip_text_only` 10.8. Unlike on VMMRdb, mining is more efficient per extra label than uncertainty here, though less than text-only.
- **Observed, not declared:** uncertainty did no better than random on the slices (0.0) or overall (+0.4), plausibly because the starting model is weak. Text-judged rerank was worse than both the pseudo rerank (−4.4 [−8.2, −0.7]) and plain nearest neighbours (−3.5 [−6.8, −0.3]). On slice test images with no pool image at cosine >= 0.90 (309 of 473), minus uncertainty +8.7 [+4.9, +12.4], minus text-only +1.4 [−2.6, +5.4].
