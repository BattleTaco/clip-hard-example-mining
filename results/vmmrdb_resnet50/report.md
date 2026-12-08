# Results

Seeds: 5. Test images: 8925 (1789 in the failure slices). 95% CIs from a two-level bootstrap (seeds and test images, resampled together, pairs kept).

## Final round

| strategy | slice acc | overall acc | rest acc |
|---|---|---|---|
| random | 0.552 [0.526, 0.578] | 0.742 [0.733, 0.751] | 0.789 [0.781, 0.798] |
| uncertainty | 0.567 [0.548, 0.586] | 0.762 [0.754, 0.769] | 0.810 [0.802, 0.818] |
| clip_mining | 0.581 [0.561, 0.601] | 0.729 [0.721, 0.738] | 0.767 [0.758, 0.775] |
| clip_mining_no_dedup | 0.581 [0.561, 0.601] | 0.733 [0.724, 0.742] | 0.771 [0.762, 0.781] |
| clip_mining_pseudo | 0.590 [0.569, 0.610] | 0.734 [0.725, 0.742] | 0.770 [0.761, 0.779] |
| clip_mining_no_rerank | 0.595 [0.574, 0.614] | 0.732 [0.724, 0.741] | 0.767 [0.757, 0.776] |
| clip_text_only | 0.555 [0.534, 0.575] | 0.734 [0.726, 0.742] | 0.779 [0.770, 0.787] |

## Paired differences (final round)

Two-level CI first; image-only CI (the pre-amendment method) in brackets after it.

- CLIP mining minus random, slices: +0.029 [+0.006, +0.052] (image-only +0.029 [+0.016, +0.042]); per seed: +0.043, -0.004, +0.020, +0.053, +0.033
- CLIP mining minus uncertainty, slices: +0.014 [-0.003, +0.031] (image-only +0.014 [-0.000, +0.028]); per seed: +0.018, +0.013, +0.008, +0.015, +0.016
- CLIP mining minus random, overall: -0.012 [-0.020, -0.005] (image-only -0.012 [-0.017, -0.008]); per seed: -0.009, -0.019, -0.017, -0.003, -0.013
- CLIP mining minus uncertainty, overall: -0.032 [-0.039, -0.025] (image-only -0.032 [-0.037, -0.027]); per seed: -0.035, -0.038, -0.030, -0.027, -0.031
- Dedup on minus off, slices: -0.001 [-0.014, +0.013] (image-only -0.001 [-0.010, +0.009]); per seed: -0.005, -0.008, +0.003, +0.004, +0.003
- Text rerank minus pseudo rerank, slices: -0.009 [-0.024, +0.006] (image-only -0.009 [-0.020, +0.001]); per seed: -0.008, -0.010, +0.001, -0.008, -0.020
- Text rerank minus no rerank, slices: -0.014 [-0.029, +0.001] (image-only -0.014 [-0.025, -0.003]); per seed: -0.010, -0.020, -0.018, -0.018, -0.004

**Verdict:** CLIP mining beats random but not uncertainty sampling. That's the finding.

> Caveat: clip_mining_minus_random_slice: the CI excludes zero but the per-seed differences disagree in sign (+0.043, -0.004, +0.020, +0.053, +0.033). Read the result as fragile.

## Secondary (declared before the report was read; do not change the verdict)

- CLIP mining minus random, untargeted classes: -0.022 [-0.029, -0.016]; per seed: -0.021, -0.023, -0.026, -0.017, -0.024
- CLIP mining minus uncertainty, untargeted classes: -0.044 [-0.051, -0.036]; per seed: -0.048, -0.051, -0.040, -0.037, -0.042
- CLIP mining minus random, slices, mean over rounds 1..R: +0.023 [+0.010, +0.036]; per seed: +0.025, +0.011, +0.020, +0.035, +0.023
- CLIP mining minus uncertainty, slices, mean over rounds 1..R: +0.014 [+0.002, +0.026]; per seed: +0.011, +0.011, +0.012, +0.019, +0.019
- CLIP mining minus CLIP text-only, slices: +0.026 [+0.008, +0.044]; per seed: +0.025, +0.033, +0.017, +0.035, +0.019
- CLIP text-only minus random, slices: +0.003 [-0.022, +0.026]; per seed: +0.018, -0.037, +0.002, +0.018, +0.014

- Searching near the failures adds to CLIP text-only targeting on the slices.
- On the untargeted classes, a drop of more than 0.01 against random can't be ruled out (mean -0.022, CI lower bound -0.029).
- On the untargeted classes, a drop of more than 0.01 against uncertainty can't be ruled out (mean -0.044, CI lower bound -0.051).

## Exploratory: where the gain comes from

Added after the main run's report was read (amendments log). Exploratory for the main run; declared before the split-7 replication's results existed.

| strategy | slice-class labels (of total) | slice change vs random | rest change vs random | slice points per 100 extra slice labels |
|---|---|---|---|---|
| random | 299 / 1500 | +0.000 | +0.000 | n/a |
| uncertainty | 336 / 1500 | +0.015 | +0.021 | 4.00 |
| clip_mining | 750 / 1500 | +0.029 | -0.022 | 0.64 |
| clip_mining_no_dedup | 763 / 1500 | +0.030 | -0.018 | 0.64 |
| clip_mining_pseudo | 753 / 1500 | +0.038 | -0.019 | 0.83 |
| clip_mining_no_rerank | 773 / 1500 | +0.043 | -0.022 | 0.90 |
| clip_text_only | 410 / 1500 | +0.003 | -0.010 | 0.28 |

Slice test images with no pool image at cosine >= 0.90: 859 of 1789. Paired differences on that subset:

- clip mining minus random slice: +0.017 [-0.014, +0.048]; per seed: +0.024, -0.016, -0.001, +0.056, +0.021
- clip mining minus uncertainty slice: -0.017 [-0.041, +0.008]; per seed: -0.002, -0.029, -0.027, -0.002, -0.026
- clip mining minus clip text only slice: -0.006 [-0.030, +0.018]; per seed: -0.008, -0.010, -0.010, +0.009, -0.010
- uncertainty minus random slice: +0.034 [+0.009, +0.059]; per seed: +0.027, +0.013, +0.026, +0.058, +0.047

## Context: CLIP zero-shot accuracy on test

Slices 0.308, untargeted classes 0.374, overall 0.361. CLIP is never the scored classifier; this shows how much the text judge already knows about each group.

## Batch diagnostics (mean over rounds and seeds)

| strategy | mining precision | diversity |
|---|---|---|
| clip_mining | 0.500 | 0.235 |
| clip_mining_no_dedup | 0.508 | 0.236 |
| clip_mining_no_rerank | 0.515 | 0.229 |
| clip_mining_pseudo | 0.502 | 0.231 |
| clip_text_only | 0.273 | 0.361 |
| random | 0.199 | 0.312 |
| uncertainty | 0.224 | 0.323 |
