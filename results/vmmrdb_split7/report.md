# Results

Seeds: 5. Test images: 8533 (1734 in the failure slices). 95% CIs from a two-level bootstrap (seeds and test images, resampled together, pairs kept).

## Final round

| strategy | slice acc | overall acc | rest acc |
|---|---|---|---|
| random | 0.512 [0.492, 0.532] | 0.705 [0.697, 0.714] | 0.755 [0.745, 0.764] |
| uncertainty | 0.521 [0.502, 0.541] | 0.710 [0.702, 0.718] | 0.758 [0.749, 0.767] |
| clip_mining | 0.532 [0.511, 0.552] | 0.696 [0.687, 0.705] | 0.738 [0.728, 0.748] |
| clip_mining_no_dedup | 0.536 [0.515, 0.557] | 0.697 [0.688, 0.706] | 0.738 [0.728, 0.747] |
| clip_mining_pseudo | 0.525 [0.504, 0.545] | 0.694 [0.685, 0.702] | 0.737 [0.727, 0.746] |
| clip_mining_no_rerank | 0.529 [0.508, 0.549] | 0.695 [0.687, 0.704] | 0.738 [0.728, 0.747] |
| clip_text_only | 0.513 [0.493, 0.533] | 0.700 [0.691, 0.708] | 0.747 [0.737, 0.756] |

## Paired differences (final round)

Two-level CI first; image-only CI (the pre-amendment method) in brackets after it.

- CLIP mining minus random, slices: +0.020 [+0.004, +0.036] (image-only +0.020 [+0.008, +0.032]); per seed: +0.014, +0.025, +0.020, +0.013, +0.029
- CLIP mining minus uncertainty, slices: +0.011 [-0.005, +0.027] (image-only +0.011 [-0.001, +0.023]); per seed: +0.009, +0.007, +0.005, +0.013, +0.019
- CLIP mining minus random, overall: -0.009 [-0.016, -0.003] (image-only -0.009 [-0.014, -0.005]); per seed: -0.007, -0.013, -0.012, -0.009, -0.006
- CLIP mining minus uncertainty, overall: -0.014 [-0.022, -0.006] (image-only -0.014 [-0.019, -0.010]); per seed: -0.017, -0.022, -0.014, -0.013, -0.005
- Dedup on minus off, slices: -0.004 [-0.019, +0.009] (image-only -0.004 [-0.014, +0.006]); per seed: +0.001, -0.002, -0.003, -0.009, -0.009
- Text rerank minus pseudo rerank, slices: +0.007 [-0.008, +0.022] (image-only +0.007 [-0.004, +0.018]); per seed: +0.011, +0.007, -0.004, +0.007, +0.014
- Text rerank minus no rerank, slices: +0.003 [-0.013, +0.020] (image-only +0.003 [-0.008, +0.014]); per seed: +0.002, -0.007, -0.008, +0.013, +0.016

**Verdict:** CLIP mining beats random but not uncertainty sampling. That's the finding.


## Secondary (declared before the report was read; do not change the verdict)

- CLIP mining minus random, untargeted classes: -0.017 [-0.024, -0.010]; per seed: -0.013, -0.023, -0.021, -0.015, -0.014
- CLIP mining minus uncertainty, untargeted classes: -0.021 [-0.029, -0.012]; per seed: -0.024, -0.030, -0.019, -0.019, -0.011
- CLIP mining minus random, slices, mean over rounds 1..R: +0.017 [+0.005, +0.029]; per seed: +0.013, +0.008, +0.026, +0.012, +0.025
- CLIP mining minus uncertainty, slices, mean over rounds 1..R: +0.004 [-0.007, +0.017]; per seed: +0.005, -0.006, +0.004, +0.003, +0.016
- CLIP mining minus CLIP text-only, slices: +0.019 [+0.003, +0.035]; per seed: +0.026, +0.016, +0.009, +0.018, +0.024
- CLIP text-only minus random, slices: +0.001 [-0.015, +0.018]; per seed: -0.012, +0.009, +0.011, -0.005, +0.005

- Searching near the failures adds to CLIP text-only targeting on the slices.
- On the untargeted classes, a drop of more than 0.01 against random can't be ruled out (mean -0.017, CI lower bound -0.024).
- On the untargeted classes, a drop of more than 0.01 against uncertainty can't be ruled out (mean -0.021, CI lower bound -0.029).

## Exploratory: where the gain comes from

Added after the main run's report was read (amendments log). Exploratory for the main run; declared before the split-7 replication's results existed.

| strategy | slice-class labels (of total) | slice change vs random | rest change vs random | slice points per 100 extra slice labels |
|---|---|---|---|---|
| random | 291 / 1500 | +0.000 | +0.000 | n/a |
| uncertainty | 392 / 1500 | +0.009 | +0.004 | 0.91 |
| clip_mining | 666 / 1500 | +0.020 | -0.017 | 0.54 |
| clip_mining_no_dedup | 674 / 1500 | +0.025 | -0.017 | 0.64 |
| clip_mining_pseudo | 653 / 1500 | +0.013 | -0.018 | 0.36 |
| clip_mining_no_rerank | 672 / 1500 | +0.017 | -0.017 | 0.44 |
| clip_text_only | 432 / 1500 | +0.001 | -0.008 | 0.11 |

Slice test images with no pool image at cosine >= 0.90: 838 of 1734. Paired differences on that subset:

- clip mining minus random slice: +0.005 [-0.018, +0.027]; per seed: -0.004, +0.008, +0.011, +0.013, -0.006
- clip mining minus uncertainty slice: -0.018 [-0.042, +0.007]; per seed: -0.004, -0.032, -0.026, -0.006, -0.020
- clip mining minus clip text only slice: -0.015 [-0.040, +0.011]; per seed: +0.008, -0.037, -0.014, -0.013, -0.019
- uncertainty minus random slice: +0.022 [-0.002, +0.047]; per seed: +0.000, +0.041, +0.037, +0.019, +0.014

## Context: CLIP zero-shot accuracy on test

Slices 0.257, untargeted classes 0.370, overall 0.347. CLIP is never the scored classifier; this shows how much the text judge already knows about each group.

## Batch diagnostics (mean over rounds and seeds)

| strategy | mining precision | diversity |
|---|---|---|
| clip_mining | 0.444 | 0.233 |
| clip_mining_no_dedup | 0.450 | 0.234 |
| clip_mining_no_rerank | 0.448 | 0.224 |
| clip_mining_pseudo | 0.435 | 0.225 |
| clip_text_only | 0.288 | 0.360 |
| random | 0.194 | 0.312 |
| uncertainty | 0.262 | 0.328 |
