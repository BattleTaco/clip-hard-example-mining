# Results

Seeds: 5. Test images: 8925 (1791 in the failure slices). 95% CIs from a two-level bootstrap (seeds and test images, resampled together, pairs kept).

## Final round

| strategy | slice acc | overall acc | rest acc |
|---|---|---|---|
| random | 0.466 [0.446, 0.486] | 0.660 [0.651, 0.669] | 0.709 [0.699, 0.718] |
| uncertainty | 0.485 [0.464, 0.506] | 0.675 [0.664, 0.685] | 0.722 [0.712, 0.733] |
| clip_mining | 0.515 [0.494, 0.535] | 0.655 [0.646, 0.664] | 0.691 [0.681, 0.701] |
| clip_mining_no_dedup | 0.506 [0.484, 0.527] | 0.649 [0.639, 0.659] | 0.685 [0.675, 0.696] |
| clip_mining_pseudo | 0.508 [0.487, 0.529] | 0.652 [0.643, 0.660] | 0.688 [0.678, 0.697] |
| clip_mining_no_rerank | 0.509 [0.489, 0.530] | 0.652 [0.643, 0.661] | 0.688 [0.678, 0.698] |
| clip_text_only | 0.491 [0.469, 0.512] | 0.657 [0.647, 0.667] | 0.699 [0.688, 0.709] |

## Paired differences (final round)

Two-level CI first; image-only CI (the pre-amendment method) in brackets after it.

- CLIP mining minus random, slices: +0.049 [+0.031, +0.067] (image-only +0.049 [+0.036, +0.062]); per seed: +0.039, +0.047, +0.064, +0.044, +0.051
- CLIP mining minus uncertainty, slices: +0.029 [+0.010, +0.049] (image-only +0.029 [+0.016, +0.043]); per seed: +0.009, +0.031, +0.048, +0.031, +0.028
- CLIP mining minus random, overall: -0.005 [-0.011, +0.001] (image-only -0.005 [-0.009, -0.000]); per seed: -0.006, -0.006, -0.003, -0.001, -0.006
- CLIP mining minus uncertainty, overall: -0.019 [-0.028, -0.011] (image-only -0.019 [-0.024, -0.014]); per seed: -0.022, -0.030, -0.011, -0.015, -0.019
- Dedup on minus off, slices: +0.009 [-0.005, +0.024] (image-only +0.009 [-0.000, +0.019]); per seed: +0.009, +0.018, +0.003, +0.017, -0.001
- Text rerank minus pseudo rerank, slices: +0.007 [-0.008, +0.022] (image-only +0.007 [-0.004, +0.018]); per seed: +0.004, +0.011, -0.005, +0.013, +0.011
- Text rerank minus no rerank, slices: +0.006 [-0.010, +0.021] (image-only +0.006 [-0.005, +0.016]); per seed: -0.007, +0.011, +0.017, +0.008, -0.002

**Verdict:** CLIP mining helps the slices but breaks the overall-accuracy guardrail.


## Secondary (declared before the report was read; do not change the verdict)

- CLIP mining minus random, untargeted classes: -0.018 [-0.024, -0.012]; per seed: -0.017, -0.019, -0.020, -0.013, -0.021
- CLIP mining minus uncertainty, untargeted classes: -0.032 [-0.041, -0.023]; per seed: -0.030, -0.045, -0.026, -0.026, -0.031
- CLIP mining minus random, slices, mean over rounds 1..R: +0.038 [+0.025, +0.050]; per seed: +0.028, +0.040, +0.046, +0.035, +0.040
- CLIP mining minus uncertainty, slices, mean over rounds 1..R: +0.025 [+0.011, +0.040]; per seed: +0.010, +0.025, +0.041, +0.030, +0.020
- CLIP mining minus CLIP text-only, slices: +0.024 [+0.007, +0.041]; per seed: +0.035, +0.027, +0.018, +0.017, +0.022
- CLIP text-only minus random, slices: +0.025 [+0.006, +0.044]; per seed: +0.004, +0.020, +0.045, +0.027, +0.028

- Searching near the failures adds to CLIP text-only targeting on the slices.
- On the untargeted classes, a drop of more than 0.01 against random can't be ruled out (mean -0.018, CI lower bound -0.024).
- On the untargeted classes, a drop of more than 0.01 against uncertainty can't be ruled out (mean -0.032, CI lower bound -0.041).

## Exploratory: where the gain comes from

Added after the main run's report was read (amendments log). Exploratory for the main run; declared before the split-7 replication's results existed.

| strategy | slice-class labels (of total) | slice change vs random | rest change vs random | slice points per 100 extra slice labels |
|---|---|---|---|---|
| random | 298 / 1500 | +0.000 | +0.000 | n/a |
| uncertainty | 354 / 1500 | +0.019 | +0.013 | 3.48 |
| clip_mining | 772 / 1500 | +0.049 | -0.018 | 1.03 |
| clip_mining_no_dedup | 769 / 1500 | +0.040 | -0.023 | 0.84 |
| clip_mining_pseudo | 784 / 1500 | +0.042 | -0.021 | 0.87 |
| clip_mining_no_rerank | 787 / 1500 | +0.043 | -0.021 | 0.89 |
| clip_text_only | 488 / 1500 | +0.025 | -0.010 | 1.32 |

Slice test images with no pool image at cosine >= 0.90: 930 of 1791. Paired differences on that subset:

- clip mining minus random slice: +0.041 [+0.017, +0.065]; per seed: +0.025, +0.040, +0.052, +0.028, +0.062
- clip mining minus uncertainty slice: +0.019 [-0.006, +0.044]; per seed: -0.004, +0.033, +0.031, +0.019, +0.017
- clip mining minus clip text only slice: +0.005 [-0.017, +0.029]; per seed: +0.019, +0.014, -0.006, +0.001, -0.001
- uncertainty minus random slice: +0.022 [-0.001, +0.045]; per seed: +0.029, +0.006, +0.020, +0.009, +0.045

## Context: CLIP zero-shot accuracy on test

Slices 0.306, untargeted classes 0.375, overall 0.361. CLIP is never the scored classifier; this shows how much the text judge already knows about each group.

## Batch diagnostics (mean over rounds and seeds)

| strategy | mining precision | diversity |
|---|---|---|
| clip_mining | 0.514 | 0.244 |
| clip_mining_no_dedup | 0.513 | 0.243 |
| clip_mining_no_rerank | 0.525 | 0.236 |
| clip_mining_pseudo | 0.523 | 0.237 |
| clip_text_only | 0.325 | 0.365 |
| random | 0.199 | 0.312 |
| uncertainty | 0.236 | 0.326 |
