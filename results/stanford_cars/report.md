# Results

Seeds: 5. Test images: 2412 (473 in the failure slices). 95% CIs from a two-level bootstrap (seeds and test images, resampled together, pairs kept).

## Final round

| strategy | slice acc | overall acc | rest acc |
|---|---|---|---|
| random | 0.343 [0.300, 0.389] | 0.480 [0.463, 0.498] | 0.514 [0.495, 0.533] |
| uncertainty | 0.343 [0.309, 0.379] | 0.484 [0.467, 0.500] | 0.518 [0.498, 0.537] |
| clip_mining | 0.448 [0.407, 0.488] | 0.486 [0.466, 0.505] | 0.496 [0.475, 0.516] |
| clip_mining_no_dedup | 0.455 [0.414, 0.497] | 0.494 [0.476, 0.511] | 0.503 [0.482, 0.524] |
| clip_mining_pseudo | 0.491 [0.449, 0.532] | 0.473 [0.456, 0.490] | 0.468 [0.450, 0.487] |
| clip_mining_no_rerank | 0.483 [0.444, 0.522] | 0.467 [0.447, 0.487] | 0.463 [0.440, 0.486] |
| clip_text_only | 0.421 [0.379, 0.463] | 0.492 [0.473, 0.511] | 0.509 [0.489, 0.530] |

## Paired differences (final round)

Two-level CI first; image-only CI (the pre-amendment method) in brackets after it.

- CLIP mining minus random, slices: +0.104 [+0.060, +0.148] (image-only +0.104 [+0.080, +0.129]); per seed: +0.082, +0.127, +0.118, +0.150, +0.044
- CLIP mining minus uncertainty, slices: +0.104 [+0.070, +0.139] (image-only +0.104 [+0.081, +0.130]); per seed: +0.129, +0.121, +0.097, +0.089, +0.087
- CLIP mining minus random, overall: +0.006 [-0.014, +0.023] (image-only +0.006 [-0.004, +0.016]); per seed: +0.005, +0.010, +0.021, +0.016, -0.022
- CLIP mining minus uncertainty, overall: +0.002 [-0.013, +0.017] (image-only +0.002 [-0.008, +0.013]); per seed: +0.006, -0.000, +0.012, +0.008, -0.013
- Dedup on minus off, slices: -0.008 [-0.044, +0.027] (image-only -0.008 [-0.026, +0.011]); per seed: -0.011, +0.032, -0.006, +0.004, -0.057
- Text rerank minus pseudo rerank, slices: -0.044 [-0.082, -0.007] (image-only -0.044 [-0.067, -0.020]); per seed: -0.023, -0.021, -0.023, -0.057, -0.093
- Text rerank minus no rerank, slices: -0.035 [-0.068, -0.003] (image-only -0.035 [-0.060, -0.009]); per seed: -0.030, -0.032, -0.025, -0.027, -0.061

**Verdict:** CLIP mining helps the slices but breaks the overall-accuracy guardrail.


## Secondary (declared before the report was read; do not change the verdict)

- CLIP mining minus random, untargeted classes: -0.018 [-0.036, -0.002]; per seed: -0.014, -0.019, -0.003, -0.017, -0.039
- CLIP mining minus uncertainty, untargeted classes: -0.022 [-0.039, -0.005]; per seed: -0.024, -0.030, -0.009, -0.011, -0.038
- CLIP mining minus random, slices, mean over rounds 1..R: +0.076 [+0.051, +0.101]; per seed: +0.058, +0.085, +0.093, +0.090, +0.056
- CLIP mining minus uncertainty, slices, mean over rounds 1..R: +0.075 [+0.051, +0.098]; per seed: +0.067, +0.075, +0.092, +0.063, +0.075
- CLIP mining minus CLIP text-only, slices: +0.027 [-0.008, +0.062]; per seed: +0.063, +0.000, +0.021, +0.017, +0.032
- CLIP text-only minus random, slices: +0.078 [+0.025, +0.131]; per seed: +0.019, +0.127, +0.097, +0.133, +0.013

- Mining near the failures and CLIP text-only targeting are not distinguishable on the slices; any gain over random can't be credited to the image search.
- On the untargeted classes, a drop of more than 0.01 against random can't be ruled out (mean -0.018, CI lower bound -0.036).
- On the untargeted classes, a drop of more than 0.01 against uncertainty can't be ruled out (mean -0.022, CI lower bound -0.039).

## Exploratory: where the gain comes from

Added after the main run's report was read (amendments log). Exploratory for the main run; declared before the split-7 replication's results existed.

| strategy | slice-class labels (of total) | slice change vs random | rest change vs random | slice points per 100 extra slice labels |
|---|---|---|---|---|
| random | 89 / 450 | +0.000 | +0.000 | n/a |
| uncertainty | 107 / 450 | +0.000 | +0.004 | 0.00 |
| clip_mining | 236 / 450 | +0.104 | -0.018 | 7.13 |
| clip_mining_no_dedup | 236 / 450 | +0.112 | -0.011 | 7.66 |
| clip_mining_pseudo | 269 / 450 | +0.148 | -0.045 | 8.22 |
| clip_mining_no_rerank | 301 / 450 | +0.140 | -0.051 | 6.59 |
| clip_text_only | 162 / 450 | +0.078 | -0.004 | 10.78 |

Slice test images with no pool image at cosine >= 0.90: 309 of 473. Paired differences on that subset:

- clip mining minus random slice: +0.090 [+0.039, +0.140]; per seed: +0.055, +0.087, +0.120, +0.149, +0.039
- clip mining minus uncertainty slice: +0.087 [+0.049, +0.124]; per seed: +0.107, +0.087, +0.078, +0.061, +0.100
- clip mining minus clip text only slice: +0.014 [-0.026, +0.054]; per seed: +0.036, -0.019, +0.006, +0.013, +0.036
- uncertainty minus random slice: +0.003 [-0.055, +0.063]; per seed: -0.052, +0.000, +0.042, +0.087, -0.061

## Context: CLIP zero-shot accuracy on test

Slices 0.516, untargeted classes 0.596, overall 0.580. CLIP is never the scored classifier; this shows how much the text judge already knows about each group.

## Batch diagnostics (mean over rounds and seeds)

| strategy | mining precision | diversity |
|---|---|---|
| clip_mining | 0.524 | 0.318 |
| clip_mining_no_dedup | 0.524 | 0.316 |
| clip_mining_no_rerank | 0.669 | 0.316 |
| clip_mining_pseudo | 0.599 | 0.316 |
| clip_text_only | 0.359 | 0.405 |
| random | 0.199 | 0.390 |
| uncertainty | 0.238 | 0.387 |
