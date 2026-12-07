# Results

Seeds: 5. Test images: 8597 (1748 in the failure slices). 95% CIs from a two-level bootstrap (seeds and test images, resampled together, pairs kept).

## Final round

| strategy | slice acc | overall acc | rest acc |
|---|---|---|---|
| random | 0.485 [0.464, 0.505] | 0.691 [0.682, 0.699] | 0.743 [0.734, 0.752] |
| uncertainty | 0.497 [0.477, 0.516] | 0.700 [0.691, 0.708] | 0.752 [0.743, 0.761] |
| clip_mining | 0.516 [0.495, 0.537] | 0.681 [0.672, 0.690] | 0.723 [0.714, 0.733] |
| clip_mining_no_dedup | 0.520 [0.498, 0.541] | 0.685 [0.676, 0.693] | 0.727 [0.717, 0.736] |
| clip_mining_pseudo | 0.518 [0.497, 0.539] | 0.686 [0.677, 0.695] | 0.729 [0.719, 0.738] |
| clip_mining_no_rerank | 0.519 [0.498, 0.540] | 0.685 [0.676, 0.694] | 0.727 [0.717, 0.736] |
| clip_text_only | 0.498 [0.477, 0.518] | 0.687 [0.678, 0.696] | 0.735 [0.725, 0.744] |

## Paired differences (final round)

Two-level CI first; image-only CI (the pre-amendment method) in brackets after it.

- CLIP mining minus random, slices: +0.032 [+0.015, +0.048] (image-only +0.032 [+0.020, +0.044]); per seed: +0.018, +0.030, +0.041, +0.033, +0.037
- CLIP mining minus uncertainty, slices: +0.019 [+0.003, +0.036] (image-only +0.019 [+0.006, +0.033]); per seed: +0.017, +0.016, +0.025, +0.025, +0.014
- CLIP mining minus random, overall: -0.009 [-0.016, -0.003] (image-only -0.009 [-0.014, -0.005]); per seed: -0.011, -0.009, -0.003, -0.014, -0.009
- CLIP mining minus uncertainty, overall: -0.019 [-0.025, -0.012] (image-only -0.019 [-0.024, -0.014]); per seed: -0.021, -0.016, -0.015, -0.018, -0.024
- Dedup on minus off, slices: -0.003 [-0.020, +0.013] (image-only -0.003 [-0.013, +0.006]); per seed: -0.017, -0.016, +0.013, +0.001, +0.003
- Text rerank minus pseudo rerank, slices: -0.002 [-0.018, +0.014] (image-only -0.002 [-0.012, +0.009]); per seed: -0.006, -0.005, +0.013, +0.006, -0.015
- Text rerank minus no rerank, slices: -0.003 [-0.018, +0.012] (image-only -0.003 [-0.013, +0.007]); per seed: -0.008, +0.003, -0.005, +0.010, -0.014

**Verdict:** CLIP mining helps the slices but breaks the overall-accuracy guardrail.


## Secondary (declared before the report was read; do not change the verdict)

- CLIP mining minus random, untargeted classes: -0.020 [-0.027, -0.013]; per seed: -0.019, -0.019, -0.014, -0.026, -0.021
- CLIP mining minus uncertainty, untargeted classes: -0.029 [-0.036, -0.022]; per seed: -0.031, -0.024, -0.025, -0.029, -0.033
- CLIP mining minus random, slices, mean over rounds 1..R: +0.025 [+0.015, +0.035]; per seed: +0.019, +0.025, +0.030, +0.024, +0.027
- CLIP mining minus uncertainty, slices, mean over rounds 1..R: +0.019 [+0.007, +0.032]; per seed: +0.026, +0.017, +0.028, +0.019, +0.007
- CLIP mining minus CLIP text-only, slices: +0.019 [+0.001, +0.036]; per seed: +0.013, +0.017, +0.033, +0.021, +0.010
- CLIP text-only minus random, slices: +0.013 [-0.003, +0.029]; per seed: +0.005, +0.013, +0.007, +0.012, +0.027

- Searching near the failures adds to CLIP text-only targeting on the slices.
- On the untargeted classes, a drop of more than 0.01 against random can't be ruled out (mean -0.020, CI lower bound -0.027).
- On the untargeted classes, a drop of more than 0.01 against uncertainty can't be ruled out (mean -0.029, CI lower bound -0.036).

## Context: CLIP zero-shot accuracy on test

Slices 0.293, untargeted classes 0.362, overall 0.348. CLIP is never the scored classifier; this shows how much the text judge already knows about each group.

## Batch diagnostics (mean over rounds and seeds)

| strategy | mining precision | diversity |
|---|---|---|
| clip_mining | 0.517 | 0.233 |
| clip_mining_no_dedup | 0.504 | 0.231 |
| clip_mining_no_rerank | 0.508 | 0.223 |
| clip_mining_pseudo | 0.504 | 0.225 |
| clip_text_only | 0.308 | 0.349 |
| random | 0.200 | 0.314 |
| uncertainty | 0.259 | 0.328 |
