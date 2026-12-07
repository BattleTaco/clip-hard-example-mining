# Results

Seeds: 5. Test images: 8845 (1798 in the failure slices). 95% CIs from a two-level bootstrap (seeds and test images, resampled together, pairs kept).

## Final round

| strategy | slice acc | overall acc | rest acc |
|---|---|---|---|
| random | 0.469 [0.447, 0.491] | 0.682 [0.672, 0.692] | 0.736 [0.726, 0.746] |
| uncertainty | 0.479 [0.459, 0.499] | 0.690 [0.681, 0.698] | 0.744 [0.734, 0.753] |
| clip_mining | 0.502 [0.481, 0.522] | 0.673 [0.664, 0.682] | 0.717 [0.707, 0.727] |
| clip_mining_no_dedup | 0.505 [0.484, 0.525] | 0.675 [0.666, 0.683] | 0.718 [0.708, 0.728] |
| clip_mining_pseudo | 0.507 [0.487, 0.527] | 0.673 [0.664, 0.682] | 0.716 [0.706, 0.726] |
| clip_mining_no_rerank | 0.519 [0.498, 0.540] | 0.679 [0.670, 0.688] | 0.720 [0.710, 0.729] |
| clip_text_only | 0.474 [0.453, 0.495] | 0.678 [0.669, 0.687] | 0.730 [0.720, 0.739] |

## Paired differences (final round)

Two-level CI first; image-only CI (the pre-amendment method) in brackets after it.

- CLIP mining minus random, slices: +0.033 [+0.016, +0.048] (image-only +0.033 [+0.021, +0.044]); per seed: +0.038, +0.018, +0.031, +0.039, +0.036
- CLIP mining minus uncertainty, slices: +0.023 [+0.006, +0.040] (image-only +0.023 [+0.010, +0.035]); per seed: +0.014, +0.018, +0.024, +0.035, +0.022
- CLIP mining minus random, overall: -0.009 [-0.017, -0.001] (image-only -0.009 [-0.013, -0.004]); per seed: -0.010, -0.021, -0.002, -0.006, -0.004
- CLIP mining minus uncertainty, overall: -0.017 [-0.024, -0.010] (image-only -0.017 [-0.022, -0.012]); per seed: -0.025, -0.017, -0.009, -0.016, -0.016
- Dedup on minus off, slices: -0.003 [-0.017, +0.011] (image-only -0.003 [-0.012, +0.006]); per seed: -0.017, -0.002, +0.004, -0.004, +0.004
- Text rerank minus pseudo rerank, slices: -0.005 [-0.019, +0.009] (image-only -0.005 [-0.015, +0.005]); per seed: -0.010, -0.004, +0.004, -0.006, -0.009
- Text rerank minus no rerank, slices: -0.017 [-0.033, -0.001] (image-only -0.017 [-0.028, -0.006]); per seed: -0.017, -0.021, -0.018, +0.000, -0.028

**Verdict:** CLIP mining helps the slices but breaks the overall-accuracy guardrail.


## Secondary (declared before the report was read; do not change the verdict)

- CLIP mining minus random, untargeted classes: -0.019 [-0.027, -0.011]; per seed: -0.022, -0.031, -0.011, -0.018, -0.014
- CLIP mining minus uncertainty, untargeted classes: -0.027 [-0.035, -0.019]; per seed: -0.035, -0.026, -0.018, -0.029, -0.026
- CLIP mining minus random, slices, mean over rounds 1..R: +0.026 [+0.012, +0.039]; per seed: +0.035, +0.006, +0.029, +0.027, +0.035
- CLIP mining minus uncertainty, slices, mean over rounds 1..R: +0.021 [+0.009, +0.034]; per seed: +0.016, +0.012, +0.024, +0.032, +0.022
- CLIP mining minus CLIP text-only, slices: +0.027 [+0.008, +0.047]; per seed: +0.026, +0.042, +0.031, +0.031, +0.007
- CLIP text-only minus random, slices: +0.005 [-0.016, +0.025]; per seed: +0.012, -0.024, +0.001, +0.008, +0.029

- Searching near the failures adds to CLIP text-only targeting on the slices.
- On the untargeted classes, a drop of more than 0.01 against random can't be ruled out (mean -0.019, CI lower bound -0.027).
- On the untargeted classes, a drop of more than 0.01 against uncertainty can't be ruled out (mean -0.027, CI lower bound -0.035).

## Exploratory: where the gain comes from

Added after the main run's report was read (amendments log). Exploratory for the main run; declared before the split-7 replication's results existed.

| strategy | slice-class labels (of total) | slice change vs random | rest change vs random | slice points per 100 extra slice labels |
|---|---|---|---|---|
| random | 296 / 1500 | +0.000 | +0.000 | n/a |
| uncertainty | 373 / 1500 | +0.010 | +0.008 | 1.29 |
| clip_mining | 719 / 1500 | +0.033 | -0.019 | 0.77 |
| clip_mining_no_dedup | 707 / 1500 | +0.035 | -0.018 | 0.86 |
| clip_mining_pseudo | 731 / 1500 | +0.038 | -0.020 | 0.87 |
| clip_mining_no_rerank | 748 / 1500 | +0.050 | -0.016 | 1.10 |
| clip_text_only | 377 / 1500 | +0.005 | -0.006 | 0.64 |

Slice test images with no pool image at cosine >= 0.90: 830 of 1798. Paired differences on that subset:

- clip mining minus random slice: +0.021 [-0.002, +0.045]; per seed: +0.033, +0.001, +0.017, +0.024, +0.031
- clip mining minus uncertainty slice: +0.009 [-0.015, +0.033]; per seed: -0.005, +0.005, +0.006, +0.030, +0.007
- clip mining minus clip text only slice: -0.005 [-0.031, +0.020]; per seed: -0.027, +0.005, +0.001, +0.004, -0.007
- uncertainty minus random slice: +0.013 [-0.012, +0.038]; per seed: +0.037, -0.004, +0.011, -0.006, +0.024

## Context: CLIP zero-shot accuracy on test

Slices 0.279, untargeted classes 0.373, overall 0.354. CLIP is never the scored classifier; this shows how much the text judge already knows about each group.

## Batch diagnostics (mean over rounds and seeds)

| strategy | mining precision | diversity |
|---|---|---|
| clip_mining | 0.479 | 0.231 |
| clip_mining_no_dedup | 0.471 | 0.232 |
| clip_mining_no_rerank | 0.499 | 0.220 |
| clip_mining_pseudo | 0.487 | 0.221 |
| clip_text_only | 0.252 | 0.359 |
| random | 0.197 | 0.314 |
| uncertainty | 0.248 | 0.326 |
