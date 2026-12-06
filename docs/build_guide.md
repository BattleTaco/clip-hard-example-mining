# Build guide

My working order for this project. Each phase ends with a checkpoint: something I can look at and say "this part is right" before building on it. Don't skip ahead; most of the ways this project can give a wrong answer happen in phases 1 and 2, and they fail silently.

Rough time on the 5090: a weekend for phases 0 to 3, another for 4 to 6.

**Update, 2026-12-05:** the code for every phase now exists and passes its tests on synthetic data. The phases map to stages of `scripts/run_all.py`: phase 0 and 1 are `prepare` and `embed`, phase 2's purity check is in `embed.json`, phase 3 is `slices`, phases 4 to 6 are `run` and `report`. The checkpoints below still apply: run one stage at a time on the real data and look at each output before moving on.

---

## Phase 0: Data

**Do:**
- Download VMMRdb (MIT license, images from used-car listings, labeled make_model_year).
- Collapse year: use `make_model` as the label. 9,170 year-level classes is too sparse.
- Keep the 100 most frequent `make_model` classes, and cap each class (say 600 images) so a few popular models don't dominate.
- Record the exact class list and image ids in a manifest file, and hash it.

**Watch out for:**
- Listing photos get reposted. Expect exact and near duplicates across the dataset. This matters in phase 1.
- Some images aren't cars (interiors, odometers, paperwork). Decide now whether to filter them (a CLIP zero-shot "photo of a car exterior" score works) and write the rule down before looking at results.

**Checkpoint:** a table of class counts, the manifest hash, and 20 random images per bucket (seed, pool, test) eyeballed by me.

## Phase 1: Splits and leakage tests

**Do:**
- Write `tests/test_leakage.py` first, then `data.py` until the tests pass.
- VMMRdb has no official test split, so make one: hold out a fixed test set stratified by class, before anything else.
- Deduplicate **across** splits with CLIP embeddings: any test image with a near-twin (cosine above ~0.95) in seed or pool gets dropped from test. Log how many.

**Watch out for:**
- If the near-dup check removes a lot, that's a finding about the dataset; note it.
- Pool labels: the only reader is `reveal_labels`. Add a test that monkeypatches the label dict and fails if anything else touches it.

**Checkpoint:** all leakage tests green, split sizes logged, near-dup count logged.

## Phase 2: Embeddings and a retrieval sanity check

**Do:**
- Embed everything once with CLIP ViT-B/32, normalized, cached with model name and preprocessing in the metadata.
- Sanity check before any training: for seed images, what fraction of their top-10 pool neighbors share the class? Report it overall and for the classes the model will later fail on.

**Why this matters:** if CLIP neighbors of a failing class are rarely that class, mining can't work, and I want to know that before blaming the reranker. It's also the first number an interviewer will ask about.

**Checkpoint:** neighbor purity table. Write it in the results log, whatever it is.

## Phase 3: Baseline classifier and failure slices

**Do:**
- Fine-tune the classifier on the seed set only. Same recipe for every later run; put it in the config and don't touch it again.
- On the validation split, pick the 20 worst classes and **freeze** them to `failure_slices.json` with a hash. After this file exists, the slices never change.

**Watch out for:**
- Don't tune the recipe on the test set. Validation only.
- If seed-set accuracy is already near the ceiling, there's nothing to fix: shrink the seed fraction.

**Checkpoint:** overall and per-class accuracy, the frozen slice file, everything logged to MLflow.

## Phase 4: Baseline strategies

**Do:**
- Implement random and uncertainty sampling with the same budget per round.
- Run the full loop (pick batch, reveal labels, retrain from scratch on seed + picked, evaluate) for one seed.

**Watch out for:**
- Retrain from the same starting weights each round, not by continuing the last run. Otherwise strategies differ in total training steps.

**Checkpoint:** two learning curves (slice accuracy vs labels spent), one seed. If uncertainty doesn't beat random at all, check the pipeline before going further; it usually should.

## Phase 5: CLIP mining

**Do:**
- Queries: embeddings of misclassified validation images in the frozen slices.
- Retrieve candidates, rerank, dedup, return exactly `budget` ids.
- Reranking without peeking at pool labels: decide the rule now. One honest option is Rocchio-style, pulling the query toward candidates the current model predicts as the target class with low confidence (likely hard positives) and away from ones it predicts confidently as other classes. Write the rule in the plan's amendments log before running it.

**Watch out for:**
- Measure, for analysis only, what fraction of each mined batch actually belongs to the failing classes (using hidden labels after the fact). That's "mining precision," and it explains the results either way.
- The no-dedup ablation must use the identical retrieval and rerank; only the dedup step changes.

**Checkpoint:** mining precision and batch diversity per round, one seed.

## Phase 6: Full run and the verdict

**Do:**
- All four strategies, 5 seeds, every round.
- Bootstrap CIs and paired differences, exactly as the plan says.
- Apply the decision rules as written. No new rules after seeing numbers.

**Checkpoint:** one results table and one figure (slice accuracy vs labels spent, all strategies, with CI bands).

## Phase 7: Ship it

- Results and an honest "what this does and doesn't show" section in the README.
- `python scripts/run_all.py` reproduces the table.
- Make the repo public, pin it in place of Kaggle, and add one line to the resume and LinkedIn projects sections, with the real numbers whatever they are. A clean tie with uncertainty sampling is still a good result if it's well measured.

---

## Interview prep this sets up

- "How did you know mining was helping and not just adding data?" Same budget, random and uncertainty baselines, paired CIs.
- "Couldn't CLIP just be finding the same images?" Cross-split near-dup removal in phase 1.
- "Why did it work / not work?" Neighbor purity (phase 2) and mining precision (phase 5).
- "How is this different from what you did at Flock?" Same idea, public data, built from scratch, and here I also measured it against baselines.
