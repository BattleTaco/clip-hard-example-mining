# Running it on the 5090

Linux side of the dual boot. Run one stage at a time the first time through, and check each output before going on.

## 0. Setup

```bash
nvidia-smi                                  # GPU visible?
conda create -n hem python=3.11 -y && conda activate hem
git clone https://github.com/BattleTaco/clip-hard-example-mining && cd clip-hard-example-mining
pip install -e .
pytest -q                                   # 34 passed
```

The first `embed` stage downloads CLIP ViT-B/32 from Hugging Face (about 600 MB), so the machine needs internet the first time.

## Sharing the GPU with your other research

The run is set up to sit next to another job on the 5090 (the `resources` section of each config):

- It caps itself at 20% of GPU memory (about 6.4 GB; the pilot peaked at 2.2 GB). If it goes over, this run gets the out-of-memory error, not your other job.
- It refuses to start a stage if less than 7 GB is free.
- It uses at most 6 data loader workers and 8 CPU threads, at lower CPU priority.
- It frees CLIP from the GPU after embedding, so training only holds the classifier.

Before each stage, check there's room:

```bash
python scripts/check_capacity.py --config configs/default.yaml
```

It lists what's on the GPU right now and prints FAIL if this run won't fit. After the pilot, `artifacts/pilot/resources.jsonl` shows the real peak GPU memory and time per stage; if the peak is far under the cap, you can lower `gpu_mem_fraction` and `min_free_vram_gb` to leave your research more room. Settle `max_workers` before the real run and don't change it mid-run, since it affects augmentation randomness.

To give the GPU back mid-run, Ctrl-C (or detach and kill the tmux session). Rerunning the same command skips every finished strategy and seed, so you lose at most the one in progress.

## 1. Data

- Download `VMMRdb.zip` from the link in the [VMMRdb repo](https://github.com/faezetta/VMMRdb) README.
- Unzip so the folders sit directly under `data/VMMRdb/`:

```bash
ls data/VMMRdb | head          # honda_civic_2005 style folder names
ls data/VMMRdb | wc -l         # about 9,170 folders
find data/VMMRdb -type f | wc -l   # about 291,000 images
```

## 2. Pilot (about 15 minutes)

20 classes, 1 seed, 1 round. It only checks that every stage runs on real images at a sane speed. Its numbers don't get reported.

```bash
python scripts/run_all.py --config configs/pilot.yaml
```

If anything crashes here, fix it before the full run. Check `artifacts/pilot/resources.jsonl` for time and peak GPU memory per stage. The full run is roughly 30 to 40 times the work of the pilot's `run` stage.

## 2b. Estimate the full run's time

```bash
python scripts/run_all.py --config configs/default.yaml --stage prepare
python scripts/benchmark.py --config configs/default.yaml
```

It times the real training and eval loaders on this machine and prints an estimate for the run stage. If it says more than about a day, stop and send me the output before starting.

## 3. The real run, stage by stage

```bash
python scripts/run_all.py --config configs/default.yaml --stage prepare
```
**Check `artifacts/vmmrdb/prepare.json`:** 100 classes, split sizes, and the smallest class count. If the 100th class has very few images (under ~200), the per-class test set gets thin; note it.

```bash
python scripts/run_all.py --config configs/default.yaml --stage embed
```
**Check `embed.json`:**
- `test_dropped_near_dups`: some drops are expected (reposted listing photos). If the stage stops because more than 30% would be dropped, look at a few of the flagged pairs before touching the threshold, and log any change in the plan's amendments log.
- `neighbor_purity.overall`: the share of a seed image's 10 nearest pool images in the same class. This is the ceiling on how well mining can do. Write it down whatever it is.

```bash
python scripts/run_all.py --config configs/default.yaml --stage slices
```
**Check `failure_slices.json`:** the 20 worst classes and their val accuracy. Do they make sense (look-alike models, similar body styles)? Don't change them after this point; the file is hashed and the run will refuse an edited copy.

```bash
tmux new -s hem
python scripts/run_all.py --config configs/default.yaml --stage run   # a few hours
# detach with Ctrl-b d, reattach with: tmux attach -t hem
```
If it stops, rerun the same command; finished (strategy, seed) pairs are skipped. This is also how a strategy added to the config later (such as `clip_text_only`) gets run: only the new pairs train. Watch progress with `mlflow ui` or `tail -f artifacts/vmmrdb/rounds.jsonl`.

```bash
python scripts/run_all.py --config configs/default.yaml --stage report
```
**Read `report.md` and `slice_curve.png`.** The verdict line applies the plan's rules as written. Whatever it says is the result.

## 3b. Replication on a second split

After the main report, the same pipeline on `split_seed: 7` (pre-declared in the amendments log), in its own artifacts folder:

```bash
python scripts/run_all.py --config configs/replicate_split7.yaml
```

Report it next to the main run, not pooled with it.

## 4. After

- Results table and an honest "what this does and doesn't show" section into the README.
- Make the repo public, pin it, and add the real numbers to the resume and LinkedIn.
- Bring `embed.json`, `failure_slices.json`, and `report.md` back to me and I'll check the write-up against them.
