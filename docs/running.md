# Running it on the 5090

Linux side of the dual boot. Run one stage at a time the first time through, and check each output before going on.

## 0. Setup

```bash
nvidia-smi                                  # GPU visible?
conda create -n hem python=3.11 -y && conda activate hem
git clone https://github.com/BattleTaco/clip-hard-example-mining && cd clip-hard-example-mining
pip install -e .
pytest -q                                   # 30 passed, about 10 s
```

The first `embed` stage downloads CLIP ViT-B/32 from Hugging Face (about 600 MB), so the machine needs internet the first time.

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

If anything crashes here, fix it before the full run. Note how long `run` took; the full run is roughly 30 to 40 times the work.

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
If it stops, rerun the same command; finished (strategy, seed) pairs are skipped. Watch progress with `mlflow ui` or `tail -f artifacts/vmmrdb/rounds.jsonl`.

```bash
python scripts/run_all.py --config configs/default.yaml --stage report
```
**Read `report.md` and `slice_curve.png`.** The verdict line applies the plan's rules as written. Whatever it says is the result.

## 4. After

- Results table and an honest "what this does and doesn't show" section into the README.
- Make the repo public, pin it, and add the real numbers to the resume and LinkedIn.
- Bring `embed.json`, `failure_slices.json`, and `report.md` back to me and I'll check the write-up against them.
