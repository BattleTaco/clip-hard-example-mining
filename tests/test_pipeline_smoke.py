"""Push fake data through every stage on CPU. Checks wiring and bookkeeping, not science."""

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_all  # noqa: E402


def test_full_pipeline_on_synthetic_data(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text())
    cfg["paths"]["artifacts"] = str(tmp_path / "artifacts")
    cfg["dataset"]["root"] = str(tmp_path / "data")
    cfg_path = tmp_path / "smoke.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    run_all.main(["--config", str(cfg_path), "--smoke"])

    out = Path(cfg["paths"]["artifacts"])
    for name in ["manifest.csv", "split.json", "failure_slices.json", "summary.json", "report.md",
                 "results_table.csv", "slice_curve.png", "embed.json"]:
        assert (out / name).exists(), name

    recs = [json.loads(line) for line in (out / "rounds.jsonl").read_text().splitlines()]
    budget = cfg["mining"]["budget_per_round"]
    rounds = cfg["mining"]["rounds"]
    assert len(recs) == len(cfg["strategies"]) * len(cfg["seeds"]) * (rounds + 1)
    for r in recs:
        # Every strategy spends exactly the same number of labels by each round.
        assert r["labels_spent"] == r["round"] * budget
        if r["round"] > 0:
            assert r["batch_size"] == budget

    # Batches never contain seed, val, or test images, and never repeat across rounds.
    split = json.loads((out / "split.json").read_text())
    not_pool = set(split["seed_ids"]) | set(split["val_ids"]) | set(split["test_ids"])
    for strategy in cfg["strategies"]:
        for seed in cfg["seeds"]:
            seen = set()
            for rnd in range(1, rounds + 1):
                batch = set(json.loads((out / "preds" / strategy / f"seed{seed}_round{rnd}_batch.json").read_text()))
                assert not batch & not_pool
                assert not batch & seen
                seen |= batch

    # The exploratory section is produced and covers every strategy.
    summary = json.loads((out / "summary.json").read_text())
    alloc = summary["exploratory"]["label_allocation"]
    assert set(alloc) == set(cfg["strategies"])
    assert summary["exploratory"]["near_copy_sensitivity"]["n_slice_test"] > 0

    # Rerunning skips finished work instead of appending duplicates.
    run_all.main(["--config", str(cfg_path), "--smoke", "--stage", "run"])
    assert len((out / "rounds.jsonl").read_text().splitlines()) == len(recs)
