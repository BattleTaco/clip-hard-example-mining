"""Push fake data through every stage on CPU. Checks wiring and bookkeeping, not science."""

import json
import sys
from pathlib import Path

import pytest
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


def test_visual_grouping_rebuilds_split_in_embed_stage(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text())
    cfg["paths"]["artifacts"] = str(tmp_path / "artifacts")
    cfg["dataset"]["root"] = str(tmp_path / "data")
    cfg["dataset"]["group_by_listing"] = True
    cfg_path = tmp_path / "smoke.yaml"

    # Fake images of one class all share a colour, so at 0.9 each class is one group: the run must stop.
    cfg["dataset"]["visual_group_threshold"] = 0.9
    cfg_path.write_text(yaml.safe_dump(cfg))
    run_all.main(["--config", str(cfg_path), "--smoke", "--stage", "prepare"])
    with pytest.raises(ValueError, match="groups are too large"):
        run_all.main(["--config", str(cfg_path), "--smoke", "--stage", "embed"])

    # At a cut only exact reposts pass, the split is rebuilt and the grouping is recorded.
    cfg["dataset"]["visual_group_threshold"] = 0.99999
    cfg_path.write_text(yaml.safe_dump(cfg))
    run_all.main(["--config", str(cfg_path), "--smoke", "--stage", "embed"])
    out = Path(cfg["paths"]["artifacts"])
    info = json.loads((out / "embed.json").read_text())
    g = info["grouping"]
    assert g["visual_group_threshold"] == 0.99999 and g["images_in_multi_image_groups"] > 0
    assert "test_with_same_folder_neighbour_outside_test_ge_0.9" in g
    split = json.loads((out / "split.json").read_text())
    ids = [i for k in ["seed_ids", "pool_ids", "val_ids", "test_ids", "dropped_test_near_dups"] for i in split[k]]
    manifest_ids = (out / "manifest.csv").read_text().count("\n") - 1
    assert len(ids) == len(set(ids)) == manifest_ids
