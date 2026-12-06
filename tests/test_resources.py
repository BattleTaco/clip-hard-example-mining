import json

import pytest

from hem import resources
from hem.resources import apply_limits, cap_workers, track_stage


def test_cap_workers_only_lowers():
    cfg = {"resources": {"max_workers": 6}, "clip": {"num_workers": 8}, "classifier": {"num_workers": 2}}
    cap_workers(cfg)
    assert cfg["clip"]["num_workers"] == 6
    assert cfg["classifier"]["num_workers"] == 2


def test_no_resources_section_changes_nothing():
    cfg = {"device": "cpu", "clip": {"num_workers": 8}}
    apply_limits(cfg)
    assert cfg["clip"]["num_workers"] == 8


def test_stops_when_gpu_is_busy(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(resources, "free_vram_gb", lambda device_index=0: (4.0, 32.0))
    cfg = {"device": "cuda", "resources": {"min_free_vram_gb": 10}}
    with pytest.raises(RuntimeError, match="Only 4.0 GB"):
        apply_limits(cfg)


def test_track_stage_logs(tmp_path):
    with track_stage(tmp_path, "prepare", {"max_workers": 6}):
        pass
    rec = json.loads((tmp_path / "resources.jsonl").read_text().splitlines()[0])
    assert rec["stage"] == "prepare" and rec["max_workers"] == 6 and "minutes" in rec
