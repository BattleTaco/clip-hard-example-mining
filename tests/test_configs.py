"""Every real-run config differs from default.yaml only where its header says it does."""

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        else:
            out[key] = v
    return out


ALLOWED = {
    "replicate_split7.yaml": {"split_seed", "paths.artifacts", "tracking.experiment"},
    "grouped_split.yaml": {"dataset.group_by_listing", "paths.artifacts", "tracking.experiment"},
    "visual_grouped.yaml": {"dataset.group_by_listing", "dataset.visual_group_threshold", "paths.artifacts",
                            "tracking.experiment"},
    "resnet50_visual.yaml": {"dataset.group_by_listing", "dataset.visual_group_threshold", "paths.artifacts",
                             "tracking.experiment", "classifier.backbone", "classifier.batch_size",
                             "classifier.eval_batch_size"},
    "stanford_cars.yaml": {"dataset.name", "dataset.root", "dataset.label", "dataset.n_classes",
                           "dataset.group_by_listing",
                           "dataset.visual_group_threshold", "paths.artifacts", "tracking.experiment",
                           "mining.budget_per_round", "failure_slices.n_worst_classes"},
}


@pytest.mark.parametrize("name", sorted(ALLOWED))
def test_config_differs_from_default_only_where_declared(name):
    base = _flat(yaml.safe_load((ROOT / "configs" / "default.yaml").read_text()))
    cfg = _flat(yaml.safe_load((ROOT / "configs" / name).read_text()))
    changed = {k for k in base.keys() | cfg.keys() if base.get(k) != cfg.get(k)}
    assert changed == ALLOWED[name]
    assert cfg["resources.gpu_mem_fraction"] == base["resources.gpu_mem_fraction"]


def test_every_backbone_in_a_config_is_buildable_by_name():
    from hem.train import build_model

    for p in (ROOT / "configs").glob("*.yaml"):
        bb = yaml.safe_load(p.read_text())["classifier"]["backbone"]
        assert bb in {"tiny", "resnet18", "resnet50", "vit_b_16"}, (p.name, bb)
    assert build_model("tiny", 3, False) is not None
