"""Run the pipeline end to end, or one stage at a time.

    python scripts/run_all.py --config configs/default.yaml               # everything
    python scripts/run_all.py --config configs/default.yaml --stage embed # one stage
    python scripts/run_all.py --config configs/smoke.yaml --smoke         # CPU smoke run on fake data

Every stage writes to the artifacts folder and skips work that's already done, so a
crashed run picks up where it stopped.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hem.config import artifacts_dir, load_config  # noqa: E402
from hem.pipeline import stage_embed, stage_prepare, stage_run, stage_slices  # noqa: E402
from hem.report import build_report  # noqa: E402
from hem.resources import apply_limits, track_stage  # noqa: E402

STAGES = ["prepare", "embed", "slices", "run", "report"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", choices=STAGES + ["all"], default="all")
    ap.add_argument("--strategies", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--smoke", action="store_true", help="generate a fake dataset and use the fake embedder")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    applied = apply_limits(cfg)  # GPU cap, worker and thread caps, free-memory check
    print("== resources", json.dumps(applied), flush=True)
    record_provenance(artifacts_dir(cfg), args)
    embedder = None
    if args.smoke:
        from hem.synthetic import FakeEmbedder, make_synthetic_dataset

        colors = make_synthetic_dataset(cfg["dataset"]["root"])
        embedder = FakeEmbedder(colors)

    for stage in STAGES if args.stage == "all" else [args.stage]:
        print(f"== {stage}", flush=True)
        with track_stage(artifacts_dir(cfg), stage, applied):
            result = run_stage(stage, cfg, args, embedder)
        if stage == "embed":
            embedder = None  # CLIP isn't needed after this; free its GPU memory before training
            release_gpu()
        print(json.dumps(result, indent=1, default=str), flush=True)


def run_stage(stage, cfg, args, embedder):
    if stage == "prepare":
        result = stage_prepare(cfg)
        result.pop("class_counts", None)
        return result
    if stage == "embed":
        if embedder is None:
            from hem.embed import ClipEmbedder

            c = cfg["clip"]
            embedder = ClipEmbedder(c["model"], cfg.get("device", "cuda"), c["batch_size"], c.get("num_workers", 4),
                                    revision=c.get("revision"))
        result = stage_embed(cfg, embedder)
        result["neighbor_purity"] = {"overall": result["neighbor_purity"]["overall"]}
        return result
    if stage == "slices":
        return stage_slices(cfg)
    if stage == "run":
        return {"rounds_written": stage_run(cfg, args.strategies, args.seeds)}
    return build_report(cfg)["verdict"]


def record_provenance(out_dir, args) -> None:
    """Append what produced this invocation's outputs: commit, dirty flag, versions, command."""
    import platform
    import subprocess
    import time

    import torch

    root = Path(__file__).resolve().parents[1]

    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    rec = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "argv": sys.argv[1:] or None, "stage": args.stage,
        "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(), "platform": platform.platform(),
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(out_dir) / "provenance.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def release_gpu():
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
