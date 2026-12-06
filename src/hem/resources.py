"""Keep this run from crowding out other work on the same machine.

The 5090 is shared with other research, so every stage calls apply_limits() first:
- caps this process's GPU memory (anything past the cap is an out-of-memory error here,
  not a slowdown for the other job)
- caps data loader workers and CPU threads
- lowers CPU priority
- checks there is enough free GPU memory before starting, and stops with a clear
  message if there isn't

None of these change results except max_workers: augmentation randomness is seeded per
worker, so set it once before the real run and leave it. Batch sizes are deliberately
not touched here, since changing them changes training.

Peak GPU memory per stage is appended to resources.jsonl so the pilot tells you what
the real run will need.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

GB = 1024**3


def cap_workers(cfg: dict) -> None:
    """Clamp every num_workers in the config to resources.max_workers, in place."""
    limit = cfg.get("resources", {}).get("max_workers")
    if limit is None:
        return
    for section in ("clip", "classifier"):
        if section in cfg and "num_workers" in cfg[section]:
            cfg[section]["num_workers"] = min(int(cfg[section]["num_workers"]), int(limit))


def free_vram_gb(device_index: int = 0) -> tuple[float, float] | None:
    """(free, total) GPU memory in GB, or None without CUDA."""
    import torch

    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info(device_index)
    return free / GB, total / GB


def apply_limits(cfg: dict) -> dict:
    """Apply the resources section. Returns what was applied, for logging."""
    import torch

    r = cfg.get("resources", {})
    applied: dict = {}
    cap_workers(cfg)
    applied["max_workers"] = r.get("max_workers")

    if r.get("cpu_threads"):
        torch.set_num_threads(int(r["cpu_threads"]))
        applied["cpu_threads"] = int(r["cpu_threads"])

    if r.get("nice"):
        if hasattr(os, "nice"):
            try:
                os.nice(int(r["nice"]))
                applied["nice"] = int(r["nice"])
            except OSError:
                pass
        else:  # Windows: no os.nice, so drop to below-normal priority if psutil is there
            try:
                import psutil

                psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
                applied["priority"] = "below_normal"
            except (ImportError, AttributeError, OSError):
                pass

    if cfg.get("device", "cuda") == "cuda" and torch.cuda.is_available():
        free, total = free_vram_gb()
        applied.update(free_vram_gb_at_start=round(free, 1), total_vram_gb=round(total, 1))
        need = float(r.get("min_free_vram_gb", 0))
        if free < need:
            raise RuntimeError(
                f"Only {free:.1f} GB of GPU memory is free and this run needs {need:.1f} GB "
                f"(resources.min_free_vram_gb). Something else is using the GPU; check nvidia-smi. "
                f"Wait for it to finish, or lower gpu_mem_fraction and min_free_vram_gb if the "
                f"pilot showed the run fits in less."
            )
        frac = r.get("gpu_mem_fraction")
        if frac:
            torch.cuda.set_per_process_memory_fraction(float(frac))
            applied["gpu_cap_gb"] = round(float(frac) * total, 1)
    return applied


@contextmanager
def track_stage(out_dir: str | Path, stage: str, applied: dict):
    """Log wall time and peak GPU memory for one stage to resources.jsonl."""
    import torch

    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        yield
    finally:
        rec = {"stage": stage, "minutes": round((time.time() - t0) / 60, 2), **applied}
        if cuda:
            rec["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / GB, 2)
            # Allocated counts live tensors only. Reserved adds the allocator's cache, which is
            # what other processes actually lose; the CUDA context (~0.5-1 GB) is on top of both.
            rec["peak_gpu_reserved_gb"] = round(torch.cuda.max_memory_reserved() / GB, 2)
        with open(Path(out_dir) / "resources.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
