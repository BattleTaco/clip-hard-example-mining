"""Check whether the machine has room for this run right now, alongside whatever else is running.

    python scripts/check_capacity.py --config configs/default.yaml

Reads free GPU memory, RAM, CPU load and disk, compares them with the config's
resources section and the dataset size, and prints what fits. Run it before each
stage while other research is using the GPU. Uses nvidia-smi for the per-process
view, so it works even when torch isn't installed yet.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

GB = 1024**3


def gpu_info() -> tuple[float, float, list[str]] | None:
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
        free, total = (float(x) / 1024 for x in q.split(","))
        procs = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().splitlines()
        return free, total, [p for p in procs if p.strip()]
    except (FileNotFoundError, subprocess.CalledProcessError, IndexError, ValueError):
        return None


def ram_gb() -> tuple[float, float] | None:
    try:
        import psutil

        vm = psutil.virtual_memory()
        return vm.available / GB, vm.total / GB
    except ImportError:
        pass
    try:
        info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        kb = lambda k: float(info[k].split()[0]) * 1024  # noqa: E731
        return kb("MemAvailable") / GB, kb("MemTotal") / GB
    except (OSError, KeyError):
        return None


def folder_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / GB


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    r = cfg.get("resources", {})
    ok = True

    def line(status: str, msg: str):
        print(f"[{status:>4}] {msg}")

    g = gpu_info()
    if g is None:
        line("WARN", "nvidia-smi not found; can't check the GPU")
    else:
        free, total, procs = g
        need = float(r.get("min_free_vram_gb", 0))
        cap = float(r.get("gpu_mem_fraction") or 1.0) * total
        status = "OK" if free >= need else "FAIL"
        ok &= status == "OK"
        line(status, f"GPU: {free:.1f} of {total:.1f} GB free; this run needs {need:.1f} GB free and is capped at {cap:.1f} GB")
        if cap > free:
            line("WARN", f"the cap ({cap:.1f} GB) is more than what's free now; if the other job grows, one of you OOMs")
        for p in procs:
            line("", f"  in use: {p}")

    ram = ram_gb()
    workers = int(r.get("max_workers") or cfg.get("classifier", {}).get("num_workers", 4))
    if ram:
        avail, total = ram
        need = 4 + 1.5 * workers  # rough estimate: main process plus each data loader worker; the pilot gives the real number
        status = "OK" if avail >= need else "WARN"
        line(status, f"RAM: {avail:.1f} of {total:.1f} GB available; about {need:.0f} GB needed with {workers} workers")

    cores = os.cpu_count() or 1
    if hasattr(os, "getloadavg"):
        load = os.getloadavg()[0]
        spare = cores - load
        status = "OK" if spare >= workers + 2 else "WARN"
        line(status, f"CPU: load {load:.1f} on {cores} threads; this run wants {workers} workers plus the main process")

    root = Path(cfg["dataset"]["root"])
    data = folder_gb(root)
    disk = shutil.disk_usage(root if root.exists() else Path.cwd()).free / GB
    need_disk = 2  # embeddings, predictions and MLflow logs
    status = "OK" if disk >= need_disk else "FAIL"
    ok &= status == "OK"
    if data:
        line(status, f"Disk: {disk:.0f} GB free; dataset present ({data:.1f} GB); about {need_disk} GB more needed for outputs")
    else:
        line("WARN", f"Disk: {disk:.0f} GB free; dataset not downloaded yet. Leave room for the zip and the unzipped "
                     f"copy (twice the zip size) plus {need_disk} GB for outputs")

    print("\nReady to run." if ok else "\nNot enough room right now; see FAIL lines.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
