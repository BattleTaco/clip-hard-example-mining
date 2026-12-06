"""Run every strategy for every seed and write one results table.

Usage (once implemented):
    python scripts/run_all.py --config configs/default.yaml
"""

import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    raise NotImplementedError("Wire up data -> embed -> slices -> strategies -> evaluate")


if __name__ == "__main__":
    main()
