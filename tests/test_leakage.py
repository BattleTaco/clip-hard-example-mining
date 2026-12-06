"""Tests for the things that fail silently. Write these before the pipeline.

- Pool labels are never read outside reveal_labels.
- Seed, pool, val, and test ids are disjoint.
- No near-duplicate (CLIP cosine above threshold) between pool and test.
- Every strategy returns exactly `budget` unique ids not already labeled.
- Same seed, same split.
"""
import pytest


@pytest.mark.skip(reason="TODO: implement once data.py exists")
def test_splits_are_disjoint():
    ...


@pytest.mark.skip(reason="TODO: implement once mine.py and samplers.py exist")
def test_every_strategy_respects_budget():
    ...
