"""wmj.judge.regions — small shared helpers: which trials belong to which region, and the overflow refusal.

In plain words: every block of the verdict works region by region, so the question "which trials
are in this region, and which divergence curve is theirs?" is answered in exactly one place. The
same place holds the refusal used whenever arithmetic overflows: a number that has become
infinity must never be compared as if it were a real size (at absurd magnitudes `inf <= inf`
would call a miss "covered"), and the mean and median that never overflow on the way to a
representable answer.
"""

from __future__ import annotations

import numpy as np

from wmj.judge.errors import JudgeInputError
from wmj.judge.types import JudgeInput


def require_finite(array: np.ndarray, what: str) -> np.ndarray:
    """Refuse an array holding infinity or not-a-number (an overflow), instead of counting with it.

    At absurd magnitudes `inf <= inf` is true, which would report a miss of 3e308 as covered."""
    if not np.all(np.isfinite(array)):
        raise JudgeInputError(f"{what} overflowed (a gap or width too large to represent); the judge refuses rather than count with it")
    return array


def finite_mean(values: np.ndarray, what: str) -> np.ndarray:
    """Mean over the last axis of non-negative finite values, never overflowing on the way.

    The plain mean is used wherever it holds (so an exact tie stays exact); only a row whose sum is too large
    to hold falls back to its largest value times the mean of the values divided by it."""
    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.mean(values, axis=-1)
        bad = ~np.isfinite(mean)
        if np.any(bad):
            rows = values[bad]
            largest = np.max(rows, axis=-1, keepdims=True)
            mean[bad] = largest[..., 0] * np.mean(rows / largest, axis=-1)
    return require_finite(mean, what)


def finite_median(values: np.ndarray, what: str) -> np.ndarray:
    """Median over the first axis of finite values; two huge middle values are halved before they are added."""
    with np.errstate(over="ignore", invalid="ignore"):
        median = np.median(values, axis=0)
        if not np.all(np.isfinite(median)):
            ordered = np.sort(values, axis=0)
            half = values.shape[0] // 2
            median = ordered[half] if values.shape[0] % 2 else ordered[half - 1] / 2.0 + ordered[half] / 2.0
    return require_finite(median, what)


def region_rows(inp: JudgeInput) -> dict[str, np.ndarray]:
    """For each region present, the indices of its trials (regions in sorted-name order)."""
    names = np.array([label.region_name for label in inp.region_labels], dtype=object)  # not fixed-width text: NumPy would strip trailing NULs
    return {region: np.flatnonzero(names == region) for region in sorted(set(names.tolist()))}


def region_curve(inp: JudgeInput, region: str) -> np.ndarray:
    """The world's divergence curve (indexed from step 0) for one region."""
    return next(c.curve for c in inp.divergence_curves if c.region_name == region)
