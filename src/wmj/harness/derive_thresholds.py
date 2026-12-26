"""wmj.harness.derive_thresholds — JU-11's bands, derived not chosen by eye.

In plain words: the judge counts how often a model's 90% interval misses the
truth, and compares that count to a band. A model that banking would call
"green" is inside the band you'd expect from chance alone; "amber" is the
warning zone; "red" is a real miss. The point of JU-11 (and of SR 11-7 /
SS1/23 in public banking practice) is that those bands are **derived from a
declared test and sample size and fixed in advance**, not picked after
seeing results. This module computes them once, from the exact binomial CDF
for Bin(200, 0.10), and writes them to `prereg/thresholds.json` — the file
the judge reads (as data; the judge never reads files, JU-12).

The derivation (judge ADR-J4): a two-sided exact binomial test against
p = 0.10 at n = 200 (expected 20 exceptions). Each band is the widest
central acceptance region whose **each tail** is at most α/2:
  - green: α = 5%  → tails ≤ 2.5%  → [12, 29]  (outside-prob 3.31% ≤ 5%)
  - amber: α = 0.1% → tails ≤ 0.05% → [8, 35]  (outside-prob 0.087% ≤ 0.1%)
red is anything beyond the amber region. These integers are *computed* from
the CDF, not hardcoded; the tests assert they equal the spec's pinned values.

It also writes three per-world numbers, each fixed before any model is judged:
  - the hedge threshold (how wide a one-step 90% range may be before a model
    that is not missing often is flagged as hedging), derived from the world's
    own training trajectories — see `sharpness_hedge_threshold`;
  - the climatology-agreement mark (D21, `AGREEMENT_THRESHOLD`);
  - the movement mark (D21's movement check, `ACTIVITY_THRESHOLD`).

This is a build-time script (run once, committed, never re-run after judging
begins — JU-11). It lives in the harness, not the judge, because it reads the
pre-registered recipe, builds the training data and writes a file — none of
which the pure judge may do (JU-12).
"""

from __future__ import annotations

from functools import lru_cache
from itertools import accumulate
from math import comb
from pathlib import Path

import numpy as np

from wmj.harness.prereg import parse_run_seed
from wmj.harness.serialize import canonical_serialize
from wmj.harness.training import build_training_data, parse_training_recipe
from wmj.judge._normal import Z_90  # the judge's own 90% multiplier: the threshold is compared with its widths
from wmj.models.base import SeedSource
from wmj.worlds import lv, pendulum

RECIPE = Path(__file__).resolve().parents[3] / "prereg" / "recipe.md"  # the run seed and the training counts

# Climatology agreement holds when the mean standardised deviation |z| is at or below this mark.
# The spec's 1.0 was set by reasoning; measured, the true world itself scores up to 1.48 in the one
# place the test runs, so owner decision D21 (2026-10-22) set each world's mark from a perfect model's
# own scores: 1.10 x the largest of 100 (20 tables x 5 trial sets), rounded up
# (build/measurements/d21-pass-mark.md, recipe committed before measuring). Predator-prey has no
# switch step anywhere, so its test never runs and its 1.0 is inert. The same measurement found the
# test cannot tell a frozen forecast or a 10% energy error from the truth (disclosed in JU-10).
AGREEMENT_THRESHOLD = {"lv": 1.0, "pendulum": 1.63}

# The movement check (owner decision D21, judge ADR-J5): a forecast past the switch step agrees with the world
# only if it also keeps moving, its activity (forecast step-to-step movement / the truth's, median over trials)
# at or above this mark. Measured from the true world before any model was judged, by a recipe committed before
# measuring (19e1f74, build/measurements/d21-activity-mark.md): 0.90 x the smallest of 100 honest scores
# (perfect dynamics from a start 1e-6 away, 0.9988), rounded down. Predator-prey has no switch step anywhere,
# so its test never runs and its 1.0 is inert. The same measurement found a frozen forecast scores 0 (fails)
# and one with 10% too much energy scores 1.01-1.02 (passes; disclosed in JU-10).
ACTIVITY_THRESHOLD = {"lv": 1.0, "pendulum": 0.89}

# The pinned evaluation test (judge ADR-J4): exact two-sided binomial at these.
_N = 200
_P = 0.10
_GREEN_ALPHA = 0.05    # green band: each tail <= alpha/2 = 2.5%
_AMBER_ALPHA = 0.001   # amber outer: each tail <= alpha/2 = 0.05%

# The two worlds are a fixed set the harness names directly (cross-cutting
# ADR-003's disclosed asymmetry: there is no all_worlds() registry).
_WORLDS = {"lv": lv.WORLD, "pendulum": pendulum.WORLD}


def _binomial_cdf(n: int, p: float) -> list[float]:
    pmf = [comb(n, k) * p**k * (1.0 - p) ** (n - k) for k in range(n + 1)]
    return list(accumulate(pmf))


def _tail_bounded_region(cdf: list[float], n: int, tail: float) -> tuple[int, int]:
    """Widest central [lo, hi] whose each tail probability is <= `tail`.

    `lo` = largest k with P(X < k) <= tail; `hi` = smallest k with
    P(X > k) <= tail. (Not equal-tailed-by-nearest: this is the acceptance
    region whose *each* tail is bounded, which is what reproduces the spec's
    [12, 29] / [8, 35] — an equal-tailed-rounding rule gives [13, 28].)
    """

    def below(k: int) -> float:  # P(X < k) = P(X <= k-1)
        return cdf[k - 1] if k > 0 else 0.0

    def above(k: int) -> float:  # P(X > k)
        return 1.0 - cdf[k]

    lo = max(k for k in range(n + 1) if below(k) <= tail)
    hi = min(k for k in range(n + 1) if above(k) <= tail)
    return lo, hi


def binomial_bands(n: int = _N, p: float = _P) -> dict:
    """The green/amber integer boundaries and their realised outside-probs."""
    cdf = _binomial_cdf(n, p)
    g_lo, g_hi = _tail_bounded_region(cdf, n, _GREEN_ALPHA / 2.0)
    a_lo, a_hi = _tail_bounded_region(cdf, n, _AMBER_ALPHA / 2.0)

    def outside(lo: int, hi: int) -> float:
        below_lo = cdf[lo - 1] if lo > 0 else 0.0
        above_hi = 1.0 - cdf[hi]
        return below_lo + above_hi

    return {
        "n": n,
        "p": p,
        "expected_exceptions": round(n * p),
        "green": [g_lo, g_hi],
        "amber_outer": [a_lo, a_hi],
        "green_outside_prob": outside(g_lo, g_hi),
        "amber_outside_prob": outside(a_lo, a_hi),
    }


def sharpness_hedge_threshold(states: np.ndarray) -> np.ndarray:
    """Per-quantity 90%-range width above which a model is flagged as possibly hedging, in state units.

    In plain words: the judge grades a model's stated range one step ahead (owner decision D22). This width is
    2 x 1.6449 x the typical one-step change over the world's training data: the 90% range a "nothing changes"
    forecast would need to be honest one step ahead on the states the models learned from. A model stating a
    wider range than that claims to know less about the next step than doing nothing would on that data, so if
    it also misses rarely (a count at or below the top of green), the judge flags it as possibly padding its
    ranges (JU-5, judge ADR-J4).

    It is not the do-nothing range at the home test starts. Measured on the truth alone at the run seed (mean
    over quantities of the width divided by the quantity's scale): for the pendulum this threshold is 0.00588,
    while the do-nothing range at step 1 of the graded home-region evaluation trials is 0.00227, so it sits at
    about 2.6x that range (per quantity, threshold / scale 0.0017, 0.0024, 0.0141, 0.0054 against home trials
    0.0006, 0.0006, 0.0035, 0.0044). The reason: most pendulum training states lie outside the home box, and
    the training trajectories move faster there than the home test starts do. For predator-prey the two agree
    (0.0211 against 0.0206, about 1x).

    The rule (owner decision 2026-12-26, P6-C02c; backlog A49, "the hedge flag is re-derived for step 1"):
    `2 x 1.6449 x RMS of the one-step change of quantity q`, over every step of every trajectory in `states`
    (`[trajectories, steps + 1, quantities]`). The harness passes the world's training trajectories exactly as
    the models' training data is built (`training_hedge_threshold`). No model is involved.

    Why it changed: the first rule was one scale-width (the state's characteristic size). At step 1 the flag
    could then fire only for ranges 5-500 times wider than an honest do-nothing range, so it was inert."""
    states = np.asarray(states, dtype=float)
    if states.ndim != 3 or states.shape[0] < 1 or states.shape[1] < 2 or states.shape[2] < 1:
        raise ValueError(
            f"the hedge threshold needs trajectories [n, steps + 1, quantities] with at least one step, got {states.shape}"
        )
    change = np.diff(states, axis=1).reshape(-1, states.shape[2])
    width = 2.0 * Z_90 * np.sqrt(np.mean(change**2, axis=0))
    if not (np.all(np.isfinite(width)) and np.all(width > 0.0)):
        raise ValueError(f"the hedge threshold must be a positive finite width for every quantity, got {width.tolist()}")
    return width


@lru_cache(maxsize=None)
def _training_hedge_threshold(world_name: str) -> tuple[float, ...]:
    """The hedge threshold of one world, from its training trajectories at the pre-registered run seed (cached:
    building the pendulum's 2,000 trajectories of 5,000 steps takes seconds, and the answer never changes)."""
    text = RECIPE.read_text(encoding="utf-8")
    data = build_training_data(
        world_name, _WORLDS[world_name], SeedSource(parse_run_seed(text), None), parse_training_recipe(text, str(RECIPE))
    )
    return tuple(sharpness_hedge_threshold(data.states).tolist())


def training_hedge_threshold(world_name: str) -> list[float]:
    """`sharpness_hedge_threshold` of the world's training trajectories, built exactly as the run builds the
    models' training data (`build_training_data`, the recipe's run seed and counts, the world's full horizon).
    A fresh list each call."""
    return list(_training_hedge_threshold(world_name))


def build_thresholds() -> dict:
    """The full, judge-readable thresholds object for `prereg/thresholds.json`."""
    return {
        "bands": binomial_bands(),
        "sharpness_hedge_threshold": {name: training_hedge_threshold(name) for name in _WORLDS},
        "agreement_threshold": dict(AGREEMENT_THRESHOLD),  # a copy: a caller editing it must not change the constant
        "activity_threshold": dict(ACTIVITY_THRESHOLD),
    }


def write_thresholds(path: str | Path) -> None:
    """Write `prereg/thresholds.json` byte-reproducibly (NF-1) via the
    canonical serializer (sorted keys, `allow_nan=False`)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(path.name + ".tmp")  # write beside, then swap in: a crash never truncates the file
    scratch.write_bytes(canonical_serialize(build_thresholds()))
    scratch.replace(path)


if __name__ == "__main__":  # run once at pre-registration, then commit
    out = Path(__file__).resolve().parents[3] / "prereg" / "thresholds.json"
    write_thresholds(out)
    print(f"wrote {out}")
