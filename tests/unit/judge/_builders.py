"""Small builders for judge tests: a valid JudgeInput and a valid set of verdict blocks.

In plain words: tests need a complete, correct input and a complete, correct set of
verdict blocks to start from; each test then breaks exactly one thing and checks the
judge refuses (or accepts) it.
"""

from __future__ import annotations

import copy

import numpy as np

from wmj.judge.types import (
    Bands,
    ClimatologyBin,
    Forecasts,
    JudgeInput,
    RegionClimatology,
    RegionCurve,
    RegionLabel,
    TaskSpec,
    Thresholds,
)

N, H, D = 6, 5, 2


def forecasts(seed: int = 0, n: int = N, h: int = H, d: int = D) -> Forecasts:
    rng = np.random.default_rng(seed)
    return Forecasts(mean=rng.normal(size=(n, h, d)), spread=rng.uniform(0.1, 1.0, size=(n, h, d)))


def judge_input_kwargs() -> dict:
    rng = np.random.default_rng(7)
    bins = tuple(
        ClimatologyBin(
            invariant_lo=-np.inf if i == 0 else float(i),
            invariant_hi=np.inf if i == 3 else float(i + 1),
            mean=np.array([1.0, 2.0]) * (i + 1),
            sd=np.array([0.1, 0.2]),
            n_samples=100,
        )
        for i in range(4)
    )
    return {
        "world": "lv",
        "dt": 0.02,
        "natural_cycle_length": 3.5,
        "predictions": forecasts(1),
        "outcomes": rng.normal(size=(N, H, D)),
        "persistence": forecasts(2),
        "linear": forecasts(3),
        "region_labels": tuple(
            RegionLabel("training", None) if i < 3 else RegionLabel("out-of-range", "state") for i in range(N)
        ),
        "divergence_curves": (
            RegionCurve("training", np.linspace(0.0, 1.0, H + 1)),
            RegionCurve("out-of-range", np.linspace(0.0, 2.0, H + 1)),
        ),
        "climatology": (
            RegionClimatology("training", bins),
            RegionClimatology("out-of-range", bins),
        ),
        "invariant_bins": rng.integers(0, 4, size=(N, H)),
        "tasks": (
            TaskSpec("lv-control", "control", 0.1, 3),
            TaskSpec("lv-planning", "planning", 0.3, 5),
        ),
        "thresholds": Thresholds(
            bands=Bands(n=3, p=0.1, green=(1, 1), amber_outer=(0, 2)),  # n matches the 3 trials per region
            sharpness_hedge_threshold=np.array([4.0, 2.5]),
            agreement_threshold=1.0,
            activity_threshold=0.5,  # the movement check's mark (ADR-J5): a forecast must move at least half as much as the truth
        ),
    }


def make_input(**overrides) -> JudgeInput:
    kwargs = judge_input_kwargs()
    kwargs.update(overrides)
    return JudgeInput(**kwargs)


GOOD_BANDS = {"green": [12, 29], "amber": [[8, 11], [30, 35]], "red": "outside"}


def band_for(observed: int) -> str:
    """The band name ADR-J4 gives a count against the pinned green [12, 29] and amber [8, 11] / [30, 35]."""
    if 12 <= observed <= 29:
        return "green"
    return "amber" if 8 <= observed <= 35 else "red"


def good_blocks() -> dict:
    """Eight valid metric blocks (everything the judge computes except the two constant groups).

    Two tasks in one region ("training"); every group covers both, as the spec requires. The four step-1
    blocks (calibration, sharpness, exceptions, trials) carry `horizon_step: 1` (judge §5, design-review-011).
    """
    keys = [("lv-control", "training"), ("lv-planning", "training")]
    flags = {"lv-control": [True, False, True, False], "lv-planning": [False, False, True, False]}
    # each trial's miss against the one fixed line 0.2: a miss is a distance above the line, so the flags above are
    # exactly `outcome_distance > band_hi` (judge §5); a distance of exactly 0.2 is on the line, inside, not a miss
    distances = {"lv-control": [0.3, 0.2, 0.4, 0.1], "lv-planning": [0.1, 0.2, 0.3, 0.15]}
    return {
        "skill": {"per_task_region": [
            {"task": t, "region": r, "vs_persistence": 0.4, "vs_linear": 0.3, "crps": 0.03} for t, r in keys]},
        "error_vs_horizon": {"dt": 0.02, "per_region": [{  # the error curve the two trust horizons below are read from
            "region": "training", "steps": list(range(120)), "median_error": [0.0] + [0.05] * 118 + [0.2],
            "divergence_reference": [0.0] + [0.4] * 119}]},
        "calibration": {"per_task": [{
            "task": t, "region": r, "levels": [0.5, 0.8, 0.9, 0.95], "coverage": [0.5, 0.8, 0.9, 0.94],
            "n_trials": 4, "per_dimension": [[0.5, 0.5], [0.8, 0.8], [0.9, 0.9], [0.95, 0.94]],
            "horizon_step": 1} for t, r in keys]},
        "sharpness": {"per_task": [{"task": t, "region": r, "horizon_step": 1, "mean_width_90": 0.18} for t, r in keys]},
        "exceptions": {"per_task": [
            {"task": t, "region": r, "horizon_step": 1, "n_trials": 4, "expected": 0.4,
             "observed": sum(flags[t]), "band": band_for(sum(flags[t])), "low_side_sharpness_flag": False,
             "bands": dict(GOOD_BANDS)} for t, r in keys]},
        "trials": {"per_task": [
            {"task": t, "region": r, "horizon_step": 1, "distance_unit": "rms-normalised",
             "outcome_distance": list(distances[t]), "band_lo": [0.0] * 4, "band_hi": [0.2] * 4,
             "is_exception": flags[t]} for t, r in keys]},
        "climatology": {"per_task": [
            {"task": "lv-control", "region": "training", "switch_step": None,
             "agreement_mean_abs_z": None, "agreement_activity": None, "agrees": None},
            {"task": "lv-planning", "region": "training", "switch_step": 50,
             "agreement_mean_abs_z": 0.6, "agreement_activity": 0.98, "agrees": True}]},
        "trust_horizons": {"per_task": [
            {"task": "lv-control", "region": "training", "tolerance": 0.1, "steps": 118, "world_time": 2.36,
             "natural_units": "0.34 cycles", "capped": False},
            {"task": "lv-planning", "region": "training", "tolerance": 0.3, "steps": 50, "world_time": 1.0,
             "natural_units": None, "capped": True}]},
    }


def fit_error_curves(blocks: dict, *, strict: bool = True) -> dict:
    """Make each region's `median_error` tell the same story as its trust horizons, as the verdict door requires.

    In plain words: a trust horizon of N steps says the typical error stayed within the task's tolerance at every
    step up to N and, unless it is `capped`, left it at step N + 1 (judge ADR-J5). A test that changes a horizon's
    steps calls this so the curve beside it says the same; each value that already agrees is kept, the curve is
    lengthened (with the last value repeated) if an uncapped horizon needs a step past its end, and a test that
    asks for two horizons no single curve can satisfy gets an AssertionError rather than a silently wrong curve.
    With `strict=False` such a step is left as it is instead: for tests of code that never passes through the verdict
    door (the comparison table), and harmless otherwise, because the door itself then refuses the verdict loudly.
    Changes `blocks` in place and returns it."""
    for curve in blocks["error_vs_horizon"]["per_region"]:
        entries = [e for e in blocks["trust_horizons"]["per_task"] if e["region"] == curve["region"]]
        last = max([e["steps"] + (0 if e["capped"] else 1) for e in entries] + [curve["steps"][-1]])
        assert curve["steps"] == list(range(len(curve["steps"]))), "fit_error_curves needs a curve over steps 0, 1, 2, ..."
        for field in ("median_error", "divergence_reference"):
            curve[field] = list(curve[field]) + [curve[field][-1]] * (last + 1 - len(curve[field]))
        curve["steps"] = list(range(last + 1))
        values = curve["median_error"]
        for s in range(1, last + 1):
            upper = min((e["tolerance"] for e in entries if s <= e["steps"]), default=None)
            lower = max((e["tolerance"] for e in entries if not e["capped"] and s == e["steps"] + 1), default=None)
            if upper is not None and lower is not None and not lower < upper:
                assert not strict, f"no error curve fits these horizons at step {s}"
                continue
            if upper is not None and values[s] > upper:
                values[s] = upper  # exactly on the tolerance is within it (closed)
            if lower is not None and values[s] <= lower:
                values[s] = 2.0 * lower if upper is None or 2.0 * lower <= upper else (lower + upper) / 2.0
    return blocks


def blocks_copy() -> dict:
    return copy.deepcopy(good_blocks())


def reduce_to_quantities(kwargs: dict, d: int) -> dict:
    """The same input keeping only the first `d` quantities (arrays, climatology bins and hedge threshold all cut to match)."""
    out = dict(kwargs)
    for key in ("predictions", "persistence", "linear"):
        f = kwargs[key]
        out[key] = Forecasts(f.mean[..., :d], f.spread[..., :d])
    out["outcomes"] = kwargs["outcomes"][..., :d]
    out["climatology"] = tuple(
        RegionClimatology(
            t.region_name,
            tuple(ClimatologyBin(b.invariant_lo, b.invariant_hi, b.mean[:d], b.sd[:d], b.n_samples) for b in t.bins),
        )
        for t in kwargs["climatology"]
    )
    th = kwargs["thresholds"]
    out["thresholds"] = Thresholds(th.bands, th.sharpness_hedge_threshold[:d], th.agreement_threshold, th.activity_threshold)
    return out
