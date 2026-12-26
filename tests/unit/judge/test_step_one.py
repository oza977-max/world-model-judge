"""Tests that the stated error bars are graded at step 1 only (owner decision D22; judge ADR-J2/J3/J4, §5).

In plain words: a model states a range for the next step only, so the judge grades that range at the
next step only: calibration, sharpness, the miss count, the per-trial points behind it and the hedging
flag are all taken at step 1, and every one of those entries says so (`horizon_step: 1`). Because the
step is the same for both of a world's tasks and no tolerance enters these numbers, a model's two task
entries for a region must hold the same values. These tests check that on every shape of input the
judge's other tests use (TC-JU9-04), and that a model whose 90% region really misses one time in ten,
graded at step 1 of a long rollout whose later steps are wildly off, lands green as often as the
bands were designed for (TC-JU8-02).
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.unit.judge._variants import all_variants
from wmj.judge._chi2 import rms_limit
from wmj.judge.calibration import compute_calibration
from wmj.judge.exceptions import compute_exceptions_and_trials
from wmj.judge.sharpness import compute_sharpness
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

STEP_ONE_BLOCKS = ("calibration", "sharpness", "exceptions", "trials")


def _step_one_blocks(inp: JudgeInput) -> dict:
    exceptions, trials = compute_exceptions_and_trials(inp)
    return {"calibration": compute_calibration(inp), "sharpness": compute_sharpness(inp), "exceptions": exceptions, "trials": trials}


@pytest.mark.parametrize("variant", range(len(all_variants())))
def test_tc_ju9_04_every_step_one_entry_is_at_step_one_once_per_task_and_region_and_the_tasks_agree(variant):
    kwargs = all_variants()[variant]
    inp = JudgeInput(**kwargs)
    regions = sorted({x.region_name for x in inp.region_labels})
    pairs = [(t.name, r) for t in inp.tasks for r in regions]
    for name, block in _step_one_blocks(inp).items():
        entries = block["per_task"]
        assert all(e["horizon_step"] == 1 and type(e["horizon_step"]) is int for e in entries), name
        assert [(e["task"], e["region"]) for e in entries] == pairs, name  # exactly one per (task, region), none at another step
        for region in regions:  # every task's entry for a region holds the same measured values
            same = [{k: v for k, v in e.items() if k != "task"} for e in entries if e["region"] == region]
            assert all(other == same[0] for other in same[1:]), (name, region)


def test_every_step_one_block_reads_array_index_zero_and_nothing_else():
    kwargs = all_variants()[0]
    base = JudgeInput(**kwargs)
    n, h, d = base.outcomes.shape
    rng = np.random.default_rng(3)
    later = Forecasts(
        np.concatenate([base.predictions.mean[:, :1], rng.normal(scale=50.0, size=(n, h - 1, d))], axis=1),
        np.concatenate([base.predictions.spread[:, :1], rng.uniform(1e-3, 90.0, size=(n, h - 1, d))], axis=1),
    )
    outcomes = np.concatenate([base.outcomes[:, :1], rng.normal(scale=70.0, size=(n, h - 1, d))], axis=1)
    changed = JudgeInput(**{**kwargs, "predictions": later, "outcomes": outcomes})
    assert _step_one_blocks(changed) == _step_one_blocks(base)  # every later step changed; no step-1 number moved
    nudged = base.outcomes.copy()
    nudged[:, 0, :] += 25.0
    assert _step_one_blocks(JudgeInput(**{**kwargs, "outcomes": nudged})) != _step_one_blocks(base)  # step 1 is read


def _exactly_ninety(rng, n: int = 200, h: int = 30, d: int = 4) -> JudgeInput:
    """Each trial misses its joint 90% region at step 1 with probability exactly 0.10 (a fair coin, not a Gaussian):
    a hit sits on the mean, a miss twice the region's edge away. Every later step is far off with a tiny stated size."""
    mean = np.zeros((n, h, d))
    spread = np.full((n, h, d), 1e-3)
    spread[:, 0, :] = 1.0
    outcomes = np.full((n, h, d), 40.0)
    misses = rng.random(n) < 0.10
    outcomes[:, 0, :] = np.where(misses[:, None], 2.0 * rms_limit(d, 0.9), 0.0)
    bins = (ClimatologyBin(-np.inf, np.inf, np.zeros(d), np.ones(d), 5),)
    return JudgeInput(
        world="w", dt=0.1, natural_cycle_length=None,
        predictions=Forecasts(mean, spread), outcomes=outcomes,
        persistence=Forecasts(mean, np.ones((n, h, d))), linear=Forecasts(mean, np.ones((n, h, d))),
        region_labels=tuple(RegionLabel("r", None) for _ in range(n)),
        divergence_curves=(RegionCurve("r", np.linspace(0.0, 1.0, h + 1)),),
        climatology=(RegionClimatology("r", bins),), invariant_bins=np.zeros((n, h), dtype=int),
        tasks=(TaskSpec("control", "control", 0.1, h), TaskSpec("planning", "planning", 0.5, h)),
        thresholds=Thresholds(Bands(n=n, p=0.1, green=(12, 29), amber_outer=(8, 35)), np.ones(d), 1.63, 0.5),
    )


def test_tc_ju8_02_an_exactly_ninety_percent_calibrated_model_graded_at_step_one_lands_green_at_its_false_alarm_rate():
    rng = np.random.default_rng(20261226)
    entries = [compute_exceptions_and_trials(_exactly_ninety(rng))[0]["per_task"] for _ in range(1500)]
    assert all(len(e) == 2 and {x["horizon_step"] for x in e} == {1} and e[0]["observed"] == e[1]["observed"] for e in entries)
    bands = [e[0]["band"] for e in entries]
    green = bands.count("green") / len(bands)
    # the exact binomial gives 1 - 0.0331 = 0.9669 in green for Bin(200, 0.10); 1,500 runs put 3 standard errors at 0.014
    assert abs(green - 0.9669) < 0.014, green
    assert bands.count("red") / len(bands) < 0.005  # declared bound outside amber: <= 0.1%
