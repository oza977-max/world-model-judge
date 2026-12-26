"""wmj.judge.climatology — where a task stops being predictable (the "switch step"), ADR-J5.

In plain words: every task has a tolerance, and the world has a curve showing how fast two
slightly different histories drift apart. The *switch step* is the first step at which that
drift exceeds the task's tolerance — before it, a model can be graded on getting the actual
path right; after it, only on getting the statistics right (nobody can promise an exact
path in a chaotic world). The trust horizon is never counted past it. If the drift never
exceeds the tolerance within the task's horizon there is no switch step, and the task is graded
on its whole horizon. (The stated error bars are graded at step 1 whatever the switch step, owner
decision D22.)

Past the switch step the judge asks a different question: does the model's predicted state look
like the world's long-run behaviour *for the same amount of the conserved quantity* (energy)? The
world's reference table says, for each range of that quantity (a "bin"), the typical state and its
spread. At every step from the switch to the task's horizon, for every trial, the bin is the one
*measured* from the true trajectory at that step (not frozen at the start), and the model's
predicted mean is compared with that bin's typical state in units of its spread. The average
absolute gap, over trials, steps and quantities, is the agreement score.

A forecast that simply stops moving can sit close to the world's typical states and pass that
question, so a second number joins it, the movement check (owner decision D21). For each trial,
over the window from the switch step (or step 2, if the switch is at step 1) to the task's horizon,
the forecast's mean step-to-step movement is divided by the truth's, both measured with the judge's
one distance yardstick: about 1 for a forecast that still moves like the world, 0 for one that has
frozen. The median over the region's trials is `agreement_activity`. The model "agrees" only when the
agreement score is at or below its pre-registered mark AND its activity is at or above its own mark.
The judge refuses, rather than invents a number, when the window holds no step-to-step movement at
all, or when a trial's true path does not move over the window (its activity would divide by zero).
"""

from __future__ import annotations

import math

import numpy as np

from wmj.judge.distance import rms_distance
from wmj.judge.errors import JudgeInputError
from wmj.judge.regions import finite_mean, finite_median, region_curve, region_rows, require_finite
from wmj.judge.types import JudgeInput


def switch_step(curve: np.ndarray, tolerance: float, horizon: int) -> int | None:
    """First step `s` in `1..horizon` where `curve[s] > tolerance`, else `None`.

    `curve` is the world's divergence curve for one region, indexed from step 0 (length `H + 1`).
    A distance exactly equal to the tolerance does not exceed it (the band edge is closed,
    worlds spec §4.1). Step 0 is never a switch step: no forecast is made at step 0.
    """
    if horizon < 1 or curve.shape[0] < horizon + 1:
        raise ValueError(f"the curve ({curve.shape[0]} points) does not reach the horizon {horizon}")
    over = np.flatnonzero(curve[1 : horizon + 1] > tolerance)
    return int(over[0]) + 1 if over.size else None


def evaluation_step(switch: int | None, horizon: int) -> int:
    """The last step a task's exact path is graded on (the trust horizon's cap): its switch step, or its last step if it has none."""
    return horizon if switch is None else switch


def movement_activity(inp: JudgeInput, task, region: str, rows: np.ndarray, switch: int) -> float:
    """The movement check for one task and region: the median over trials of forecast movement ÷ true movement.

    Movement at step s (s >= 2) is the distance between steps s - 1 and s; the window is max(switch, 2)..horizon."""
    start, end = max(switch, 2), task.horizon
    if start > end:
        raise JudgeInputError(
            f"task {task.name!r} in region {region!r}: a switch at step {switch} and a horizon of {end} leave no movement "
            "step to measure (a movement needs the step before it, so the window must reach step 2); the judge refuses "
            "rather than invent an activity (ADR-J5)"
        )
    now, before = slice(start - 1, end), slice(start - 2, end - 1)  # steps start..end, and the step before each
    forecast = finite_mean(rms_distance(inp.predictions.mean[rows, now], inp.predictions.mean[rows, before]),
                           "the forecast's mean movement")
    true_moves = rms_distance(inp.outcomes[rows, now], inp.outcomes[rows, before])  # [trials, window steps]
    still = np.flatnonzero(np.all(true_moves == 0.0, axis=1))  # every movement exactly zero (a mean could underflow to 0)
    if still.size:
        raise JudgeInputError(
            f"the true path of trial {int(rows[still[0]])} (region {region!r}) does not move over the window "
            f"{start}..{end} of task {task.name!r}: its activity would divide by zero, and the judge refuses rather "
            "than invent one (ADR-J5)"
        )
    truth = finite_mean(true_moves, "the true path's mean movement")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        activity = require_finite(forecast / truth, "a forecast's movement over the truth's")
    return float(finite_median(activity, "the median activity"))


def compute_climatology(inp: JudgeInput) -> dict:
    """The verdict's `climatology` block: switch step and agreement with the conditioned climatology."""
    if type(inp) is not JudgeInput:
        raise JudgeInputError(f"compute_climatology needs a JudgeInput, got {type(inp).__name__}")
    tables = {t.region_name: t for t in inp.climatology}
    entries = []
    for task in inp.tasks:
        for region, rows in region_rows(inp).items():
            switch = switch_step(region_curve(inp, region), task.tolerance, task.horizon)
            entry = {"task": task.name, "region": region, "switch_step": switch, "agreement_mean_abs_z": None,
                     "agreement_activity": None, "agrees": None}
            if switch is not None:
                bins = tables[region].bins
                bin_mean = np.stack([b.mean for b in bins])  # [bins, d]
                bin_sd = np.stack([b.sd for b in bins])
                window = slice(switch - 1, task.horizon)  # steps switch..horizon (array index s - 1)
                chosen = inp.invariant_bins[rows, window]  # [trials, steps] the bin measured at each trial and step
                with np.errstate(over="ignore", invalid="ignore"):
                    gap = np.abs(inp.predictions.mean[rows, window, :] - bin_mean[chosen])
                    z = require_finite(gap / bin_sd[chosen], "a standardised gap from the climatology")
                    score = float(np.mean(z))  # the plain mean keeps an exact tie at the threshold exact
                    if not math.isfinite(score):  # only a sum too large to hold falls back to the scaled mean
                        largest = float(np.max(z))
                        score = largest * float(np.mean(z / largest))
                    require_finite(np.float64(score), "the mean standardised gap")
                activity = movement_activity(inp, task, region, rows, switch)
                entry["agreement_mean_abs_z"] = score
                entry["agreement_activity"] = activity
                entry["agrees"] = bool(score <= inp.thresholds.agreement_threshold and activity >= inp.thresholds.activity_threshold)
            entries.append(entry)
    return {"per_task": entries}
