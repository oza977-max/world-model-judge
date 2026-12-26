"""Tests for the movement check of the climatology-agreement test (judge ADR-J5, owner decision D21, TC-JU6-03).

In plain words: past the switch step the judge used to ask only "does the forecast look like the world's
typical states?". A forecast that simply stops moving can pass that question. So a second number joins it:
how far the forecast moves from one step to the next, against how far the truth moves, over the same window
(from the switch step, or step 2 if the switch is at step 1, to the task's horizon). Per trial,
`activity` = the forecast's mean step-to-step movement ÷ the truth's, measured with the judge's one distance
yardstick; the entry's `agreement_activity` is the median over the region's trials; and the forecast
`agrees` only if its typical gap is within the agreement mark AND its activity reaches the movement mark.
These tests build forecasts that move exactly k times as far as the truth, check the window, the median,
the closed edge of the mark, the nulls where there is no switch step, the two refusals (a window with no
movement step; a truth that does not move at all, naming the trial), the overflow guards, and finally the
case itself on the real double pendulum: the truth and a perfect-dynamics twin agree, a frozen forecast
does not.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from tests.unit.judge._builders import D, H, judge_input_kwargs
from wmj.judge.climatology import compute_climatology
from wmj.judge.errors import JudgeInputError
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

# control (tolerance 0.1, horizon 3) switches at step 3: window 3..3; planning (0.3, horizon 5) at step 4: window 4..5
CURVES = (
    RegionCurve("training", np.array([0.0, 0.01, 0.02, 0.2, 0.5, 0.6])),
    RegionCurve("out-of-range", np.array([0.0, 0.01, 0.02, 0.2, 0.5, 0.6])),
)
WIDE = tuple(RegionClimatology(r, (ClimatologyBin(-np.inf, np.inf, np.zeros(D), np.full(D, 1e6), 5),))
             for r in ("training", "out-of-range"))  # a huge spread: the typical-gap score is ~0, so only the movement decides


def _input(truth, forecast, *, curves=CURVES, tasks=None, activity=0.5, agreement=1.0, tables=WIDE):
    kwargs = judge_input_kwargs()
    n = len(kwargs["region_labels"])
    kwargs.update(
        outcomes=np.asarray(truth, dtype=float), predictions=Forecasts(np.asarray(forecast, dtype=float), np.ones((n, H, D))),
        divergence_curves=curves, climatology=tables, invariant_bins=np.zeros((n, H), dtype=np.int64),
    )
    if tasks is not None:
        kwargs["tasks"] = tasks
    old = kwargs["thresholds"]
    kwargs["thresholds"] = Thresholds(old.bands, old.sharpness_hedge_threshold, agreement, activity)
    return JudgeInput(**kwargs)


def _entry(block, task, region="training"):
    return next(e for e in block["per_task"] if (e["task"], e["region"]) == (task, region))


def _walk(per_step):
    """Positions after steps 1..H when step s moves by `per_step[..., s - 1]` in both quantities ([H], or [trials, H]).

    Moving both quantities by m moves the root-mean-square distance by exactly m."""
    position = np.cumsum(np.broadcast_to(np.asarray(per_step, dtype=float), (6, H)), axis=1)
    return np.repeat(position[:, :, None], D, axis=2)


def test_activity_is_the_forecasts_mean_movement_over_the_truths_and_the_entry_is_the_median_over_trials():
    truth = _walk([1.0, 1.0, 1.0, 1.0, 1.0])
    k = np.array([0.5, 1.0, 10.0, 2.0, 2.0, 2.0])[:, None]  # training trials move 0.5x, 1x and 10x as far as the truth
    forecast = _walk(np.ones((6, H)) * k)
    block = compute_climatology(_input(truth, forecast))
    assert _entry(block, "lv-planning")["agreement_activity"] == pytest.approx(1.0, rel=1e-12)  # median of 0.5, 1, 10 (the mean is 3.83)
    assert _entry(block, "lv-planning", "out-of-range")["agreement_activity"] == pytest.approx(2.0, rel=1e-12)
    assert _entry(block, "lv-control")["agreement_activity"] == pytest.approx(1.0, rel=1e-12)


def test_the_window_runs_from_the_switch_step_to_the_tasks_horizon_and_each_movement_is_from_the_step_before():
    truth = _walk([1.0] * H)
    # planning's window is 4..5: the movements into step 4 (from 3) and into step 5 (from 4). Big jumps earlier are ignored.
    forecast = _walk(np.tile([9.0, 9.0, 9.0, 3.0, 5.0], (6, 1)))
    assert _entry(compute_climatology(_input(truth, forecast)), "lv-planning")["agreement_activity"] == pytest.approx(4.0, rel=1e-12)
    # control's window is step 3 alone (horizon 3): the movement from step 2 to step 3; steps 4 and 5 lie past its horizon
    forecast = _walk(np.tile([9.0, 9.0, 0.25, 70.0, 70.0], (6, 1)))
    assert _entry(compute_climatology(_input(truth, forecast)), "lv-control")["agreement_activity"] == pytest.approx(0.25, rel=1e-12)


def test_a_switch_at_step_one_starts_the_movement_window_at_step_two():
    at_one = (RegionCurve("training", np.array([0.0, 0.5, 0.6, 0.7, 0.8, 0.9])), CURVES[1])
    truth = _walk([1.0, 2.0, 2.0, 2.0, 2.0])  # steps 2..5 each move 2
    forecast = _walk(np.tile([50.0, 1.0, 1.0, 1.0, 1.0], (6, 1)))  # a huge first move: from the unknown step 0, never measured
    e = _entry(compute_climatology(_input(truth, forecast, curves=at_one)), "lv-planning")
    assert e["switch_step"] == 1 and e["agreement_activity"] == pytest.approx(0.5, rel=1e-12)


def test_movement_is_the_shared_rms_distance_over_the_quantities():
    truth = _walk([1.0] * H)
    forecast = np.zeros((6, H, D))
    forecast[:, :, 0] = np.arange(1, H + 1) * 2.0  # only the first quantity moves, by 2 a step: RMS over two quantities is 2/sqrt(2)
    e = _entry(compute_climatology(_input(truth, forecast)), "lv-planning")
    assert e["agreement_activity"] == pytest.approx(np.sqrt(2.0), rel=1e-12)


def test_tc_ju6_03_a_frozen_forecast_does_not_agree_even_sitting_on_the_climatology():
    truth = _walk([1.0] * H)
    frozen = np.zeros((6, H, D))  # on the bin's mean at every step: a typical-gap score of exactly 0
    e = _entry(compute_climatology(_input(truth, frozen)), "lv-planning")
    assert e["agreement_mean_abs_z"] == 0.0 and e["agreement_activity"] == 0.0 and e["agrees"] is False


def test_agrees_needs_both_marks_and_each_edge_is_closed():
    truth = _walk([1.0] * H)
    forecast = _walk(np.full((6, H), 0.75))
    activity = _entry(compute_climatology(_input(truth, forecast)), "lv-planning")["agreement_activity"]
    assert activity == 0.75
    for mark, agrees in ((0.75, True), (float(np.nextafter(0.75, 1.0)), False), (0.1, True), (0.9, False)):
        assert _entry(compute_climatology(_input(truth, forecast, activity=mark)), "lv-planning")["agrees"] is agrees, mark
    # moving enough is not enough: a forecast far from the world's typical states still fails on the gap
    near = tuple(RegionClimatology(r, (ClimatologyBin(-np.inf, np.inf, np.full(D, 100.0), np.ones(D), 5),)) for r in ("training", "out-of-range"))
    e = _entry(compute_climatology(_input(truth, forecast, tables=near)), "lv-planning")
    assert e["agreement_mean_abs_z"] > 1.0 and e["agreement_activity"] == 0.75 and e["agrees"] is False


def test_with_no_switch_step_all_three_agreement_fields_are_null():
    quiet = (RegionCurve("training", np.zeros(H + 1)), RegionCurve("out-of-range", np.zeros(H + 1)))
    e = _entry(compute_climatology(_input(_walk([1.0] * H), _walk([1.0] * H), curves=quiet)), "lv-control")
    assert (e["switch_step"], e["agreement_mean_abs_z"], e["agreement_activity"], e["agrees"]) == (None, None, None, None)


def test_a_window_with_no_movement_step_is_refused_rather_than_invented():
    at_one = (RegionCurve("training", np.array([0.0, 0.5, 0.6, 0.7, 0.8, 0.9])), CURVES[1])
    one_step = (TaskSpec("one-step", "control", 0.1, 1),)  # switch at step 1 and horizon 1: no step 2 to move into
    with pytest.raises(JudgeInputError, match=r"one-step.*no movement step"):
        compute_climatology(_input(_walk([1.0] * H), _walk([1.0] * H), curves=at_one, tasks=one_step))


def test_a_trial_whose_true_path_does_not_move_over_the_window_is_refused_naming_the_trial():
    truth = _walk(np.ones((6, H)))
    truth[4, 3:, :] = truth[4, 2, :]  # trial 4 (out-of-range's second trial) stands still from step 3 on: steps 4 and 5 do not move
    with pytest.raises(JudgeInputError, match=r"trial 4\b.*does not move"):
        compute_climatology(_input(truth, _walk(np.ones((6, H)))))


def test_a_truth_still_at_one_window_step_but_moving_at_another_is_judged_not_refused():
    # In plain words: the refusal is for a true path that does not move at ALL over the window. A path that pauses
    # for one step and moves at the next is ordinary (a pendulum at the top of its swing), so it is judged, and its
    # activity is the forecast's mean movement over the truth's mean movement, the still step counted as a zero.
    per_step = np.ones((6, H))
    per_step[:3] = [1.0, 1.0, 1.0, 0.0, 4.0]  # training trials: still into step 4, move 4 into step 5 (mean 2 over 4..5)
    per_step[3:] = [1.0, 1.0, 1.0, 2.0, 0.0]  # out-of-range trials: move 2 into step 4, still into step 5 (mean 1)
    block = compute_climatology(_input(_walk(per_step), _walk(np.ones((6, H)))))  # the forecast moves 1 every step
    assert _entry(block, "lv-planning")["agreement_activity"] == pytest.approx(0.5, rel=1e-12)
    assert _entry(block, "lv-planning", "out-of-range")["agreement_activity"] == pytest.approx(1.0, rel=1e-12)
    assert _entry(block, "lv-control")["agreement_activity"] == pytest.approx(1.0, rel=1e-12)  # window 3..3 moves 1


def test_a_truth_that_moves_only_outside_the_window_is_still_refused():
    truth = _walk(np.tile([1.0, 1.0, 1.0, 0.0, 0.0], (6, 1)))  # moves into steps 1-3 only: planning's window 4..5 is still
    with pytest.raises(JudgeInputError, match="does not move"):
        compute_climatology(_input(truth, _walk(np.ones((6, H)))))


def test_a_movement_ratio_too_large_to_represent_is_refused_even_when_warnings_are_errors():
    truth = _walk(np.full((6, H), 1e-300))
    forecast = _walk(np.full((6, H), 1e300))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(JudgeInputError, match="overflow"):
            compute_climatology(_input(truth, forecast))


def test_a_mean_of_huge_movements_is_averaged_without_overflow():
    truth = _walk(np.full((6, H), 1e300))
    forecast = np.zeros((6, H, D))
    # positions at steps 1..5: 0, 1.7e308, 0, 0.5e308, 0, so the three window moves (into steps 3, 4, 5) are
    # 1.7e308, 0.5e308 and 0.5e308. Their plain sum (2.7e308) overflows; their mean (0.9e308) does not. The moves
    # differ, so a fallback that returned the largest move instead of the mean is caught (review pass 2, A-3).
    forecast[:, 1, :] = 1.7e308
    forecast[:, 3, :] = 0.5e308
    tasks = (TaskSpec("wide", "planning", 0.1, 5),)  # switch at step 3: window 3..5, three huge moves
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        e = _entry(compute_climatology(_input(truth, forecast, tasks=tasks, tables=WIDE)), "wide")
    assert e["agreement_activity"] == pytest.approx((1.7e308 / 3 + 0.5e308 / 3 + 0.5e308 / 3) / 1e300, rel=1e-9)


# --- TC-JU6-03 on the real double pendulum -------------------------------------------------------------------


def _pendulum_thresholds() -> dict:
    """The pre-registered marks for the pendulum, from the real thresholds derivation (pinned to prereg/thresholds.json)."""
    from wmj.harness import derive_thresholds

    raw = derive_thresholds.build_thresholds()
    return {"agreement": raw["agreement_threshold"]["pendulum"], "activity": raw["activity_threshold"]["pendulum"]}


@pytest.fixture(scope="module")
def pendulum_case():
    from wmj.worlds import pendulum

    world = pendulum.WORLD
    out = next(o for o in world.regions().out_regions if o.region_name == "out-near-inverted")  # the chaotic region
    n, steps, switch = 12, 400, 100
    rng = np.random.default_rng(20261226)
    starts = out.state_box[:, 0] + rng.random((n, 4)) * (out.state_box[:, 1] - out.state_box[:, 0])

    def run(states):
        history = np.empty((n, steps, 4))
        for s in range(steps):
            states = world.transition_batch(states, np.zeros((n, world.a)))
            history[:, s, :] = states
        return history / world.scale  # the judge's units (A30)

    truth = run(starts.copy())
    twin = run(starts + 1e-6 * world.scale)  # perfect dynamics from a tiny distance away: it moves like the world
    frozen = np.repeat(starts[:, None, :] / world.scale, steps, axis=1)  # every step repeats the start state
    window = truth[:, switch - 1:, :].reshape(-1, 4)
    table = (RegionClimatology("out-near-inverted", (ClimatologyBin(-np.inf, np.inf, window.mean(axis=0), window.std(axis=0), window.shape[0]),)),)
    marks = _pendulum_thresholds()
    curve = np.zeros(steps + 1)
    curve[switch:] = 1.0  # the world's own drift first exceeds the task tolerance at step `switch`

    def judge(forecast):
        inp = JudgeInput(
            world="pendulum", dt=world.dt, natural_cycle_length=None,
            predictions=Forecasts(forecast, np.ones((n, steps, 4))), outcomes=truth,
            persistence=Forecasts(truth, np.ones((n, steps, 4))), linear=Forecasts(truth, np.ones((n, steps, 4))),
            region_labels=tuple(RegionLabel("out-near-inverted", "state") for _ in range(n)),
            divergence_curves=(RegionCurve("out-near-inverted", curve),), climatology=table,
            invariant_bins=np.zeros((n, steps), dtype=np.int64), tasks=(TaskSpec("dp-control", "control", 0.05, steps),),
            thresholds=Thresholds(Bands(n=n, p=0.1, green=(1, 2), amber_outer=(0, 4)), np.ones(4), marks["agreement"], marks["activity"]),
        )
        return compute_climatology(inp)["per_task"][0]

    return {"truth": judge(truth), "twin": judge(twin), "frozen": judge(frozen), "switch": switch}


def test_tc_ju6_03_on_the_real_pendulum_the_truth_and_a_perfect_twin_agree_and_a_frozen_forecast_does_not(pendulum_case):
    truth, twin, frozen = pendulum_case["truth"], pendulum_case["twin"], pendulum_case["frozen"]
    assert truth["switch_step"] == twin["switch_step"] == frozen["switch_step"] == pendulum_case["switch"]
    assert truth["agreement_activity"] == 1.0 and truth["agrees"] is True
    assert 0.9 <= twin["agreement_activity"] <= 1.1 and twin["agrees"] is True  # reviewers measured 0.96-1.05 (A49 item 6)
    assert frozen["agreement_activity"] == 0.0 and frozen["agrees"] is False
