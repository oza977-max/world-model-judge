"""Tests for wmj.judge.exceptions — the backtest: count the misses, band them (ADR-J4, JU-8).

In plain words: each independent test start is a bet that the truth lands inside the model's
stated 90% range. These tests build outcomes at exactly known distances from the stated mean
(including exactly on the edge), and check the misses are counted right, that the count falls in
the right colour band at every band edge, that each task is checked at step 1 only (the one step a
model states a range for, owner decision D22), that the per-trial list the chart draws and the count are one fact, that a padded
(too-wide) model is flagged instead of rewarded, and that a model that really is 90% honest lands
green about as often as the arithmetic says it should.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.unit.judge._builders import (
    D,
    H,
    judge_input_kwargs,
    make_input,
    reduce_to_quantities,
)
from wmj.judge._chi2 import joint_limit
from wmj.judge._normal import Z_90
from wmj.judge.calibration import compute_calibration
from wmj.judge.errors import JudgeInputError
from wmj.judge.exceptions import compute_exceptions_and_trials
from wmj.judge.sharpness import compute_sharpness
from wmj.judge.skill import compute_skill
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
from wmj.judge.verdict import (
    _check_block,
    _check_trials_and_exceptions,
    assemble_verdict,
)

# the builder's input: 3 + 3 trials, bands for n = 3: green [1, 1], amber-low [0, 0], amber-high [2, 2], red = 3
LIMIT2 = joint_limit(2, 0.9)  # the joint 90% region of the builder's two quantities
HALF2 = LIMIT2 / math.sqrt(2.0)  # the chart's per-quantity half-width factor at d = 2
REGION_ROWS = {"training": [0, 1, 2], "out-of-range": [3, 4, 5]}


def _input(offsets_by_region, *, spread=1.0, step_offsets=None):
    """Outcomes `offsets` (in spreads, per quantity) from a zero mean at every step; `step_offsets` overrides per step."""
    kwargs = judge_input_kwargs()
    n = len(kwargs["region_labels"])
    offsets = np.zeros((n, H, D))
    for region, per_trial in offsets_by_region.items():
        for row, off in zip(REGION_ROWS[region], per_trial, strict=True):
            offsets[row, :, :] = off
    for (row, step), off in (step_offsets or {}).items():
        offsets[row, step - 1, :] = off
    kwargs["outcomes"] = offsets * spread
    kwargs["predictions"] = Forecasts(np.zeros((n, H, D)), np.full((n, H, D), spread))
    return JudgeInput(**kwargs)


def _get(block, task, region, step):
    return next(e for e in block["per_task"] if (e["task"], e["region"], e["horizon_step"]) == (task, region, step))


def _one_quantity_input(offsets, spread=1.0):
    kwargs = reduce_to_quantities(judge_input_kwargs(), 1)
    n = len(kwargs["region_labels"])
    outcomes = np.zeros((n, H, 1))
    for row, off in zip(REGION_ROWS["training"], offsets, strict=True):
        outcomes[row] = off * spread
    kwargs["outcomes"] = outcomes
    kwargs["predictions"] = Forecasts(np.zeros((n, H, 1)), np.full((n, H, 1), spread))
    return JudgeInput(**kwargs)


def test_misses_are_counted_per_trial_with_the_edge_inside_and_just_past_it_outside():
    edge = joint_limit(1, 0.9)  # one quantity: the joint 90% region is the familiar +/- 1.6449
    just_out = float(np.nextafter(edge, 10.0))
    exceptions, trials = compute_exceptions_and_trials(_one_quantity_input([0.0, edge, just_out]))
    e = _get(exceptions, "lv-control", "training", 1)
    t = _get(trials, "lv-control", "training", 1)
    assert t["is_exception"] == [False, False, True]  # exactly on the edge is a hit; one ulp further is a miss
    assert e["observed"] == 1 and e["n_trials"] == 3


def test_the_miss_is_decided_on_all_the_quantities_together_not_one_by_one():
    # two quantities: the joint 90% region reaches 2.146 stated sizes. One quantity at 2.0 (the other on target) is INSIDE it —
    # checked alone it would sit outside the single-quantity 1.6449 — while both at 2.0 (radius 2.83) is a miss.
    inp = _input({"training": [(2.0, 2.0), (2.0, 0.0), (3.0, 0.0)], "out-of-range": [(0.0, 0.0)] * 3})
    exceptions, trials = compute_exceptions_and_trials(inp)
    assert _get(trials, "lv-control", "training", 1)["is_exception"] == [True, False, True]
    assert _get(exceptions, "lv-control", "training", 1)["observed"] == 2


def test_the_band_follows_the_count_at_every_edge_of_the_pre_registered_bands():
    # bands for n = 3: 0 -> amber-low, 1 -> green, 2 -> amber-high, 3 -> red
    expected = {0: "amber", 1: "green", 2: "amber", 3: "red"}
    for misses, band in expected.items():
        offsets = [(9.0, 9.0)] * misses + [(0.0, 0.0)] * (3 - misses)
        inp = _input({"training": offsets, "out-of-range": [(0.0, 0.0)] * 3})
        e = _get(compute_exceptions_and_trials(inp)[0], "lv-control", "training", 1)
        assert e["observed"] == misses and e["band"] == band, misses


def test_the_bands_are_copied_from_the_thresholds_as_contiguous_ranges_with_the_expected_count():
    e = _get(compute_exceptions_and_trials(make_input())[0], "lv-control", "training", 1)
    assert e["bands"] == {"green": [1, 1], "amber": [[0, 0], [2, 2]], "red": "outside"}
    assert e["expected"] == pytest.approx(0.3) and type(e["expected"]) is float


def test_each_task_is_checked_at_step_one_only_one_entry_per_task_and_region():
    inp = make_input()  # planning switches at step 2 in training: that used to add a second entry there; no longer
    exceptions, trials = compute_exceptions_and_trials(inp)
    keys = [(e["task"], e["region"], e["horizon_step"]) for e in exceptions["per_task"]]
    assert keys == [
        ("lv-control", "out-of-range", 1), ("lv-control", "training", 1),
        ("lv-planning", "out-of-range", 1), ("lv-planning", "training", 1),
    ]
    assert [(t["task"], t["region"], t["horizon_step"]) for t in trials["per_task"]] == keys


def test_a_miss_at_any_step_after_step_one_is_not_an_exception():
    # trial 0 misses at step 2 only (planning's old judging step in training), trial 1 at step 1 only
    inp = _input({"training": [(0.0, 0.0)] * 3, "out-of-range": [(0.0, 0.0)] * 3},
                 step_offsets={(0, 2): (9.0, 0.0), (2, 5): (9.0, 9.0), (1, 1): (9.0, 0.0)})
    exceptions, trials = compute_exceptions_and_trials(inp)
    for task in ("lv-control", "lv-planning"):
        assert _get(trials, task, "training", 1)["is_exception"] == [False, True, False]
        assert _get(exceptions, task, "training", 1)["observed"] == 1


def test_regions_are_counted_on_their_own_trials_only():
    inp = _input({"training": [(0.0, 0.0)] * 3, "out-of-range": [(9.0, 9.0)] * 3})
    exceptions, _ = compute_exceptions_and_trials(inp)
    assert _get(exceptions, "lv-control", "training", 1)["observed"] == 0
    assert _get(exceptions, "lv-control", "out-of-range", 1)["observed"] == 3


def test_the_chart_arrays_are_each_trials_whole_answer_miss_in_its_stated_sizes_and_the_regions_line():
    inp = _input({"training": [(3.0, 4.0), (0.0, 0.0), (6.0, 8.0)], "out-of-range": [(0.0, 0.0)] * 3}, spread=2.0)
    t = _get(compute_exceptions_and_trials(inp)[1], "lv-control", "training", 1)
    # offsets are in stated sizes, so the whole-answer miss is the rms of the offsets, whatever the spread is
    assert t["outcome_distance"] == [pytest.approx(math.sqrt((9 + 16) / 2)), 0.0, pytest.approx(math.sqrt((36 + 64) / 2))]
    assert t["band_hi"] == [pytest.approx(HALF2)] * 3  # sqrt(chi-square 90% point / d): one fixed line per entry
    assert t["band_lo"] == [0.0] * 3
    # judge spec §5, copied from specs/judge.md (code fix-check pass 1, R1-1), not from the module's own constant
    assert t["distance_unit"] == (
        "stated-size: root-mean-square over the quantities of each miss divided by the model's own stated spread")
    assert all(type(x) is float for x in t["outcome_distance"] + t["band_hi"]) and all(type(f) is bool for f in t["is_exception"])
    assert [d > b for d, b in zip(t["outcome_distance"], t["band_hi"], strict=True)] == t["is_exception"] == [True, False, True]


def test_above_the_line_is_exactly_a_miss_for_every_trial_even_when_the_stated_sizes_differ_between_quantities():
    # fix-check of code-review-003: the old chart (plain distance against an averaged spread) disagreed with the flag
    # about one trial in ten with unequal stated sizes; e.g. miss (3, 0), sizes (1, 10) is a miss but sat far inside
    rng = np.random.default_rng(11)
    kwargs = judge_input_kwargs()
    n = len(kwargs["region_labels"])
    spread = np.exp(rng.normal(0.0, 2.0, size=(n, H, D)))
    spread[0, 0, :] = [1.0, 10.0]
    out = rng.normal(size=(n, H, D)) * spread * 1.5
    out[0, 0, :] = [3.0, 0.0]
    kwargs.update(predictions=Forecasts(np.zeros((n, H, D)), spread), outcomes=out)
    _, trials = compute_exceptions_and_trials(JudgeInput(**kwargs))
    for t in trials["per_task"]:
        assert [d > b for d, b in zip(t["outcome_distance"], t["band_hi"], strict=True)] == t["is_exception"]
    t = _get(trials, "lv-control", "training", 1)
    assert t["is_exception"][0] and t["outcome_distance"][0] == pytest.approx(3.0 / math.sqrt(2))


def test_tc_ju9_03_observed_is_the_sum_of_the_flags_for_every_entry_over_many_random_inputs():
    rng = np.random.default_rng(5)
    for _ in range(40):
        kwargs = judge_input_kwargs()
        n = len(kwargs["region_labels"])
        kwargs["predictions"] = Forecasts(rng.normal(size=(n, H, D)), rng.uniform(0.2, 2.0, size=(n, H, D)))
        kwargs["outcomes"] = rng.normal(size=(n, H, D)) * rng.uniform(0.2, 3.0)
        exceptions, trials = compute_exceptions_and_trials(JudgeInput(**kwargs))
        _check_trials_and_exceptions(_check_block("trials", trials), _check_block("exceptions", exceptions))
        for e in exceptions["per_task"]:
            t = _get(trials, e["task"], e["region"], e["horizon_step"])
            assert e["observed"] == sum(t["is_exception"]) and e["n_trials"] == len(t["is_exception"])


def test_a_padded_model_with_a_low_count_is_flagged_not_rewarded_tc_ju8_03():
    wide = _input({"training": [(0.0, 0.0)] * 3, "out-of-range": [(0.0, 0.0)] * 3}, spread=10.0)  # width 33 >> 3.25
    tight = _input({"training": [(0.0, 0.0)] * 3, "out-of-range": [(0.0, 0.0)] * 3}, spread=0.5)  # width 1.6 < 3.25
    flags = lambda inp: [e["low_side_sharpness_flag"] for e in compute_exceptions_and_trials(inp)[0]["per_task"]]
    assert all(flags(wide))
    assert not any(flags(tight))


def test_the_hedging_flag_needs_a_green_or_better_count_and_a_width_over_the_threshold():
    # wide spread but the trials still miss a lot -> the count is above green, so not the 'padded' pattern
    kwargs = judge_input_kwargs()
    n = len(kwargs["region_labels"])
    kwargs["predictions"] = Forecasts(np.zeros((n, H, D)), np.full((n, H, D), 10.0))
    kwargs["outcomes"] = np.full((n, H, D), 500.0)
    e = _get(compute_exceptions_and_trials(JudgeInput(**kwargs))[0], "lv-control", "training", 1)
    assert e["observed"] == 3 and e["low_side_sharpness_flag"] is False
    # exactly one miss (green) with a wide spread: flagged
    inp = _input({"training": [(0.0, 0.0), (0.0, 0.0), (0.0, 0.0)], "out-of-range": [(0.0, 0.0)] * 3}, spread=10.0,
                 step_offsets={(0, 1): (9.0, 9.0)})
    e = _get(compute_exceptions_and_trials(inp)[0], "lv-control", "training", 1)
    assert e["observed"] == 1 and e["band"] == "green" and e["low_side_sharpness_flag"] is True


def test_the_hedge_threshold_is_compared_with_the_mean_width_from_the_sharpness_block():
    inp = make_input()
    widths = {(e["task"], e["region"]): e["mean_width_90"] for e in compute_sharpness(inp)["per_task"]}
    threshold = float(np.mean(inp.thresholds.sharpness_hedge_threshold))
    for e in compute_exceptions_and_trials(inp)[0]["per_task"]:
        assert e["low_side_sharpness_flag"] == (e["observed"] <= 1 and widths[(e["task"], e["region"])] > threshold)


def test_tc_ju8_01_a_single_long_rollout_is_refused_not_counted_as_independent_trials():
    kwargs = judge_input_kwargs()
    long_steps = 400
    kwargs.update(
        predictions=Forecasts(np.zeros((1, long_steps, D)), np.ones((1, long_steps, D))),
        outcomes=np.zeros((1, long_steps, D)),
        persistence=Forecasts(np.zeros((1, long_steps, D)), np.ones((1, long_steps, D))),
        linear=Forecasts(np.zeros((1, long_steps, D)), np.ones((1, long_steps, D))),
        region_labels=(RegionLabel("training", None),),
        divergence_curves=(RegionCurve("training", np.linspace(0, 1, long_steps + 1)),),
        climatology=(RegionClimatology("training", (ClimatologyBin(0.0, 1.0, np.zeros(D), np.ones(D), 5),)),),
        invariant_bins=np.zeros((1, long_steps), dtype=int),
        thresholds=Thresholds(Bands(n=200, p=0.1, green=(12, 29), amber_outer=(8, 35)), np.ones(D), 1.0, 0.5),
        tasks=(TaskSpec("t", "control", 0.1, 5),),
    )
    with pytest.raises(JudgeInputError, match="pre-registered bands"):
        JudgeInput(**kwargs)


def _two_hundred(stated_sigma, true_sigma, rng):
    n = 200
    mean = np.zeros((n, 1, 1))
    outcome = rng.normal(size=(n, 1, 1)) * true_sigma
    spread = np.full((n, 1, 1), stated_sigma)
    return JudgeInput(
        world="w", dt=0.1, natural_cycle_length=None,
        predictions=Forecasts(mean, spread), outcomes=outcome,
        persistence=Forecasts(mean, np.ones((n, 1, 1))), linear=Forecasts(mean, np.ones((n, 1, 1))),
        region_labels=tuple(RegionLabel("r", None) for _ in range(n)),
        divergence_curves=(RegionCurve("r", np.array([0.0, 1.0])),),
        climatology=(RegionClimatology("r", (ClimatologyBin(0.0, 1.0, np.zeros(1), np.ones(1), 5),)),),
        invariant_bins=np.zeros((n, 1), dtype=int), tasks=(TaskSpec("t", "control", 0.1, 1),),
        thresholds=Thresholds(Bands(n=200, p=0.1, green=(12, 29), amber_outer=(8, 35)), np.array([1.0]), 1.0, 0.5),
    )


def test_tc_ju8_02_an_honest_ninety_percent_model_lands_green_at_its_false_alarm_rate():
    rng = np.random.default_rng(20260825)
    bands = [compute_exceptions_and_trials(_two_hundred(1.0, 1.0, rng))[0]["per_task"][0]["band"] for _ in range(600)]
    green_rate = bands.count("green") / len(bands)
    assert 0.945 <= green_rate <= 0.985  # the exact binomial says 1 - 0.0331 = 0.9669
    assert "red" not in bands or bands.count("red") / len(bands) < 0.01


def test_a_seventy_percent_model_is_deep_red_and_a_padded_one_is_red_on_the_low_side_and_flagged():
    rng = np.random.default_rng(1)
    over = compute_exceptions_and_trials(_two_hundred(0.3, 1.0, rng))[0]["per_task"][0]
    assert over["band"] == "red" and over["observed"] > 100 and over["low_side_sharpness_flag"] is False
    padded = compute_exceptions_and_trials(_two_hundred(3.0, 1.0, rng))[0]["per_task"][0]
    assert padded["band"] == "red" and padded["observed"] < 8 and padded["low_side_sharpness_flag"] is True


def test_a_whole_verdict_can_be_assembled_from_the_computed_blocks_for_the_same_task_region_pairs():
    inp = make_input()
    skill, calibration, sharpness = compute_skill(inp), compute_calibration(inp), compute_sharpness(inp)
    exceptions, trials = compute_exceptions_and_trials(inp)
    pairs = [(e["task"], e["region"]) for e in skill["per_task_region"]]
    verdict = assemble_verdict(
        world=inp.world, skill=skill, calibration=calibration, sharpness=sharpness, exceptions=exceptions, trials=trials,
        error_vs_horizon={"dt": inp.dt, "per_region": [
            {"region": c.region_name, "steps": list(range(len(c.curve))), "median_error": [0.0] + [1.0] * (len(c.curve) - 1),
             "divergence_reference": [float(v) for v in c.curve]} for c in inp.divergence_curves]},
        climatology={"per_task": [{"task": t, "region": r, "switch_step": None, "agreement_mean_abs_z": None, "agreement_activity": None, "agrees": None}
                                  for t, r in pairs]},
        trust_horizons={"per_task": [{"task": t, "region": r, "tolerance": 0.1, "steps": 0, "world_time": 0.0,
                                      "natural_units": None, "capped": False} for t, r in pairs]},
    )  # the placeholder error (1.0 from step 1) leaves the 0.1 tolerance at step 1: a measured zero, as the horizons say
    record = verdict.to_dict()
    assert len(record["exceptions"]["per_task"]) == 4 and len(record["skill"]["per_task_region"]) == 4


def test_compute_exceptions_and_trials_takes_only_a_real_judge_input():
    for bad in (None, {}, "x"):
        with pytest.raises(JudgeInputError, match="JudgeInput"):
            compute_exceptions_and_trials(bad)


def test_bands_with_no_amber_range_on_a_side_are_refused_rather_than_invented():
    kwargs = judge_input_kwargs()
    kwargs["thresholds"] = Thresholds(Bands(n=3, p=0.1, green=(0, 1), amber_outer=(0, 2)), np.array([4.0, 2.5]), 1.0, 0.5)
    with pytest.raises(JudgeInputError, match="amber"):
        compute_exceptions_and_trials(JudgeInput(**kwargs))


def test_the_hedging_flag_is_off_for_an_amber_high_count_even_with_wide_ranges():
    # two misses = the amber-high band for n = 3: too many misses is over-confidence, never 'padding'
    inp = _input({"training": [(0.0, 0.0)] * 3, "out-of-range": [(0.0, 0.0)] * 3}, spread=10.0,
                 step_offsets={(0, 1): (9.0, 9.0), (1, 1): (9.0, 9.0)})
    e = _get(compute_exceptions_and_trials(inp)[0], "lv-control", "training", 1)
    assert e["observed"] == 2 and e["band"] == "amber" and e["low_side_sharpness_flag"] is False


def test_a_width_exactly_at_the_hedge_threshold_is_not_flagged():
    exact = float(2.0 * Z_90)  # the mean 90% width of unit spreads, bit for bit
    for threshold, flagged in ((exact, False), (float(np.nextafter(exact, 0.0)), True)):
        inp = _input({"training": [(0.0, 0.0)] * 3, "out-of-range": [(0.0, 0.0)] * 3})
        old = inp.thresholds
        inp = JudgeInput(**{**judge_input_kwargs(), "outcomes": inp.outcomes, "predictions": inp.predictions,
                            "thresholds": Thresholds(old.bands, np.array([threshold, threshold]), old.agreement_threshold, old.activity_threshold)})
        e = _get(compute_exceptions_and_trials(inp)[0], "lv-control", "training", 1)
        assert e["low_side_sharpness_flag"] is flagged


# --- review pass 1 --------------------------------------------------------------------------------------


def _stepwise_spread_input(spread_at_step):
    """Zero mean, outcome on the mean, and a spread that depends on the step (trials all alike)."""
    kwargs = judge_input_kwargs()
    n = len(kwargs["region_labels"])
    spread = np.broadcast_to(np.array(spread_at_step, dtype=float)[None, :, None], (n, H, D)).copy()
    kwargs.update(predictions=Forecasts(np.zeros((n, H, D)), spread), outcomes=np.zeros((n, H, D)))
    return JudgeInput(**kwargs)


def test_every_row_is_flagged_from_the_width_at_step_one_the_step_its_count_is_taken_at():
    # threshold 3.25. Spread 0.5 at step 1 (width 1.64) and 2.0 later (width 6.58): never flagged, the later width is not graded
    flags = lambda inp: {(e["task"], e["region"], e["horizon_step"]): e["low_side_sharpness_flag"]
                         for e in compute_exceptions_and_trials(inp)[0]["per_task"]}
    keys = [(t, r, 1) for t in ("lv-control", "lv-planning") for r in ("out-of-range", "training")]
    assert flags(_stepwise_spread_input([0.5, 2.0, 2.0, 2.0, 2.0])) == dict.fromkeys(keys, False)
    # ... and spread 2.0 at step 1 only: every task is flagged, whatever its later steps say
    assert flags(_stepwise_spread_input([2.0, 0.5, 0.5, 0.5, 0.5])) == dict.fromkeys(keys, True)


def _three_quantity_input(width_in_spreads_of_unit, threshold):
    n, d = 3, 3
    spread = width_in_spreads_of_unit / (2.0 * Z_90)
    bins = (ClimatologyBin(-np.inf, np.inf, np.zeros(d), np.ones(d), 5),)
    return JudgeInput(
        world="w", dt=0.1, natural_cycle_length=None,
        predictions=Forecasts(np.zeros((n, 1, d)), np.full((n, 1, d), spread)), outcomes=np.zeros((n, 1, d)),
        persistence=Forecasts(np.zeros((n, 1, d)), np.ones((n, 1, d))), linear=Forecasts(np.zeros((n, 1, d)), np.ones((n, 1, d))),
        region_labels=tuple(RegionLabel("r", None) for _ in range(n)),
        divergence_curves=(RegionCurve("r", np.array([0.0, 1.0])),),
        climatology=(RegionClimatology("r", bins),), invariant_bins=np.zeros((n, 1), dtype=int),
        tasks=(TaskSpec("t", "control", 0.1, 1),),
        thresholds=Thresholds(Bands(n=3, p=0.1, green=(1, 1), amber_outer=(0, 2)), np.array(threshold), 1.0, 0.5),
    )


def test_the_threshold_vector_is_reduced_by_its_mean_not_its_min_max_median_or_first_entry():
    threshold = [9.0, 1.0, 2.0]  # mean 4, first 9, min 1, median 2, max 9
    flag = lambda width: compute_exceptions_and_trials(_three_quantity_input(width, threshold))[0]["per_task"][0]["low_side_sharpness_flag"]
    assert flag(3.0) is False  # below the mean (but above the min and the median)
    assert flag(5.0) is True  # above the mean (but below the max and the first entry)


def test_a_gap_or_width_too_large_to_represent_is_refused_even_when_warnings_are_errors():
    import warnings

    kwargs = judge_input_kwargs()
    n = len(kwargs["region_labels"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # (a) only step 1 has an unrepresentable half-width; the task's own judged step (2 in training) is tame
        spread = np.ones((n, H, D))
        spread[:, 0, :] = 1.7e308
        one_task = dict(kwargs, tasks=(TaskSpec("p", "planning", 0.3, 5),), predictions=Forecasts(np.zeros((n, H, D)), spread),
                        outcomes=np.zeros((n, H, D)))
        one_task["divergence_curves"] = (RegionCurve("training", np.linspace(0, 1, H + 1)), RegionCurve("out-of-range", np.array([0, 0, 0.4, 0.5, 0.6, 0.7])))
        with pytest.raises(JudgeInputError, match="overflow"):
            compute_exceptions_and_trials(JudgeInput(**one_task))
        # (b) the gap itself overflows
        gap = dict(kwargs, predictions=Forecasts(np.full((n, H, D), -1.5e308), np.ones((n, H, D))), outcomes=np.full((n, H, D), 1.5e308))
        with pytest.raises(JudgeInputError, match="overflow"):
            compute_exceptions_and_trials(JudgeInput(**gap))
        # (c) a threshold vector whose mean overflows
        huge = dict(kwargs, thresholds=Thresholds(kwargs["thresholds"].bands, np.array([1.7e308, 1.7e308]), 1.0, 0.5))
        with pytest.raises(JudgeInputError, match="threshold"):
            compute_exceptions_and_trials(JudgeInput(**huge))


def test_huge_and_tiny_gaps_are_measured_in_their_stated_sizes_not_overflowed_or_squared_to_zero():
    for size in (1e200, 1e-170):
        kwargs = judge_input_kwargs()
        n = len(kwargs["region_labels"])
        kwargs.update(predictions=Forecasts(np.zeros((n, H, D)), np.full((n, H, D), size / 3.0)),
                      outcomes=np.full((n, H, D), size))
        t = _get(compute_exceptions_and_trials(JudgeInput(**kwargs))[1], "lv-control", "training", 1)
        assert t["is_exception"] == [True, True, True]
        assert t["outcome_distance"] == [pytest.approx(3.0, rel=1e-12)] * 3
        assert t["band_hi"] == [pytest.approx(HALF2, rel=1e-12)] * 3


def test_a_band_range_with_no_amber_above_green_is_also_refused():
    kwargs = judge_input_kwargs()
    kwargs["thresholds"] = Thresholds(Bands(n=3, p=0.1, green=(1, 2), amber_outer=(0, 2)), np.array([4.0, 2.5]), 1.0, 0.5)
    with pytest.raises(JudgeInputError, match="amber"):
        compute_exceptions_and_trials(JudgeInput(**kwargs))


def test_no_two_entries_share_one_bands_record_so_editing_one_cannot_change_another():
    exceptions, _ = compute_exceptions_and_trials(make_input())
    first, second = exceptions["per_task"][0]["bands"], exceptions["per_task"][1]["bands"]
    assert first == second and first is not second
    first["green"][0] = 99
    first["amber"][0][0] = 99
    assert second == {"green": [1, 1], "amber": [[0, 0], [2, 2]], "red": "outside"}


def _n200(offsets_k, *, spread=1.0):
    n = 200
    mean = np.zeros((n, 1, 1)); out = np.zeros((n, 1, 1)); out[:offsets_k] = 5.0 * spread
    return JudgeInput(
        world="w", dt=0.1, natural_cycle_length=None, predictions=Forecasts(mean, np.full((n, 1, 1), spread)), outcomes=out,
        persistence=Forecasts(mean, np.ones((n, 1, 1))), linear=Forecasts(mean, np.ones((n, 1, 1))),
        region_labels=tuple(RegionLabel("r", None) for _ in range(n)),
        divergence_curves=(RegionCurve("r", np.array([0.0, 1.0])),),
        climatology=(RegionClimatology("r", (ClimatologyBin(0.0, 1.0, np.zeros(1), np.ones(1), 5),)),),
        invariant_bins=np.zeros((n, 1), dtype=int), tasks=(TaskSpec("t", "control", 0.1, 1),),
        thresholds=Thresholds(Bands(n=200, p=0.1, green=(12, 29), amber_outer=(8, 35)), np.array([3.0]), 1.0, 0.5))


def test_bands_and_the_hedging_flag_at_every_edge_of_the_real_two_hundred_trial_bands():
    want = {7: "red", 8: "amber", 11: "amber", 12: "green", 29: "green", 30: "amber", 35: "amber", 36: "red"}
    for k, band in want.items():
        e = compute_exceptions_and_trials(_n200(k, spread=10.0))[0]["per_task"][0]  # width 33 >> 3
        assert e["observed"] == k and e["band"] == band, k
        assert e["bands"] == {"green": [12, 29], "amber": [[8, 11], [30, 35]], "red": "outside"}
        assert e["low_side_sharpness_flag"] is (k <= 29), k  # flag edge is green_hi, not green_lo or amber edges


def test_the_mean_and_spread_are_read_at_step_one_not_another_step():
    kw = judge_input_kwargs(); n = len(kw["region_labels"])
    mean = np.full((n, H, D), 7.0); spread = np.full((n, H, D), 1e-3)  # every later step: far off, with a tiny stated size
    mean[:, 0, :] = 100.0; spread[:, 0, :] = 50.0          # step 1 only
    out = np.zeros((n, H, D)); out[:, 0, :] = 100.0 + 60.0  # 60 from the step-1 mean in both quantities: radius 1.2 stated sizes, inside 1.517
    kw.update(predictions=Forecasts(mean, spread), outcomes=out)
    inp = JudgeInput(**kw)
    for task in ("lv-control", "lv-planning"):
        t = _get(compute_exceptions_and_trials(inp)[1], task, "training", 1)
        assert t["is_exception"] == [False] * 3 and t["band_hi"] == [pytest.approx(HALF2)] * 3
        assert t["outcome_distance"] == [pytest.approx(60.0 / 50.0)] * 3


def test_a_row_with_one_huge_and_one_tiny_gap_is_drawn_at_its_true_size():
    kw = judge_input_kwargs(); n = len(kw["region_labels"])
    out = np.zeros((n, H, D)); out[:, :, 0] = 1e200; out[:, :, 1] = 1e-170
    kw.update(predictions=Forecasts(np.zeros((n, H, D)), np.full((n, H, D), 1.0)), outcomes=out)
    t = _get(compute_exceptions_and_trials(JudgeInput(**kw))[1], "lv-control", "training", 1)
    assert t["outcome_distance"] == [pytest.approx(1e200 / math.sqrt(2), rel=1e-12)] * 3  # stated size 1: the miss itself


def test_a_row_with_misses_near_the_largest_float_is_measured_without_overflow():
    kwargs = judge_input_kwargs()
    n = len(kwargs["region_labels"])
    outcome = np.full((n, H, D), 1e308)  # two quantities: a plain sum of the two squares would overflow
    kwargs.update(predictions=Forecasts(np.zeros((n, H, D)), np.full((n, H, D), 1.0)), outcomes=outcome)
    t = _get(compute_exceptions_and_trials(JudgeInput(**kwargs))[1], "lv-control", "training", 1)
    assert t["outcome_distance"] == [pytest.approx(1e308, rel=1e-12)] * 3 and t["is_exception"] == [True] * 3


def test_a_miss_too_large_to_measure_in_its_stated_sizes_counts_as_a_miss_not_a_refusal():
    # fix-check of code-review-003 (Minor): miss 1e200 against a stated size 1e-200 overflowed and the judge refused the input
    kwargs = judge_input_kwargs()
    n = len(kwargs["region_labels"])
    spread = np.ones((n, H, D)); spread[:, :, 0] = 1e-200
    outcome = np.zeros((n, H, D)); outcome[:, :, 0] = 1e200
    kwargs.update(predictions=Forecasts(np.zeros((n, H, D)), spread), outcomes=outcome)
    exceptions, trials = compute_exceptions_and_trials(JudgeInput(**kwargs))
    t = _get(trials, "lv-control", "training", 1)
    assert t["is_exception"] == [True] * 3 and all(math.isfinite(v) and v > 1e307 for v in t["outcome_distance"])
    assert _get(exceptions, "lv-control", "training", 1)["observed"] == 3


# --- code-review-003 (Critical): an honest model must miss 10% whatever the number of quantities -------------------


def _honest(n, d, rng, stated, true=1.0):
    from wmj.judge.types import ClimatologyBin

    mean = np.zeros((n, 1, d))
    bins = (ClimatologyBin(-np.inf, np.inf, np.zeros(d), np.ones(d), 5),)
    return JudgeInput(
        world="w", dt=0.1, natural_cycle_length=None,
        predictions=Forecasts(mean, np.full((n, 1, d), stated)), outcomes=rng.normal(size=(n, 1, d)) * true,
        persistence=Forecasts(mean, np.ones((n, 1, d))), linear=Forecasts(mean, np.ones((n, 1, d))),
        region_labels=tuple(RegionLabel("r", None) for _ in range(n)),
        divergence_curves=(RegionCurve("r", np.array([0.0, 1.0])),),
        climatology=(RegionClimatology("r", bins),), invariant_bins=np.zeros((n, 1), dtype=int),
        tasks=(TaskSpec("t", "control", 0.1, 1),),
        thresholds=Thresholds(Bands(n=n, p=0.1, green=(12, 29), amber_outer=(8, 35)), np.array([1.0] * d), 1.0, 0.5),
    )


@pytest.mark.parametrize("d", [1, 2, 3, 4])
def test_an_honest_model_misses_ten_percent_and_lands_green_at_its_false_alarm_rate_whatever_the_number_of_quantities(d):
    rng = np.random.default_rng(20260825 + d)
    results = [compute_exceptions_and_trials(_honest(200, d, rng, 1.0))[0]["per_task"][0] for _ in range(400)]
    observed = np.array([r["observed"] for r in results])
    assert abs(observed.mean() - 20.0) < 1.0, (d, observed.mean())  # was 38 at d = 2 and 69 at d = 4 under the per-quantity rule
    green = sum(r["band"] == "green" for r in results) / len(results)
    assert 0.94 <= green <= 0.99, (d, green)
    assert sum(r["band"] == "red" for r in results) / len(results) < 0.01


@pytest.mark.parametrize("d", [2, 4])
def test_padded_and_overconfident_models_are_still_separated_at_every_d(d):
    rng = np.random.default_rng(d)
    over = compute_exceptions_and_trials(_honest(200, d, rng, 0.5))[0]["per_task"][0]
    padded = compute_exceptions_and_trials(_honest(200, d, rng, 3.0))[0]["per_task"][0]
    assert over["band"] == "red" and over["observed"] > 100 and over["low_side_sharpness_flag"] is False
    assert padded["band"] == "red" and padded["observed"] < 8 and padded["low_side_sharpness_flag"] is True
