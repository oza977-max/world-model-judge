"""Tests for wmj.harness.derive_thresholds — JU-11 bands, derived not chosen.

The bands come from the exact binomial CDF for Bin(200, 0.10) (judge ADR-J4):
green = the widest central region whose each tail is <= 2.5% -> [12, 29];
amber-outer = each tail <= 0.05% -> [8, 35]; red beyond. These integers are
*computed* here and asserted against the spec's pinned values, so the
derivation — not a hardcoded table — is what is tested (JU-11).

In plain words: these tests check that the pass/fail bands are computed from the exact binomial arithmetic rather than chosen by eye; that the hedge alarm is set at the range a do-nothing forecast would honestly need one step ahead on the training trajectories (about 2.6× the home-start figure for the pendulum, about 1× for predator-prey); that the two climatology marks are the measured D21 values; that the committed file matches the code; and that writing it can never leave a half-written file.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from wmj.harness.derive_thresholds import (
    ACTIVITY_THRESHOLD,
    AGREEMENT_THRESHOLD,
    binomial_bands,
    build_thresholds,
    sharpness_hedge_threshold,
    write_thresholds,
)


def test_binomial_bands_reproduce_the_spec_pinned_boundaries():
    bands = binomial_bands(n=200, p=0.10)
    assert bands["green"] == [12, 29]
    assert bands["amber_outer"] == [8, 35]
    assert bands["n"] == 200 and bands["p"] == 0.10


def test_binomial_band_outside_probabilities_meet_the_declared_bounds():
    bands = binomial_bands(n=200, p=0.10)
    # JU-8 per-band false-alarm bounds: green <= 5%, amber <= 0.1%.
    assert bands["green_outside_prob"] < 0.05
    assert bands["amber_outside_prob"] < 0.001
    # And the spec's stated figures, to 3 sig figs.
    assert round(bands["green_outside_prob"], 4) == 0.0331
    assert round(bands["amber_outside_prob"], 4) == 0.0009


def test_green_is_strictly_inside_amber():
    bands = binomial_bands(n=200, p=0.10)
    g_lo, g_hi = bands["green"]
    a_lo, a_hi = bands["amber_outer"]
    assert a_lo < g_lo <= g_hi < a_hi


def test_sharpness_hedge_threshold_is_the_90_percent_range_of_doing_nothing_one_step_ahead():
    """Owner decision 2026-12-26 (P6-C02c): 2 x 1.6449 x the RMS one-step change of each quantity, over every step
    of every trajectory given. Built here by hand on trajectories whose changes are known exactly."""
    states = np.zeros((2, 4, 2))  # two trajectories, three steps each, two quantities
    states[0, :, 0] = [0.0, 1.0, 2.0, 3.0]  # changes 1, 1, 1
    states[1, :, 0] = [0.0, -1.0, -2.0, -3.0]  # changes -1, -1, -1: the sign does not matter
    states[0, :, 1] = [5.0, 5.0, 8.0, 8.0]  # changes 0, 3, 0
    states[1, :, 1] = [1.0, 1.0, 1.0, 1.0]  # changes 0, 0, 0
    got = sharpness_hedge_threshold(states)
    assert got.shape == (2,)
    assert got[0] == 2.0 * 1.6449 * 1.0
    assert got[1] == pytest.approx(2.0 * 1.6449 * np.sqrt(9.0 / 6.0), rel=1e-15)


def test_sharpness_hedge_threshold_uses_the_judges_own_90_percent_multiplier():
    from wmj.judge._normal import Z_90

    states = np.cumsum(np.ones((1, 3, 1)), axis=1)
    assert sharpness_hedge_threshold(states)[0] == 2.0 * Z_90


@pytest.mark.parametrize("bad", [np.zeros((3, 2)), np.zeros((2, 1, 2)), np.full((1, 3, 1), np.nan)])
def test_sharpness_hedge_threshold_refuses_what_has_no_one_step_change(bad):
    with pytest.raises(ValueError):
        sharpness_hedge_threshold(bad)


def test_the_hedge_threshold_is_derived_from_the_training_trajectories_at_the_pre_registered_seed():
    """The same data the models learn from: `build_training_data` at the recipe's run seed and counts, every step of
    every training trajectory (no model involved). Recomputed here independently of the module's own cache."""
    from pathlib import Path

    from wmj.harness.prereg import parse_run_seed
    from wmj.harness.training import build_training_data, parse_training_recipe
    from wmj.models.base import SeedSource
    from wmj.worlds import lv, pendulum

    text = (Path(__file__).resolve().parents[3] / "prereg" / "recipe.md").read_text(encoding="utf-8")
    seed, recipe = parse_run_seed(text), parse_training_recipe(text)
    built = build_thresholds()["sharpness_hedge_threshold"]
    for name, world in (("lv", lv.WORLD), ("pendulum", pendulum.WORLD)):
        states = build_training_data(name, world, SeedSource(seed, None), recipe).states
        change = np.diff(states, axis=1).reshape(-1, world.d)
        expected = 2.0 * 1.6449 * np.sqrt(np.mean(change**2, axis=0))
        assert built[name] == expected.tolist(), name
        # the old rule (one scale-width) was inert at step 1; the new one is far tighter than the scale
        assert np.all(np.asarray(built[name]) < 0.1 * world.scale), name


def test_the_do_nothing_baseline_sits_just_inside_the_hedge_line_and_is_never_flagged():
    """Persistence states "give or take how much things usually change" (the sample std of the same training
    changes whose RMS sets the threshold), so its range sits on the hedge line by construction, a hair inside it:
    the two differ only by the average drift and the n - 1 divisor. Compared exactly as the judge compares it
    (scale-divided, mean over trials and quantities, strict `>`), it is not flagged; the pendulum's margin is
    about 2 parts in 10^10 (review pass 3, B-2; backlog A50 item 9). If a recipe change ever tips it over, this
    test says so before a run does."""
    from pathlib import Path

    from wmj.harness.prereg import parse_run_seed
    from wmj.harness.training import build_training_data, parse_training_recipe
    from wmj.harness.trials import judge_thresholds
    from wmj.judge._normal import Z_90
    from wmj.models.base import SeedSource
    from wmj.models.baselines import fit_persistence_spread
    from wmj.worlds import lv, pendulum

    text = (Path(__file__).resolve().parents[3] / "prereg" / "recipe.md").read_text(encoding="utf-8")
    seed, recipe = parse_run_seed(text), parse_training_recipe(text)
    raw = json.loads((Path(__file__).resolve().parents[3] / "prereg" / "thresholds.json").read_text(encoding="utf-8"))
    for name, world in (("lv", lv.WORLD), ("pendulum", pendulum.WORLD)):
        scale = np.asarray(world.scale, dtype=float)
        spread = np.tile(np.asarray(fit_persistence_spread(build_training_data(name, world, SeedSource(seed, None), recipe))), (200, 1)) / scale
        width = float(np.mean(2.0 * Z_90 * spread))
        line = float(np.mean(judge_thresholds(raw, name, scale).sharpness_hedge_threshold))
        assert width <= line, name  # the judge flags only `width > line`
        assert width / line > 0.99999, name  # on the line by construction, not by luck of the draw


def test_the_agreement_mark_is_the_measured_d21_value_per_world():
    # D21: 1.10 x the largest of 100 perfect-model scores, rounded up (pendulum); predator-prey is inert at 1.0
    assert AGREEMENT_THRESHOLD == {"lv": 1.0, "pendulum": 1.63}


def test_the_movement_mark_is_the_measured_d21_activity_value_per_world():
    # D21 movement check: 0.90 x the smallest of 100 honest scores, rounded down (pendulum; build/measurements/
    # d21-activity-mark.md); predator-prey has no switch step anywhere, so its 1.0 is inert
    assert ACTIVITY_THRESHOLD == {"lv": 1.0, "pendulum": 0.89}


def test_build_thresholds_has_both_worlds_and_the_bands():
    t = build_thresholds()
    assert t["bands"]["green"] == [12, 29]
    assert set(t["sharpness_hedge_threshold"]) == {"lv", "pendulum"}
    assert [len(t["sharpness_hedge_threshold"][w]) for w in ("lv", "pendulum")] == [2, 4]
    assert t["agreement_threshold"] == {"lv": 1.0, "pendulum": 1.63}
    assert t["activity_threshold"] == {"lv": 1.0, "pendulum": 0.89}
    assert set(t) == {"bands", "sharpness_hedge_threshold", "agreement_threshold", "activity_threshold"}


def test_write_thresholds_is_byte_reproducible(tmp_path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    write_thresholds(a)
    write_thresholds(b)
    assert a.read_bytes() == b.read_bytes()
    # and it is valid JSON with the bands
    loaded = json.loads(a.read_text())
    assert loaded["bands"]["amber_outer"] == [8, 35]


# --- review code-review-002 ---------------------------------------------------------------------


def test_the_committed_thresholds_file_is_exactly_what_the_code_derives():
    """prereg/thresholds.json is committed before judging; if it drifts from the derivation
    (a hand edit, or a change to a world's scale vector) the pre-registration would certify
    numbers the code no longer produces."""
    from pathlib import Path

    from wmj.harness.serialize import canonical_serialize

    committed = Path(__file__).resolve().parents[3] / "prereg" / "thresholds.json"
    assert canonical_serialize(build_thresholds()) == committed.read_bytes()


def test_writing_thresholds_is_atomic_a_failed_write_leaves_the_old_file_and_no_scratch(tmp_path, monkeypatch):
    from wmj.harness import derive_thresholds as dt

    target = tmp_path / "prereg" / "thresholds.json"
    write_thresholds(target)
    good = target.read_bytes()
    assert not list(target.parent.glob("*.tmp"))  # no scratch file is left behind on success

    def boom():
        raise RuntimeError("crash while computing")

    monkeypatch.setattr(dt, "build_thresholds", boom)
    try:
        write_thresholds(target)
    except RuntimeError:
        pass
    assert target.read_bytes() == good and not list(target.parent.glob("*.tmp"))
    monkeypatch.undo()

    def crash_on_swap(self, other):
        raise OSError("disk full")

    monkeypatch.setattr(type(target), "replace", crash_on_swap)
    try:
        write_thresholds(target)
    except OSError:
        pass
    monkeypatch.undo()
    assert target.read_bytes() == good  # the live file was never half-written


def test_editing_the_built_thresholds_never_changes_the_module_constant():
    """Found in P6-C01b's full suite: a test deleted a world from the built object and, because the module's own
    table was handed out, every later run saw that world's agreement mark missing."""
    from wmj.harness import derive_thresholds

    before = dict(derive_thresholds.AGREEMENT_THRESHOLD)
    built = derive_thresholds.build_thresholds()
    del built["agreement_threshold"]["pendulum"]
    built["agreement_threshold"]["lv"] = 99.0
    assert derive_thresholds.AGREEMENT_THRESHOLD == before
    assert derive_thresholds.build_thresholds()["agreement_threshold"] == before


def test_editing_the_built_thresholds_never_changes_the_movement_mark_or_the_hedge_widths():
    from wmj.harness import derive_thresholds

    marks = dict(derive_thresholds.ACTIVITY_THRESHOLD)
    widths = derive_thresholds.build_thresholds()["sharpness_hedge_threshold"]
    built = derive_thresholds.build_thresholds()
    del built["activity_threshold"]["pendulum"]
    built["sharpness_hedge_threshold"]["lv"][0] = 99.0
    del built["sharpness_hedge_threshold"]["pendulum"]
    assert derive_thresholds.ACTIVITY_THRESHOLD == marks
    again = derive_thresholds.build_thresholds()
    assert again["activity_threshold"] == marks and again["sharpness_hedge_threshold"] == widths
