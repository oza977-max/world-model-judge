"""Tests for wmj.harness.kicks — seeded kicks per world, region and purpose.

In plain words: every part of the pipeline gets its kicks through one
helper. These tests call it directly for each of the three purposes and
check it draws each rollout from its own named seed stream, at the
world's own kick rate and trained kick size, and refuses a purpose it
does not know (cross-cutting ADR-002 rule 2, worlds ADR-W2).
"""

from __future__ import annotations

import numpy as np
import pytest

from wmj.harness.kicks import KICK_PURPOSES, KickPurposeError, seeded_kick_sequences
from wmj.models.base import SeedSource
from wmj.worlds import lv, pendulum
from wmj.worlds.actions import kick_sequence, step_probability

SEEDS = SeedSource(run_seed=20260825, my_name=None)


@pytest.mark.parametrize("purpose", KICK_PURPOSES)
@pytest.mark.parametrize(("name", "module", "band"), [("lv", lv, "in"), ("pendulum", pendulum, "out")])
def test_each_rollout_draws_from_its_own_named_stream(purpose, name, module, band):
    kicks = seeded_kick_sequences(SEEDS, name, module.WORLD, "training", band, purpose, 3, 50)
    assert kicks.shape == (3, 50, 1)
    p = step_probability(module.KICK_RATE_PER_S, module.DT)
    umax = float(module.regions().training_action_interval[0, 1])
    forced = purpose in ("eval-kicks", "benchmark-kicks") and band == "out"  # the step-1 kick (ADR-W2)
    for i in range(3):
        expected = kick_sequence(
            SEEDS.rng_for(name, "training", purpose, str(i)), horizon=50, p_step=p, band=band, umax=umax,
            force_first=forced,
        )
        assert np.array_equal(kicks[i], expected)


def test_the_three_purposes_give_different_kicks():
    a, b, c = (
        seeded_kick_sequences(SEEDS, "lv", lv.WORLD, "training", "in", p, 2, 2000)
        for p in KICK_PURPOSES
    )
    assert not np.array_equal(a, b) and not np.array_equal(b, c) and not np.array_equal(a, c)


def test_an_unknown_purpose_is_refused():
    with pytest.raises(KickPurposeError, match="ADR-002"):
        seeded_kick_sequences(SEEDS, "lv", lv.WORLD, "training", "in", "train-starts", 1, 10)


def test_zero_rollouts_give_an_empty_array_of_the_right_shape():
    assert seeded_kick_sequences(SEEDS, "lv", lv.WORLD, "training", "in", "eval-kicks", 0, 10).shape == (0, 10, 1)


@pytest.mark.parametrize(("n", "horizon"), [(-1, 10), (2, -1), (True, 10), (0, -5)])
def test_impossible_counts_or_horizons_are_refused(n, horizon):
    with pytest.raises(KickPurposeError, match="ADR-W2"):
        seeded_kick_sequences(SEEDS, "lv", lv.WORLD, "training", "in", "eval-kicks", n, horizon)


def test_numpy_integer_counts_and_horizons_are_accepted():
    kicks = seeded_kick_sequences(
        SEEDS, "lv", lv.WORLD, "training", "in", "eval-kicks", np.int64(2), np.int64(5)
    )
    assert kicks.shape == (2, 5, 1)


# --- the forced step-1 kick: who gets it (worlds ADR-W2/W3, design-review-011, TC-MU3-05) ---
#
# In plain words: evaluation trials and benchmark starts that use the big-push band get a big
# push at step 1; nothing else does — not the training data, and not the trained-band regions.


@pytest.mark.parametrize(("name", "module"), [("lv", lv), ("pendulum", pendulum)])
@pytest.mark.parametrize("purpose", KICK_PURPOSES)
@pytest.mark.parametrize("band", ["in", "out"])
def test_the_step_1_kick_is_forced_exactly_for_evaluation_and_benchmark_kicks_in_the_out_band(name, module, purpose, band):
    n, horizon = 50, 40
    kicks = seeded_kick_sequences(SEEDS, name, module.WORLD, "out-large-action", band, purpose, n, horizon)
    p = step_probability(module.KICK_RATE_PER_S, module.DT)
    umax = float(module.regions().training_action_interval[0, 1])
    plain = np.stack([
        kick_sequence(SEEDS.rng_for(name, "out-large-action", purpose, str(i)), horizon=horizon, p_step=p, band=band, umax=umax)
        for i in range(n)
    ])
    assert np.array_equal(kicks[:, 1:], plain[:, 1:])  # every later step exactly as before
    if purpose != "train-kicks" and band == "out":
        assert np.all(np.abs(kicks[:, 0, 0]) > umax) and np.all(np.abs(kicks[:, 0, 0]) <= 2 * umax)
        assert not np.array_equal(kicks[:, 0], plain[:, 0])  # the rule really changed something
    else:
        assert np.array_equal(kicks, plain)  # training kicks and the trained band are untouched


def test_a_forced_kick_on_a_sequence_with_no_steps_is_refused_but_no_rollouts_is_fine():
    from wmj.worlds.actions import KickSpecError

    with pytest.raises(KickSpecError, match="step 1"):
        seeded_kick_sequences(SEEDS, "lv", lv.WORLD, "out-large-action", "out", "eval-kicks", 2, 0)
    assert seeded_kick_sequences(SEEDS, "lv", lv.WORLD, "out-large-action", "out", "eval-kicks", 0, 0).shape == (0, 0, 1)
    assert seeded_kick_sequences(SEEDS, "lv", lv.WORLD, "out-large-action", "out", "train-kicks", 2, 0).shape == (2, 0, 1)
