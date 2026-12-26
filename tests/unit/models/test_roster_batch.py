"""TC-MU1-04 over the whole registered roster (models ADR-M1, design-review-010).

In plain words: every model that says it has no memory between steps must give, row
for row, exactly the numbers it gives one at a time — for n = 1, 2, 7, 64 and 200 —
and every model that remembers (linear) must say so and never be batched. This walks
the real registry, so a new model that forgets the rule is caught without anyone
remembering to add a test for it.
"""

from __future__ import annotations

import numpy as np
import pytest

import wmj.models.baselines
import wmj.models.direct
import wmj.models.ensemble
import wmj.models.fixtures  # noqa: F401
from wmj.harness.training import TrainingRecipe, build_training_data, make_world_context
from wmj.models.base import SeedSource
from wmj.models.registry import all_models
from wmj.worlds import lv, pendulum

SEED = 20260825
RECIPE = TrainingRecipe(
    training_trajectories=100, subsample_pairs=1500, kick_pairs=40, heldout_pairs=300,
    gradcheck_pairs=16,
)


@pytest.fixture(scope="module")
def roster():
    data = build_training_data("lv", lv.WORLD, SeedSource(SEED, None), RECIPE, horizon=100)
    ctx = make_world_context("lv", lv.WORLD)
    built = {name: factory(ctx, SeedSource(SEED, name), data) for name, factory in all_models().items()}
    return data, built


def _batched_and_one_at_a_time(model, warm, s, a):
    """TC-MU1-04 after the same warm-up (models ADR-M1/M4): `reset()`, the warm-up call on the same drawn points
    (`predict_batch` on all rows; `predict` per row, each after its own `reset()`), then the compared call.

    `fx-brittle` decides home or away once per trial, in the first call after `reset()`, so the two paths are
    compared after the same first call; for every other stateless model the warm-up changes nothing.
    Returns `((batched means, one-at-a-time means), (batched spreads, one-at-a-time spreads))`."""
    quiet = np.zeros((len(warm), a.shape[1]))
    model.reset()
    model.predict_batch(warm, quiet)
    means, spreads = model.predict_batch(s, a)
    one_means, one_spreads = [], []
    for i in range(len(s)):
        model.reset()
        model.predict(warm[i], quiet[i])
        p = model.predict(s[i], a[i])
        one_means.append(p.mean)
        one_spreads.append(p.spread)
    return (means, one_means), (spreads, one_spreads)


EIGHT = {"persistence", "linear", "direct", "ensemble", "fx-overconfident", "fx-honest-rough", "fx-brittle", "fx-action-blind"}


def test_the_registry_holds_exactly_the_eight_canonical_models():
    """models spec §4 pins the eight names as join keys: a stray ninth model or a renamed one is caught here."""
    assert set(all_models()) == EIGHT


def test_every_registered_model_names_itself_by_its_registry_key_and_says_what_it_is(roster):
    _, built = roster
    for key, model in built.items():
        assert model.name == key, key  # check_prereg and the baseline extraction key on model.name
        assert type(model.is_fixture) is bool and type(model.is_baseline) is bool
        assert model.is_fixture is key.startswith("fx-"), key
        assert model.is_baseline is (key in {"persistence", "linear"}), key


def test_every_registered_model_declares_whether_it_is_stateless(roster):
    _, built = roster
    for name, model in built.items():
        assert isinstance(model.stateless, bool), name
    assert built["linear"].stateless is False
    assert all(built[n].stateless for n in ("persistence", "direct", "ensemble"))


@pytest.mark.parametrize("n", [1, 2, 7, 64, 200])
def test_tc_mu1_04_every_stateless_model_batches_bit_identically(roster, n):
    data, built = roster
    held = data.heldout_pairs
    s, a = np.resize(held.state, (n, 2)), np.resize(held.action, (n, 1))
    warm = np.resize(held.state[::-1], (n, 2))  # the warm-up points: different rows from the compared ones
    checked = []
    for name, model in built.items():
        if not model.stateless:
            assert not hasattr(model, "predict_batch"), f"{name} remembers state but offers predict_batch"
            continue
        means, spreads = _batched_and_one_at_a_time(model, warm, s, a)
        for i, p in enumerate(spreads[1]):
            assert np.array_equal(means[0][i], means[1][i]) and np.array_equal(spreads[0][i], p), name
        checked.append(name)
    assert set(checked) >= {"persistence", "direct", "ensemble"}


def test_the_stateful_baseline_is_never_batchable_and_resets_cleanly(roster):
    _, built = roster
    linear = built["linear"]
    first = linear.predict(np.array([3.0, 2.0]), np.zeros(1))
    second = linear.predict(np.array([3.1, 2.1]), np.zeros(1))
    assert not np.array_equal(first.mean, second.mean)
    linear.reset()
    again = linear.predict(np.array([3.0, 2.0]), np.zeros(1))
    assert np.array_equal(first.mean, again.mean)


PEND_RECIPE = TrainingRecipe(
    training_trajectories=300, subsample_pairs=1000, kick_pairs=40, heldout_pairs=300, gradcheck_pairs=16,
)


@pytest.fixture(scope="module")
def pend_roster():
    data = build_training_data("pendulum", pendulum.WORLD, SeedSource(SEED, None), PEND_RECIPE, horizon=300)
    ctx = make_world_context("pendulum", pendulum.WORLD)
    return data, {n: f(ctx, SeedSource(SEED, n), data) for n, f in all_models().items()}


@pytest.mark.parametrize("n", [1, 2, 7, 64, 200])
def test_tc_mu1_04_holds_on_the_four_dimensional_pendulum_too(pend_roster, n):
    data, built = pend_roster
    held = data.heldout_pairs
    s, a = np.resize(held.state, (n, 4)), np.resize(held.action, (n, 1))
    warm = np.resize(held.state[::-1], (n, 4))
    checked = []
    for name, model in built.items():
        if not model.stateless:
            assert not hasattr(model, "predict_batch"), name
            continue
        means, spreads = _batched_and_one_at_a_time(model, warm, s, a)
        for i, p in enumerate(spreads[1]):
            assert np.array_equal(means[0][i], means[1][i]) and np.array_equal(spreads[0][i], p), name
        checked.append(name)
    assert set(checked) == EIGHT - {"linear"}
