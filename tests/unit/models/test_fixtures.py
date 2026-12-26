"""Tests for wmj.models.fixtures — the four deliberately broken models (models ADR-M4,
TC-MU3-01/02/03 behavioural halves, TC-MU4-01/02, TC-MU1-04).

In plain words: each broken model must be Model A plus exactly one change, and that
change must be exactly the one written in the spec — a quarter-size error bar; a
jittered guess with an error bar widened by the exact amount; "nothing changes"
outside the home region (edges count as home). They must be labelled as test equipment,
use the very same trained network as the registered `direct`, and give the same numbers
for a row whether it is asked alone or inside a batch of 200. These tests run on both
worlds (2-D and 4-D), on real held-out rows and on extreme states, not on toy numbers.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from wmj.harness.training import TrainingRecipe, build_training_data, make_world_context
from wmj.models import direct, fixtures
from wmj.models.base import SeedSource, WorldContext
from wmj.models.direct import (
    DirectModel,
    DirectTrainingError,
    shared_direct_core,
    train_direct,
)
from wmj.models.fixtures import (
    NOISE_SIGMA_FACTOR,
    OVERCONFIDENCE_FACTOR,
    FixtureError,
    FxActionBlind,
    FxBrittle,
    FxHonestRough,
    FxOverconfident,
    hashed_standard_normal,
)
from wmj.models.registry import all_models
from wmj.worlds import lv, pendulum

SEED = 20260825
LV_RECIPE = TrainingRecipe(
    training_trajectories=100, subsample_pairs=2000, kick_pairs=50, heldout_pairs=500,
    gradcheck_pairs=16,
)
PEND_RECIPE = TrainingRecipe(
    training_trajectories=300, subsample_pairs=2000, kick_pairs=60, heldout_pairs=500,
    gradcheck_pairs=16,
)
NAMES = ("fx-overconfident", "fx-honest-rough", "fx-brittle", "fx-action-blind")


def _build(world_name, world, recipe, horizon):
    data = build_training_data(world_name, world, SeedSource(SEED, None), recipe, horizon=horizon)
    ctx = make_world_context(world_name, world)
    models = {n: all_models()[n](ctx, SeedSource(SEED, n), data) for n in NAMES}
    inner = DirectModel(ctx, shared_direct_core(ctx, SeedSource(SEED, "direct"), data))
    return ctx, data, models, inner


@pytest.fixture(scope="module")
def lv_world():
    return _build("lv", lv.WORLD, LV_RECIPE, 100)


@pytest.fixture(scope="module")
def pend_world():
    return _build("pendulum", pendulum.WORLD, PEND_RECIPE, 300)


@pytest.fixture(params=["lv", "pendulum"])
def world(request, lv_world, pend_world):
    return lv_world if request.param == "lv" else pend_world


def _random_rows(ctx, n, seed, *, widen=1.0):
    """States/actions drawn over the training box widened by `widen` (>1 reaches outside)."""
    rng = np.random.default_rng(seed)
    box, act = ctx.training_state_box, ctx.training_action_interval
    mid, half = box.mean(axis=1), (box[:, 1] - box[:, 0]) / 2
    amid, ahalf = act.mean(axis=1), (act[:, 1] - act[:, 0]) / 2
    s = mid + widen * half * rng.uniform(-1, 1, (n, box.shape[0]))
    a = amid + widen * ahalf * rng.uniform(-1, 1, (n, act.shape[0]))
    return s, a


# --- labels (TC-MU4-01) and registration -------------------------------------------------


def test_the_fixtures_are_registered_and_labelled_as_fixtures(world):
    _, _, models, _ = world
    assert set(NAMES) <= set(all_models())
    for name, model in models.items():
        assert model.is_fixture is True
        assert model.is_baseline is False
        assert model.name == name and name.startswith("fx-")
        assert model.stateless is True


def test_the_registered_direct_is_not_a_fixture(world):
    _, _, _, inner = world
    assert inner.is_fixture is False


@pytest.mark.parametrize("cls", [FxOverconfident, FxHonestRough, FxBrittle, FxActionBlind])
def test_every_fixture_says_so_in_its_own_words(cls):
    assert "FIXTURE" in (cls.__doc__ or "")
    assert cls.is_fixture is True
    assert fixtures.__doc__ and "FIXTURES, NEVER FINDINGS" in fixtures.__doc__


# --- TC-MU4-02: the inner network is Model A, bit for bit --------------------------------


def test_the_inner_network_is_bit_identical_to_an_independently_trained_direct(lv_world):
    ctx, data, models, _ = lv_world
    independent = DirectModel(ctx, train_direct(ctx, SeedSource(SEED, "direct"), data))
    s, a = _random_rows(ctx, 300, 1)
    mean_i, spread_i = independent.predict_batch(s, a)
    mean_o, spread_o = models["fx-overconfident"].predict_batch(s, a)
    assert np.array_equal(mean_o, mean_i)
    assert np.array_equal(spread_o, spread_i * OVERCONFIDENCE_FACTOR)
    models["fx-brittle"].reset()  # a new set of rows: fx-brittle's latch is per row (ADR-M4)
    mean_b, spread_b = models["fx-brittle"].predict_batch(s, a)
    inside = np.all(mean_b == mean_i, axis=1)
    assert inside.any() and np.array_equal(spread_b, spread_i)


def test_direct_and_all_the_fixtures_share_one_trained_core(lv_world):
    ctx, data, _, _ = lv_world
    first = shared_direct_core(ctx, SeedSource(SEED, "whatever-name"), data)
    again = shared_direct_core(ctx, SeedSource(SEED, "direct"), data)
    assert first is again
    registered = all_models()["direct"](ctx, SeedSource(SEED, "direct"), data)
    assert registered._net is first


def test_the_cache_retrains_for_a_different_training_object_or_seed(lv_world):
    ctx, data, _, _ = lv_world
    net = shared_direct_core(ctx, SeedSource(SEED, "direct"), data)
    other_seed = shared_direct_core(ctx, SeedSource(SEED + 1, "direct"), data)
    assert other_seed is not net
    s, a = _random_rows(ctx, 20, 2)
    pred = lambda n: DirectModel(ctx, n).predict_batch(s, a)[0]
    assert not np.array_equal(pred(net), pred(other_seed))
    # the one slot now holds the other seed; asking for the first again must retrain, equal bits
    rebuilt = shared_direct_core(ctx, SeedSource(SEED, "direct"), data)
    assert rebuilt is not net
    assert np.array_equal(pred(rebuilt), pred(net))


def test_a_rebuilt_but_equal_training_object_is_retrained_not_trusted(lv_world):
    ctx, _, _, _ = lv_world
    d1 = build_training_data("lv", lv.WORLD, SeedSource(SEED, None), LV_RECIPE, horizon=100)
    n1 = shared_direct_core(ctx, SeedSource(SEED, "direct"), d1)
    d2 = build_training_data("lv", lv.WORLD, SeedSource(SEED, None), LV_RECIPE, horizon=100)
    n2 = shared_direct_core(ctx, SeedSource(SEED, "direct"), d2)
    assert n2 is not n1 and direct._LAST_CORE[0] is d2


def test_the_core_is_keyed_on_the_world_too(lv_world, pend_world):
    ctx_l, data_l, _, _ = lv_world
    ctx_p, data_p, _, _ = pend_world
    a = shared_direct_core(ctx_l, SeedSource(SEED, "direct"), data_l)
    b = shared_direct_core(ctx_p, SeedSource(SEED, "direct"), data_p)
    assert a is not b
    assert direct._LAST_CORE[1][1][0] == "pendulum"


# --- fx-overconfident --------------------------------------------------------------------


def test_overconfident_changes_only_the_error_bar_by_exactly_a_quarter(world):
    ctx, data, models, inner = world
    held = data.heldout_pairs
    extra_s, extra_a = _random_rows(ctx, 400, 3, widen=3.0)
    for s, a in ((held.state, held.action), (extra_s, extra_a)):
        m_in, sp_in = inner.predict_batch(s, a)
        m, sp = models["fx-overconfident"].predict_batch(s, a)
        assert np.array_equal(m, m_in)
        assert np.array_equal(sp, sp_in * 0.25)
        assert OVERCONFIDENCE_FACTOR == 0.25
        assert np.all(sp > 0)


# --- fx-honest-rough ---------------------------------------------------------------------


def test_honest_rough_error_bar_is_the_exact_root_sum_of_squares(world):
    ctx, _data, models, inner = world
    s, a = _random_rows(ctx, 500, 4, widen=2.0)
    _, base = inner.predict_batch(s, a)
    _, sp = models["fx-honest-rough"].predict_batch(s, a)
    assert NOISE_SIGMA_FACTOR == 2.0
    assert np.array_equal(sp, np.sqrt(base**2 + (2.0 * base) ** 2))
    assert np.allclose(sp, base * np.sqrt(5.0), rtol=1e-12)


def test_honest_rough_noise_is_standard_normal_in_units_of_two_error_bars(world):
    ctx, _data, models, inner = world
    s, a = _random_rows(ctx, 20000, 5, widen=1.0)
    m_in, base = inner.predict_batch(s, a)
    m, _ = models["fx-honest-rough"].predict_batch(s, a)
    z = (m - m_in) / (2.0 * base)
    d = z.shape[1]
    assert np.all(np.abs(z.mean(axis=0)) < 0.03)
    assert np.all(np.abs(z.std(axis=0) - 1.0) < 0.03)
    corr = np.corrcoef(z.T)
    assert np.all(np.abs(corr[~np.eye(d, dtype=bool)]) < 0.03)
    # the guess really changed (this is not a disguised copy of Model A)
    assert np.all(np.any(m != m_in, axis=1))
    # a forecast with this error bar is honest: the jittered guess is (Gaussian-ish) within the stated bar
    coverage = np.mean(np.abs(m - m_in) <= 1.96 * np.sqrt(base**2 + (2 * base) ** 2))
    assert 0.95 < coverage <= 1.0


def test_honest_rough_noise_scales_with_the_error_bar_not_with_a_fixed_size(lv_world):
    """Real-regime lesson: error bars here are ~1e-3; a noise of fixed size would swamp them."""
    ctx, _data, models, inner = lv_world
    s, a = _random_rows(ctx, 2000, 6)
    m_in, base = inner.predict_batch(s, a)
    m, _ = models["fx-honest-rough"].predict_batch(s, a)
    assert base.max() < 1.0
    assert np.all(np.abs(m - m_in) <= 12.0 * base + 1e-12)  # sum of 12 uniforms is within ±6 σ_noise


def test_honest_rough_is_a_function_of_the_row_and_the_seed_only(lv_world):
    ctx, data, models, _ = lv_world
    s, a = _random_rows(ctx, 50, 7)
    m1, sp1 = models["fx-honest-rough"].predict_batch(s, a)
    m2, sp2 = models["fx-honest-rough"].predict_batch(s, a)
    assert np.array_equal(m1, m2) and np.array_equal(sp1, sp2)
    # reversed order -> the same row gets the same answer
    m3, _ = models["fx-honest-rough"].predict_batch(s[::-1], a[::-1])
    assert np.array_equal(m3[::-1], m1)
    # a different run seed -> different noise (same network: same data and seed 'direct')
    other = all_models()["fx-honest-rough"](ctx, SeedSource(SEED + 1, "fx-honest-rough"), data)
    m4, _ = other.predict_batch(s, a)
    assert not np.array_equal(m4, m1)
    # ...and the *noise itself* differs, not just the network under it
    inner_a = shared_direct_core(ctx, SeedSource(SEED + 1, "direct"), data)
    z_other = (m4 - DirectModel(ctx, inner_a).predict_batch(s, a)[0]) / (
        2.0 * DirectModel(ctx, inner_a).predict_batch(s, a)[1]
    )
    inner_b = shared_direct_core(ctx, SeedSource(SEED, "direct"), data)
    z_here = (m1 - DirectModel(ctx, inner_b).predict_batch(s, a)[0]) / (
        2.0 * DirectModel(ctx, inner_b).predict_batch(s, a)[1]
    )
    assert not np.allclose(z_other, z_here, atol=1e-6)
    assert abs(np.corrcoef(z_other.ravel(), z_here.ravel())[0, 1]) < 0.3
    # same seed, rebuilt -> identical
    again = all_models()["fx-honest-rough"](ctx, SeedSource(SEED, "fx-honest-rough"), data)
    assert np.array_equal(again.predict_batch(s, a)[0], m1)


def test_hashed_noise_is_batch_size_invariant_and_input_layout_invariant():
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(200, 5))
    full = hashed_standard_normal(rows, 12345, 4)
    for i in (0, 1, 7, 63, 199):
        assert np.array_equal(hashed_standard_normal(rows[i : i + 1], 12345, 4)[0], full[i])
    # memory layouts that hold the same numbers
    assert np.array_equal(hashed_standard_normal(np.asfortranarray(rows), 12345, 4), full)
    wide = np.zeros((200, 10))
    wide[:, ::2] = rows  # a column-strided view of the same numbers
    strided = wide[:, ::2]
    assert not strided.flags["C_CONTIGUOUS"] and np.array_equal(strided, rows)
    assert np.array_equal(hashed_standard_normal(strided, 12345, 4), full)
    reversed_rows = rows[::-1]  # a negative-stride view: row i of it is row 199-i
    assert np.array_equal(hashed_standard_normal(reversed_rows, 12345, 4), full[::-1])
    # other number types give the noise of the same values, not of their raw bytes
    ints = np.arange(30).reshape(10, 3)
    assert np.array_equal(
        hashed_standard_normal(ints, 5, 2), hashed_standard_normal(ints.astype(np.float64), 5, 2)
    )
    f32 = rows.astype(np.float32)
    assert np.array_equal(
        hashed_standard_normal(f32, 5, 2), hashed_standard_normal(f32.astype(np.float64), 5, 2)
    )


def test_hashed_noise_known_answers_pin_the_exact_bits():
    """Changing any step of the hash would silently change every recorded fx-honest-rough
    result (MU-8); these values were produced once and are pinned exactly."""
    rows = np.array([[1.0, 2.0, -0.5], [0.0, 0.0, 0.0], [3.25, -7.5, 1e-3]])
    assert hashed_standard_normal(rows, 1, 2).tolist() == [
        [-0.9428008877453253, -2.143575420712338],
        [1.6829023589716687, 0.6735365380239111],
        [0.950612124876125, 0.9502725667178957],
    ]
    assert hashed_standard_normal(rows, 123456789, 2).tolist() == [
        [0.27356271815904964, -1.3172804733270818],
        [-0.45637518812011635, -0.8420024094152208],
        [0.2907030509169406, 1.4062934494323711],
    ]


def test_hashed_noise_treats_negative_zero_and_zero_alike():
    assert np.array_equal(
        hashed_standard_normal(np.array([[0.0, 1.0]]), 1, 3),
        hashed_standard_normal(np.array([[-0.0, 1.0]]), 1, 3),
    )


def test_noise_reads_the_whole_row_every_state_column_and_every_action_column(lv_world):
    _ctx, _data, models, inner = lv_world
    model = models["fx-honest-rough"]
    s = np.array([[3.0, 2.0]] * 4)
    a = np.zeros((4, 1))
    s[1, 1] += 1e-9  # differs only in the last state column
    s[2, 0] += 1e-9  # differs only in the first state column
    a[3, 0] = 1e-9  # differs only in the action
    m, _ = model.predict_batch(s, a)
    m_in, sp = inner.predict_batch(s, a)
    z = (m - m_in) / (2.0 * sp)
    for i in range(4):
        for j in range(i + 1, 4):  # the rows are 1e-9 apart, the noise must be unrelated
            assert np.max(np.abs(z[i] - z[j])) > 1e-2, (i, j)


def test_hashed_noise_depends_on_the_key_the_row_and_the_column():
    rows = np.array([[1.0, 2.0], [1.0, 2.0000000000000004], [2.0, 1.0]])
    a = hashed_standard_normal(rows, 1, 3)
    b = hashed_standard_normal(rows, 2, 3)
    assert not np.array_equal(a, b)
    assert not np.array_equal(a[0], a[1]) and not np.array_equal(a[0], a[2])
    assert len(set(a[0])) == 3  # the three outputs for one row differ
    assert hashed_standard_normal(rows[:0], 1, 3).shape == (0, 3)


def test_hashed_noise_is_standard_normal_at_scale():
    rows = np.random.default_rng(1).normal(size=(60000, 3))
    z = hashed_standard_normal(rows, 99, 2)
    assert np.all(np.abs(z.mean(axis=0)) < 0.02)
    assert np.all(np.abs(z.std(axis=0) - 1.0) < 0.02)
    assert np.abs(np.corrcoef(z.T)[0, 1]) < 0.02
    assert np.max(np.abs(z)) <= 6.0
    # the tails are approximately normal: ≈4.55% beyond two sigma
    assert abs(np.mean(np.abs(z) > 2.0) - 0.0455) < 0.006


def test_hashed_noise_refuses_non_2d_rows():
    with pytest.raises(FixtureError, match="2-D"):
        hashed_standard_normal(np.zeros(4), 1, 2)


# --- fx-brittle: the four region cases and closed edges ----------------------------------


def _home_mid(ctx):
    return ctx.training_state_box.mean(axis=1), ctx.training_action_interval.mean(axis=1)


def test_brittle_four_cases_inside_both_state_out_action_out_both_out(world):
    ctx, _, models, inner = world
    box, act = ctx.training_state_box, ctx.training_action_interval
    s_in, a_in = _home_mid(ctx)
    s_out = s_in.copy()
    s_out[0] = box[0, 1] + 0.5 * (box[0, 1] - box[0, 0])
    a_out = a_in.copy()
    a_out[0] = act[0, 1] + 0.5 * (act[0, 1] - act[0, 0] or 1.0)
    cases = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])  # (state_out, action_out)
    S = np.stack([s_out if c[0] else s_in for c in cases])
    A = np.stack([a_out if c[1] else a_in for c in cases])
    m_in, sp_in = inner.predict_batch(S, A)
    models["fx-brittle"].reset()
    m, sp = models["fx-brittle"].predict_batch(S, A)
    assert np.array_equal(m[0], m_in[0])  # home: Model A
    for i in (1, 2, 3):  # any one outside: nothing changes
        assert np.array_equal(m[i], S[i])
    assert np.array_equal(sp, sp_in)  # error bar untouched, even where it is wrong
    assert not np.array_equal(m_in[1], S[1])  # (and Model A would have predicted a change)


def test_brittle_edges_are_home_on_both_worlds_and_every_dimension(world):
    ctx, _, models, inner = world
    box, act = ctx.training_state_box, ctx.training_action_interval
    s_mid, a_mid = _home_mid(ctx)
    rows_s, rows_a, expect_home = [], [], []
    for d in range(box.shape[0]):
        for edge in (box[d, 0], box[d, 1]):
            s = s_mid.copy()
            s[d] = edge
            rows_s.append(s); rows_a.append(a_mid); expect_home.append(True)
        for beyond in (np.nextafter(box[d, 0], -np.inf), np.nextafter(box[d, 1], np.inf)):
            s = s_mid.copy()
            s[d] = beyond
            rows_s.append(s); rows_a.append(a_mid); expect_home.append(False)
    for d in range(act.shape[0]):
        for edge in (act[d, 0], act[d, 1]):
            a = a_mid.copy()
            a[d] = edge
            rows_s.append(s_mid); rows_a.append(a); expect_home.append(True)
        for beyond in (np.nextafter(act[d, 0], -np.inf), np.nextafter(act[d, 1], np.inf)):
            a = a_mid.copy()
            a[d] = beyond
            rows_s.append(s_mid); rows_a.append(a); expect_home.append(False)
    S, A, home = np.array(rows_s), np.array(rows_a), np.array(expect_home)
    m_in, _ = inner.predict_batch(S, A)
    models["fx-brittle"].reset()
    m, _ = models["fx-brittle"].predict_batch(S, A)
    assert np.array_equal(m[home], m_in[home])
    assert np.array_equal(m[~home], S[~home])


def test_brittle_at_extreme_states_far_outside_says_nothing_changes(world):
    ctx, _, models, _ = world
    s, a = _random_rows(ctx, 300, 8, widen=6.0)
    models["fx-brittle"].reset()
    m, _ = models["fx-brittle"].predict_batch(s, a)
    box, act = ctx.training_state_box, ctx.training_action_interval
    home = (
        np.all((s >= box[:, 0]) & (s <= box[:, 1]), axis=1)
        & np.all((a >= act[:, 0]) & (a <= act[:, 1]), axis=1)
    )
    assert (~home).sum() > 250 and np.array_equal(m[~home], s[~home])


# --- batch bit-identity (TC-MU1-04) and input refusals -----------------------------------


@pytest.mark.parametrize("n", [1, 2, 7, 64, 200])
def test_every_fixture_batches_bit_identically_on_both_worlds(world, n):
    # TC-MU1-04, compared after the same warm-up (fx-brittle's latch is set by the first call after reset()):
    # reset(), the warm-up call on the same drawn points (predict_batch on all rows; predict per row, each after
    # its own reset()), then the compared call. The warm-up points and the compared rows are drawn separately,
    # so a row latched home can be compared at a state outside the box, and the other way round.
    ctx, _, models, _ = world
    warm, _ = _random_rows(ctx, n, 19, widen=1.5)
    quiet = np.zeros((n, ctx.action_dim))
    s, a = _random_rows(ctx, n, 9, widen=1.5)
    for name, model in models.items():
        model.reset()
        model.predict_batch(warm, quiet)
        means, spreads = model.predict_batch(s, a)
        for i in range(n):
            model.reset()
            model.predict(warm[i], quiet[i])
            p = model.predict(s[i], a[i])
            assert np.array_equal(means[i], p.mean), name
            assert np.array_equal(spreads[i], p.spread), name


def test_predict_hands_back_copies_even_if_the_inner_model_reuses_its_arrays():
    mean, spread = np.array([[0.5, 0.5]]), np.array([[1.0, 1.0]])

    class Reusing:  # an inner model that returns the very same arrays every time
        def predict_batch(self, states, actions):
            return mean, spread

    # overconfident hands the mean through untouched; brittle (at home) hands the spread through
    for cls in (FxOverconfident, FxBrittle):
        p = cls(_stub_ctx(), Reusing()).predict(np.full(2, 0.5), np.zeros(1))
        assert not np.shares_memory(p.mean, mean) and not np.shares_memory(p.spread, spread), cls


def test_predict_returns_copies_and_refuses_batches(lv_world):
    ctx, _, models, _ = lv_world
    s, a = _home_mid(ctx)
    p = models["fx-overconfident"].predict(s, a)
    q = models["fx-overconfident"].predict(s, a)
    assert not np.shares_memory(p.mean, q.mean) and not np.shares_memory(p.spread, q.spread)
    assert np.array_equal(p.mean, q.mean)
    for model in models.values():
        model.reset()
        with pytest.raises(FixtureError, match="predict_batch"):
            model.predict(s[None, :], a[None, :])
        model.reset()


def test_a_non_finite_input_is_refused_not_passed_through(lv_world):
    ctx, _, models, _ = lv_world
    s, a = _random_rows(ctx, 3, 10)
    s[1, 0] = np.nan
    for model in models.values():
        model.reset()
        with pytest.raises(DirectTrainingError, match="finite"):  # refused by Model A, before any fixture rule
            model.predict_batch(s, a)


# --- the fixture's own safety checks and refusals (with a stand-in for Model A) ----------


class _Stub:
    """Stands in for Model A: returns whatever mean and spread it was loaded with."""

    def __init__(self, mean, spread):
        self.mean, self.spread = np.asarray(mean, float), np.asarray(spread, float)

    def predict_batch(self, states, actions):
        n = len(states)
        return np.tile(self.mean, (n, 1)), np.tile(self.spread, (n, 1))


def _stub_ctx(action_dim=1):
    return WorldContext(
        world_name="stub", state_dim=2, action_dim=action_dim,
        training_state_box=np.array([[0.0, 1.0], [0.0, 1.0]]),
        training_action_interval=np.array([[-1.0, 1.0]] * action_dim),
        scale=np.ones(2),
    )


@pytest.mark.parametrize(
    ("cls", "mean", "spread"),
    [
        (FxOverconfident, [0.0, 0.0], [5e-324, 1.0]),  # a quarter of the tiniest number is zero
        (FxOverconfident, [np.nan, 0.0], [1.0, 1.0]),
        (FxOverconfident, [0.0, np.inf], [1.0, 1.0]),
        (FxOverconfident, [0.0, 0.0], [np.inf, 1.0]),
        (FxOverconfident, [0.0, 0.0], [-1.0, 1.0]),
        (FxBrittle, [np.nan, 0.0], [1.0, 1.0]),
        (FxBrittle, [0.0, 0.0], [0.0, 1.0]),
    ],
)
def test_a_fixture_refuses_to_emit_a_non_finite_forecast_or_a_spread_with_no_width(cls, mean, spread):
    model = cls(_stub_ctx(), _Stub(mean, spread))
    with pytest.raises(FixtureError, match="non-finite|no width"):
        model.predict_batch(np.full((3, 2), 0.5), np.zeros((3, 1)))


@pytest.mark.parametrize(
    "bad",
    [1e308, 1e120, 1e-120, 1e-162, 5e-324, np.nextafter(1e-100, 0.0), np.nextafter(1e100, np.inf), 0.0, -1.0, np.nan, np.inf],
)
def test_honest_rough_refuses_an_error_bar_where_the_widening_is_no_longer_exact(bad):
    model = FxHonestRough(_stub_ctx(), _Stub([0.0, 0.0], [bad, 1.0]), key=1)
    with pytest.raises(FixtureError, match="root-sum-of-squares"):
        model.predict_batch(np.full((2, 2), 0.5), np.zeros((2, 1)))


class _PerRow:
    """Stands in for Model A with a different error bar on every row."""

    def __init__(self, spreads):
        self.spreads = np.asarray(spreads, float)

    def predict_batch(self, states, actions):
        return np.zeros_like(self.spreads), self.spreads


@pytest.mark.parametrize("bad_row", [0, 1, 2, 3])
@pytest.mark.parametrize("bad_dim", [0, 1])
def test_honest_rough_refuses_a_batch_if_any_single_row_or_dimension_is_out_of_range(bad_row, bad_dim):
    spreads = np.full((4, 2), 0.01)
    spreads[bad_row, bad_dim] = 1e-120
    model = FxHonestRough(_stub_ctx(), _PerRow(spreads), key=1)
    with pytest.raises(FixtureError, match="root-sum-of-squares"):
        model.predict_batch(np.full((4, 2), 0.5), np.zeros((4, 1)))
    ok = FxHonestRough(_stub_ctx(), _PerRow(np.full((4, 2), 0.01)), key=1)
    assert ok.predict_batch(np.full((4, 2), 0.5), np.zeros((4, 1)))[1].shape == (4, 2)


@pytest.mark.parametrize("good", [1e-100, 1e-6, 1e-3, 1.0, 1e100])
def test_honest_rough_accepts_error_bars_in_range_and_the_widening_is_exact(good):
    model = FxHonestRough(_stub_ctx(), _Stub([0.0, 0.0], [good, 1.0]), key=1)
    _, spread = model.predict_batch(np.full((2, 2), 0.5), np.zeros((2, 1)))
    assert np.allclose(spread[:, 0], good * np.sqrt(5.0), rtol=1e-12)


@pytest.mark.parametrize(
    ("state", "action"),
    [
        (np.zeros((1, 2)), np.zeros((1,))),  # batched state, single action
        (np.zeros(2), np.zeros((1, 1))),  # single state, batched action
        (np.zeros((1, 2)), np.zeros((1, 1))),
        (np.zeros((1, 1, 2)), np.zeros(1)),
    ],
)
def test_predict_refuses_anything_but_one_state_and_one_action(state, action):
    model = FxOverconfident(_stub_ctx(), _Stub([0.0, 0.0], [1.0, 1.0]))
    with pytest.raises(FixtureError, match="predict_batch"):
        model.predict(state, action)


def test_brittle_is_away_if_any_one_of_several_action_dimensions_is_outside():
    ctx = _stub_ctx(action_dim=2)
    model = FxBrittle(ctx, _Stub([9.0, 9.0], [1.0, 1.0]))
    s = np.full((4, 2), 0.5)
    a = np.array([[0.0, 0.0], [1.0, -1.0], [0.0, 1.5], [-1.5, 0.0]])
    mean, spread = model.predict_batch(s, a)
    assert mean[0].tolist() == [9.0, 9.0] and mean[1].tolist() == [9.0, 9.0]  # home (edges count)
    assert mean[2].tolist() == [0.5, 0.5] and mean[3].tolist() == [0.5, 0.5]  # away
    assert np.array_equal(spread, np.ones((4, 2)))


def test_every_fixture_holds_the_very_same_network_as_direct(world):
    _, _, models, inner = world
    for name in NAMES:
        assert models[name]._inner._net is inner._net, name


# --- the noise wiring and the key derivation are pinned (same seed => same recorded numbers, MU-8)


def test_honest_rough_is_exactly_mean_plus_two_bars_times_the_hashed_row_noise():
    ctx = _stub_ctx()
    mean, spread = np.array([0.3, -0.7]), np.array([0.02, 0.5])
    model = FxHonestRough(ctx, _Stub(mean, spread), key=987654321)
    s = np.array([[0.1, 0.2], [0.9, 0.4], [0.5, 0.5]])
    a = np.array([[0.3], [-0.6], [0.0]])
    got_mean, got_spread = model.predict_batch(s, a)
    noise = hashed_standard_normal(np.hstack([s, a]), 987654321, 2)  # states first, then actions
    assert np.array_equal(got_mean, mean + (2.0 * spread) * noise)  # plus, not minus
    assert np.array_equal(got_spread, np.tile(np.sqrt(spread**2 + (2.0 * spread) ** 2), (3, 1)))


def test_the_honest_rough_key_comes_from_the_models_own_noise_seed(lv_world):
    ctx, data, _, _ = lv_world
    for seed in (SEED, SEED + 7):
        model = all_models()["fx-honest-rough"](ctx, SeedSource(seed, "fx-honest-rough"), data)
        expected = int(SeedSource(seed, "fx-honest-rough").rng("noise").integers(0, 2**63 - 1))
        assert model._key == expected
    # different seed -> different key; and not derived from another model's name
    k1 = all_models()["fx-honest-rough"](ctx, SeedSource(SEED, "fx-honest-rough"), data)._key
    k2 = all_models()["fx-honest-rough"](ctx, SeedSource(SEED + 7, "fx-honest-rough"), data)._key
    assert k1 != k2
    assert k1 != int(SeedSource(SEED, "direct").rng("noise").integers(0, 2**63 - 1))
    assert k1 > 2**8  # the full 63-bit range, not a small one


def test_the_core_cache_is_keyed_on_the_worlds_box_scale_and_interval(lv_world):
    ctx, _, _, _ = lv_world
    d = build_training_data("lv", lv.WORLD, SeedSource(SEED, None), LV_RECIPE, horizon=100)
    names = ("world_name", "state_dim", "action_dim", "training_state_box",
             "training_action_interval", "scale")
    for field, value in (
        ("scale", ctx.scale * 2.0),
        ("training_state_box", ctx.training_state_box + 0.5),
        ("training_action_interval", ctx.training_action_interval * 2.0),
    ):
        changed = WorldContext(**{**{n: getattr(ctx, n) for n in names}, field: value})
        first = shared_direct_core(ctx, SeedSource(SEED, "direct"), d)
        assert shared_direct_core(ctx, SeedSource(SEED, "direct"), d) is first  # a real hit
        assert shared_direct_core(changed, SeedSource(SEED, "direct"), d) is not first, field


def test_direct_no_longer_needs_its_own_seed_name_a_recorded_change_a25(lv_world):
    ctx, data, _, _ = lv_world
    unnamed = all_models()["direct"](ctx, SeedSource(SEED, None), data)
    named = all_models()["direct"](ctx, SeedSource(SEED, "direct"), data)
    s, a = _random_rows(ctx, 10, 11)
    assert np.array_equal(unnamed.predict_batch(s, a)[0], named.predict_batch(s, a)[0])


def test_the_range_refusal_message_names_the_range_and_what_was_seen_even_for_non_numbers():
    ctx = _stub_ctx()

    def message(spreads):
        model = FxHonestRough(ctx, _PerRow(np.array([spreads])), key=1)
        with pytest.raises(FixtureError) as err, warnings.catch_warnings():
            warnings.simplefilter("error")  # a stray numpy warning must not mask the refusal
            model.predict_batch(np.full((1, 2), 0.5), np.zeros((1, 1)))
        return str(err.value)

    assert "between 1e-100 and 1e+100" in message([1e-120, 0.5])
    assert "the finite values run 1e-120 to 0.5" in message([1e-120, 0.5])
    assert "some are not finite" not in message([1e-120, 0.5])
    mixed = message([np.nan, 1.0])
    assert "the finite values run 1 to 1" in mixed and "some are not finite" in mixed
    assert "none of them is a finite number" in message([np.nan, np.nan])
    assert "none of them is a finite number" in message([np.inf, -np.inf])


# --- fx-action-blind (P3-C08, TC-MU3-04) ---------------------------------------------------


def test_action_blind_gives_models_a_answer_for_the_null_action_whatever_action_it_is_handed(world):
    ctx, _data, models, inner = world
    s, a = _random_rows(ctx, 300, 12, widen=3.0)
    m_in, sp_in = inner.predict_batch(s, np.zeros_like(a))
    for actions in (a, -a, np.zeros_like(a), np.full_like(a, 7.5)):
        m, sp = models["fx-action-blind"].predict_batch(s, actions)
        assert np.array_equal(m, m_in) and np.array_equal(sp, sp_in)
    # and it is exactly Model A at the null action (the only thing it differs by is the lever)
    m_a, _ = inner.predict_batch(s, np.zeros_like(a))
    assert np.array_equal(models["fx-action-blind"].predict_batch(s, a)[0], m_a)
    # a model that really uses its action does differ from the blind one away from the null action
    m_real, _ = inner.predict_batch(s, a)
    assert not np.array_equal(m_real, m_in)


def test_action_blind_still_refuses_a_malformed_or_non_finite_action(lv_world):
    _ctx, _, models, _ = lv_world
    model = models["fx-action-blind"]
    s = np.full((3, 2), 3.0)
    one_nan = np.zeros((3, 1))
    one_nan[1, 0] = np.nan
    for bad in (np.zeros((3, 2)), np.zeros((2, 1)), np.zeros(3), np.full((3, 1), np.nan), np.full((3, 1), np.inf), one_nan):
        with pytest.raises(FixtureError, match="one finite action row"):
            model.predict_batch(s, bad)
    with pytest.raises(FixtureError, match="one finite action row"):
        model.predict_batch(np.zeros(2), np.zeros((1, 1)))


def test_action_blind_passes_the_inner_states_check_through(lv_world):
    _ctx, _, models, _ = lv_world
    s = np.full((3, 2), 3.0)
    s[1, 0] = np.nan
    with pytest.raises(DirectTrainingError, match="finite"):
        models["fx-action-blind"].predict_batch(s, np.zeros((3, 1)))


def test_action_blind_refuses_states_that_are_not_two_dimensional_even_with_matching_actions(lv_world):
    _, _, models, _ = lv_world
    for states, actions in ((np.zeros(2), np.zeros((2, 1))), (np.zeros((2, 1, 2)), np.zeros((2, 1)))):
        with pytest.raises(FixtureError, match="one finite action row"):
            models["fx-action-blind"].predict_batch(states, actions)


# --- fx-brittle's latch: home or away is decided once per trial (models ADR-M4, design-review-011) ---
#
# In plain words: the brittle test model decides "am I on familiar ground?" once per test run, from the
# state it is handed in the first call after reset() — the harness's warm-up call on the point the run was
# drawn from — and keeps that answer, row by row, until the next reset(). The action is still checked at
# every call. Row i is the same trial in every call, so a call with a different number of rows is refused.


class _Mover:
    """Stands in for Model A: every guess moves each quantity up by `step` (so a rollout walks out of any box)."""

    def __init__(self, step=0.3):
        self.step = step

    def predict_batch(self, states, actions):
        states = np.asarray(states, float)
        return states + self.step, np.ones_like(states)


INSIDE, OUTSIDE = np.array([0.5, 0.5]), np.array([1.5, 0.5])


def test_the_latch_is_set_by_the_first_call_and_later_states_do_not_change_it():
    model = FxBrittle(_stub_ctx(), _Mover())
    model.reset()
    first, _ = model.predict_batch(np.stack([INSIDE, OUTSIDE]), np.zeros((2, 1)))
    assert first[0].tolist() == [0.8, 0.8] and first[1].tolist() == OUTSIDE.tolist()  # home, away
    later, _ = model.predict_batch(np.stack([OUTSIDE, INSIDE]), np.zeros((2, 1)))  # the states swap rows
    assert later[0].tolist() == [1.8, 0.8]  # row 0 was latched home: still Model A, though now outside
    assert later[1].tolist() == INSIDE.tolist()  # row 1 was latched away: still "nothing changes", though inside


def test_the_action_is_still_checked_at_every_call_against_the_latched_state_answer():
    model = FxBrittle(_stub_ctx(), _Mover())
    model.reset()
    model.predict_batch(np.stack([INSIDE, INSIDE]), np.zeros((2, 1)))
    mean, _ = model.predict_batch(np.stack([INSIDE, INSIDE]), np.array([[0.0], [1.5]]))
    assert mean[0].tolist() == [0.8, 0.8] and mean[1].tolist() == INSIDE.tolist()  # an unusual push: away now
    mean, _ = model.predict_batch(np.stack([INSIDE, INSIDE]), np.array([[1.0], [-1.0]]))  # edges count as home
    assert mean.tolist() == [[0.8, 0.8], [0.8, 0.8]]  # and back home once the push is ordinary again


def test_the_first_call_is_judged_on_its_own_state_and_action_too():
    model = FxBrittle(_stub_ctx(), _Mover())
    model.reset()
    mean, _ = model.predict_batch(np.stack([INSIDE, INSIDE]), np.array([[0.0], [2.0]]))
    assert mean[0].tolist() == [0.8, 0.8] and mean[1].tolist() == INSIDE.tolist()
    later, _ = model.predict_batch(np.stack([INSIDE, INSIDE]), np.zeros((2, 1)))
    assert later.tolist() == [[0.8, 0.8], [0.8, 0.8]]  # the action half is not latched: only the state half is


def test_a_call_with_a_different_number_of_rows_is_refused_by_name_with_both_counts():
    model = FxBrittle(_stub_ctx(), _Mover())
    model.reset()
    model.predict_batch(np.full((3, 2), 0.5), np.zeros((3, 1)))
    with pytest.raises(FixtureError, match=r"fx-brittle.*3.*2|fx-brittle.*2.*3"):
        model.predict_batch(np.full((2, 2), 0.5), np.zeros((2, 1)))
    with pytest.raises(FixtureError, match="fx-brittle"):
        model.predict(INSIDE, np.zeros(1))  # one row is a different count too
    model.reset()
    model.predict_batch(np.full((2, 2), 0.5), np.zeros((2, 1)))  # after reset() any count may latch afresh


def test_predict_after_its_own_reset_is_a_one_row_batch_with_its_own_latch():
    model = FxBrittle(_stub_ctx(), _Mover())
    model.reset()
    assert model.predict(INSIDE, np.zeros(1)).mean.tolist() == [0.8, 0.8]
    assert model.predict(OUTSIDE, np.zeros(1)).mean.tolist() == [1.8, 0.8]  # latched home at the first call
    model.reset()
    assert model.predict(OUTSIDE, np.zeros(1)).mean.tolist() == OUTSIDE.tolist()
    assert model.predict(INSIDE, np.zeros(1)).mean.tolist() == INSIDE.tolist()  # latched away


def test_a_fresh_instance_starts_with_no_latch_as_if_just_reset():
    model = FxBrittle(_stub_ctx(), _Mover())
    mean, _ = model.predict_batch(np.stack([OUTSIDE]), np.zeros((1, 1)))
    assert mean.tolist() == [OUTSIDE.tolist()]


def test_a_refused_first_call_latches_nothing():
    class Refusing:
        def __init__(self):
            self.fail = True

        def predict_batch(self, states, actions):
            if self.fail:
                raise FixtureError("inner refused")
            return np.asarray(states, float) + 0.3, np.ones_like(np.asarray(states, float))

    inner = Refusing()
    model = FxBrittle(_stub_ctx(), inner)
    model.reset()
    with pytest.raises(FixtureError, match="inner refused"):
        model.predict_batch(np.stack([OUTSIDE, OUTSIDE, OUTSIDE]), np.zeros((3, 1)))
    inner.fail = False
    mean, _ = model.predict_batch(np.stack([INSIDE, INSIDE]), np.zeros((2, 1)))  # neither the count nor the answer
    assert mean.tolist() == [[0.8, 0.8], [0.8, 0.8]]


def test_a_non_finite_output_on_the_first_call_latches_nothing():
    model = FxBrittle(_stub_ctx(), _Stub([np.nan, 0.0], [1.0, 1.0]))
    model.reset()
    with pytest.raises(FixtureError, match="non-finite"):  # home rows: Model A's non-finite guess is refused
        model.predict_batch(np.stack([INSIDE, INSIDE, INSIDE]), np.zeros((3, 1)))
    model._inner = _Mover()
    mean, _ = model.predict_batch(np.stack([OUTSIDE]), np.zeros((1, 1)))  # neither the count nor the answer kept
    assert mean.tolist() == [OUTSIDE.tolist()]


def test_the_latch_is_closed_on_the_box_edges_like_the_harness_label():
    model = FxBrittle(_stub_ctx(), _Mover())
    model.reset()
    edges = np.array([[0.0, 0.0], [1.0, 1.0], [np.nextafter(1.0, 2.0), 0.5], [np.nextafter(0.0, -1.0), 0.5]])
    mean, _ = model.predict_batch(edges, np.zeros((4, 1)))
    assert np.array_equal(mean[:2], edges[:2] + 0.3) and np.array_equal(mean[2:], edges[2:])


def test_the_latch_holds_its_own_copy_of_the_answer():
    model = FxBrittle(_stub_ctx(), _Mover())
    model.reset()
    states = np.stack([INSIDE, OUTSIDE])
    model.predict_batch(states, np.zeros((2, 1)))
    states[:] = OUTSIDE  # the caller reuses its array: the latch must not move with it
    mean, _ = model.predict_batch(np.stack([INSIDE, INSIDE]), np.zeros((2, 1)))
    assert mean[0].tolist() == [0.8, 0.8] and mean[1].tolist() == INSIDE.tolist()


# --- TC-MU1-03: reset() clears the latch --------------------------------------------------------------


def test_tc_mu1_03_after_reset_a_trial_drawn_inside_is_not_away_because_the_previous_trial_was():
    model = FxBrittle(_stub_ctx(), _Mover())
    model.reset()
    model.predict(OUTSIDE, np.zeros(1))  # trial 1, drawn outside: latched away
    assert model.predict(INSIDE, np.zeros(1)).mean.tolist() == INSIDE.tolist()
    model.reset()
    model.predict(INSIDE, np.zeros(1))  # trial 2, drawn inside
    assert model.predict(INSIDE, np.zeros(1)).mean.tolist() == [0.8, 0.8]  # home, not trial 1's "away"


def test_tc_mu1_03_a_second_rollout_after_reset_matches_a_fresh_instance_on_both_paths():
    from wmj.harness.trials import roll_out

    ctx = _stub_ctx()
    rng = np.random.default_rng(4)
    warm1, warm2 = rng.uniform(1.0, 2.0, (5, 2)), rng.uniform(0.0, 1.0, (5, 2))  # trial set 1 all away, 2 all home
    kicks1 = rng.uniform(-1.5, 1.5, (5, 6, 1))
    kicks2 = rng.uniform(-1.0, 1.0, (5, 6, 1))
    used = FxBrittle(ctx, _Mover(0.05))
    roll_out(used, warm1, warm1, kicks1)
    second = roll_out(used, warm2, warm2, kicks2)
    fresh = roll_out(FxBrittle(ctx, _Mover(0.05)), warm2, warm2, kicks2)
    assert all(np.array_equal(x, y) for x, y in zip(second, fresh))
    assert np.array_equal(second[0][:, 0], warm2 + 0.05)  # and that answer is "home"

    class PerTrial(FxBrittle):  # the same fixture rolled out trial by trial (the stateful path)
        stateless = False

    used = PerTrial(ctx, _Mover(0.05))
    roll_out(used, warm1, warm1, kicks1)
    assert all(np.array_equal(x, y) for x, y in zip(roll_out(used, warm2, warm2, kicks2), fresh))


# --- TC-MU3-06: a familiar trial that drifts out of the box stays "at home" ---------------------------


def test_tc_mu3_06_a_home_trial_whose_rollout_leaves_the_box_keeps_being_predicted_at_home():
    from wmj.harness.trials import roll_out

    ctx = _stub_ctx()
    warm = np.array([[0.5, 0.5], [0.9, 0.1]])  # drawn inside the box
    starts = warm + 0.3
    kicks = np.zeros((2, 8, 1))
    kicks[1, 5, 0] = 1.7  # an unusual push at step 6 of trial 1 only
    means, _ = roll_out(FxBrittle(ctx, _Mover()), warm, starts, kicks)
    expected, state = np.empty_like(means), starts.copy()
    for step in range(8):  # Model A all the way, fed its own guesses: it walks out of the box
        state = state + 0.3
        expected[:, step] = state
    assert np.all(means[:, -1] > 1.0)  # the rollout really has left the box
    assert np.array_equal(means[0], expected[0])  # trial 0: at home for the whole trial
    assert np.array_equal(means[1, :5], expected[1, :5])  # trial 1: at home until its unusual push...
    assert np.array_equal(means[1, 5], means[1, 4])  # ...where it says "nothing changes" for that step...
    assert np.array_equal(means[1, 6], means[1, 5] + 0.3)  # ...and is at home again after it


def test_tc_mu3_06_a_mutation_that_retests_the_box_on_every_input_fails_this_case():
    from wmj.harness.trials import roll_out

    class PerCall(FxBrittle):  # the old rule, re-taken from every input state
        def reset(self):
            pass

        def _corrupt(self, states, actions, mean, spread):
            box, interval = self._ctx.training_state_box, self._ctx.training_action_interval
            home = (np.all(states >= box[:, 0], axis=1) & np.all(states <= box[:, 1], axis=1)
                    & np.all(actions >= interval[:, 0], axis=1) & np.all(actions <= interval[:, 1], axis=1))
            return np.where(home[:, None], mean, states), spread

    ctx = _stub_ctx()
    warm = np.array([[0.5, 0.5]])
    kicks = np.zeros((1, 8, 1))
    latched, _ = roll_out(FxBrittle(ctx, _Mover()), warm, warm + 0.3, kicks)
    mutated, _ = roll_out(PerCall(ctx, _Mover()), warm, warm + 0.3, kicks)
    assert not np.array_equal(latched, mutated)  # the case can tell the two rules apart
