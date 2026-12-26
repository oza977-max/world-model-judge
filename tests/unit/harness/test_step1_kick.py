"""TC-MU3-05 — every action-axis evaluation trial pulls an unusual lever at step 1 (worlds ADR-W2/W3/W4).

In plain words: step 1 is the one step whose error bar is graded (owner decision D22), so in the
big-push test region (`out-large-action`) every test run must begin with a big push, or the region's
one-step grades would be about steps with no push at all. Before this rule only 3 of 200
(predator–prey) and 0 of 200 (pendulum) such runs had one. These tests check, at the pre-registered run
seed and the real sizes (200 trials, 64 benchmark starts, the full horizon), that:

- (a) every one of the region's 200 evaluation trials has a kick bigger than anything trained on at
  step 1, in both worlds, and is therefore labelled "action";
- (b) every later step, and every trial of every other region and of the training data, carries exactly
  the kick it carried before the rule, with no extra random numbers drawn;
- (c) `fx-brittle`, wrapped round an honest stand-in core (never the trained `direct` network), lands red
  at step 1 in that region, and green at home;
- (d) the divergence benchmark's 64 starts in that region get the same forced kick from their own draws,
  and each start's perturbed twin gets the identical sequence.

The trials are built by the harness's own functions (`build_world_trials`, `build_divergence_artefact`),
so the wiring is checked, not a copy of it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.unit.harness._standin import HonestStandInCore, small_config, small_thresholds
from wmj.harness import benchmarks, trials
from wmj.harness.benchmarks import benchmark_kicks, build_divergence_artefact, declared_regions
from wmj.harness.prereg import parse_run_seed
from wmj.harness.training import build_training_data
from wmj.models.base import SeedSource
from wmj.models.baselines import linear_factory, persistence_factory
from wmj.models.fixtures import FxBrittle
from wmj.worlds.actions import kick_sequence, step_probability

REPO = Path(__file__).resolve().parents[3]
RUN_SEED = parse_run_seed((REPO / "prereg" / "recipe.md").read_text(encoding="utf-8"))
N_EVAL, N_BENCH = 200, 64
WORLDS = ("lv", "pendulum")
ACTION_REGION = "out-large-action"


def _umax(world) -> float:
    return float(world.regions().training_action_interval[0, 1])


def _unforced(world_name, world, region, band, purpose, n, horizon, seed=RUN_SEED):
    """The kicks exactly as they were before the rule: the same streams, `force_first=False`."""
    seeds = SeedSource(seed, None)
    p = step_probability(world.kick_rate_per_s, world.dt)
    return np.stack([
        kick_sequence(seeds.rng_for(world_name, region, purpose, str(i)), horizon=horizon, p_step=p, band=band,
                      umax=_umax(world))
        for i in range(n)
    ])


def _horizon(world) -> int:
    return max(int(t.horizon) for t in world.tasks())


@pytest.fixture(scope="module", params=WORLDS)
def real_trials(request):
    """One world's shared exam at the run seed and the real trial count and horizon (small everything else)."""
    name = request.param
    world = trials.WORLDS[name]
    config = small_config(run_seed=RUN_SEED, n_trials=N_EVAL, horizon=_horizon(world))
    return name, world, trials.build_world_trials(name, world, config)


def test_the_run_seed_is_the_pre_registered_one():
    assert RUN_SEED == 20260825


def test_tc_mu3_05_a_every_action_axis_trial_is_kicked_out_of_range_at_step_1(real_trials):
    name, world, shared = real_trials
    u1 = shared.kicks[ACTION_REGION][:, 0, 0]
    assert u1.shape == (N_EVAL,)
    assert int(np.sum(np.abs(u1) > _umax(world))) == N_EVAL  # 200 of 200
    assert np.all(np.abs(u1) <= 2.0 * _umax(world))  # still the out band, (umax, 2·umax]
    assert {label.axis for label in shared.labels[ACTION_REGION]} == {"action"}  # by construction (ADR-W4)
    # before the rule, at this seed, almost none were (A49 item 3: 3 of 200 and 0 of 200)
    before = _unforced(name, world, ACTION_REGION, "out", "eval-kicks", N_EVAL, 1)[:, 0, 0]
    assert int(np.sum(np.abs(before) > _umax(world))) == {"lv": 3, "pendulum": 0}[name]


def test_tc_mu3_05_b_later_steps_and_every_other_region_are_unchanged(real_trials):
    name, world, shared = real_trials
    horizon = _horizon(world)
    for region, _box, band in declared_regions(world):
        before = _unforced(name, world, region, band, "eval-kicks", N_EVAL, horizon)
        assert np.array_equal(shared.kicks[region][:, 1:], before[:, 1:]), region  # steps after 1, every region
        if region != ACTION_REGION:
            assert band == "in" and np.array_equal(shared.kicks[region], before), region  # untouched entirely


@pytest.mark.parametrize("name", WORLDS)
def test_tc_mu3_05_b_the_training_trajectories_carry_exactly_the_kicks_they_carried_before(name):
    from tests.unit.harness._standin import RECIPE

    world = trials.WORLDS[name]
    data = build_training_data(name, world, SeedSource(RUN_SEED, None), RECIPE, horizon=80)
    before = _unforced(name, world, "training", "in", "train-kicks", RECIPE.training_trajectories, 80)
    assert np.array_equal(data.actions, before)


@pytest.mark.parametrize("name", WORLDS)
def test_tc_mu3_05_d_every_benchmark_start_in_the_action_region_is_kicked_out_of_range_at_step_1(name):
    world = trials.WORLDS[name]
    horizon = _horizon(world)
    kicks = benchmark_kicks(name, world, ACTION_REGION, "out", SeedSource(RUN_SEED, None), N_BENCH, horizon)
    assert int(np.sum(np.abs(kicks[:, 0, 0]) > _umax(world))) == N_BENCH  # 64 of 64
    before = _unforced(name, world, ACTION_REGION, "out", "benchmark-kicks", N_BENCH, horizon)
    assert np.array_equal(kicks[:, 1:], before[:, 1:])  # rows after step 1 unchanged
    # the same formula, from that start's own row-0 draws: no extra random numbers
    for i in range(N_BENCH):
        r = SeedSource(RUN_SEED, None).rng_for(name, ACTION_REGION, "benchmark-kicks", str(i)).random((horizon, 3))
        sign = 1.0 if r[0, 2] < 0.5 else -1.0
        assert kicks[i, 0, 0] == sign * _umax(world) * (2.0 - r[0, 1])
    for region, _box, band in declared_regions(world):
        if region != ACTION_REGION:
            got = benchmark_kicks(name, world, region, band, SeedSource(RUN_SEED, None), N_BENCH, horizon)
            assert np.array_equal(got, _unforced(name, world, region, band, "benchmark-kicks", N_BENCH, horizon))


@pytest.mark.parametrize("name", WORLDS)
def test_tc_mu3_05_d_the_benchmark_applies_the_forced_sequence_to_each_start_and_its_twin(name, monkeypatch):
    world = trials.WORLDS[name]
    horizon = 40  # the rule is about step 1; a short horizon keeps the full benchmark call quick
    seen = {}
    real = benchmarks.separation_curves_batch

    def spy(step, starts, h, scale, delta0, actions=None):
        seen[len(seen)] = (np.array(starts), np.array(actions))
        return real(step, starts, h, scale, delta0, actions=actions)

    monkeypatch.setattr(benchmarks, "separation_curves_batch", spy)
    artefact = build_divergence_artefact(name, world, SeedSource(RUN_SEED, None), n_starts=N_BENCH, horizon=horizon)
    names = [region for region, _b, _band in declared_regions(world)]
    starts, actions = seen[names.index(ACTION_REGION)]
    expected = benchmark_kicks(name, world, ACTION_REGION, "out", SeedSource(RUN_SEED, None), N_BENCH, horizon)
    assert np.array_equal(actions, expected) and np.all(np.abs(actions[:, 0, 0]) > _umax(world))
    # one sequence per start, applied to the start and to its twin: the slow, one-start-at-a-time curve with the
    # same kicks gives the artefact's median exactly
    from wmj.worlds.divergence import median_separation_curve, separation_curve

    curves = np.stack([
        separation_curve(world.transition, starts[i], horizon, world.scale, benchmarks.DEFAULT_DELTA0, actions=expected[i])
        for i in range(N_BENCH)
    ])
    assert artefact["regions"][ACTION_REGION]["median_separation"] == median_separation_curve(curves).tolist()


@pytest.fixture(scope="module")
def brittle_run():
    """`fx-brittle` round an honest stand-in core, judged by the real loop at the run seed with 200 trials per
    region. Only step 1 is graded for exceptions, so a short horizon is enough."""
    roster = {
        "persistence": persistence_factory,
        "linear": linear_factory,
        "fx-brittle": lambda ctx, seeds, training: FxBrittle(ctx, HonestStandInCore(trials.WORLDS[ctx.world_name])),
    }
    config = small_config(run_seed=RUN_SEED, n_trials=N_EVAL, thresholds=small_thresholds(N_EVAL))
    meta = {"seed": RUN_SEED, "platform": "test-platform", "prereg_commit": "stand-in-no-freeze",
            "thresholds_file": "stand-in"}
    return trials.run_trials(config, meta, models=roster)


@pytest.mark.parametrize("name", WORLDS)
def test_tc_mu3_05_c_brittle_on_an_honest_stand_in_core_is_red_at_step_1_in_the_action_region(brittle_run, name):
    (envelope,) = [e for e in brittle_run.envelopes if e["model_name"] == "fx-brittle" and e["verdict"]["world"] == name]
    assert envelope["is_fixture"] is True
    entries = envelope["verdict"]["exceptions"]["per_task"]
    away = [e for e in entries if e["region"] == ACTION_REGION]
    assert away and all(e["horizon_step"] == 1 for e in away)
    assert {e["band"] for e in away} == {"red"}, away
    home = [e for e in entries if e["region"] == "training"]
    # at home it is the honest core itself, so its count is what honest luck looks like (not red)
    assert home and all(e["band"] != "red" for e in home), home


@pytest.mark.parametrize("name", WORLDS)
def test_tc_mu3_06_on_the_true_world_familiar_trials_that_drift_out_stay_at_home(name):
    """TC-MU3-06 at the run seed: the real 200 training-region trials, the full horizon, `fx-brittle` round the
    honest stand-in core. Its kicks are all ordinary, so a fixture that decides "at home" once, at the drawn
    point, must give the core's own rollout bit for bit — even for the trials whose rollout leaves the box."""
    from wmj.harness.trials import roll_out
    from wmj.harness.training import make_world_context

    world = trials.WORLDS[name]
    horizon = _horizon(world)
    config = small_config(run_seed=RUN_SEED, n_trials=N_EVAL, horizon=horizon)
    shared = trials.build_world_trials(name, world, config)
    ctx = make_world_context(name, world)
    core = HonestStandInCore(world)

    class CoreAsModel:  # the honest core on its own, as a stateless model
        stateless = True

        def reset(self):
            pass

        def predict_batch(self, states, actions):
            return core.predict_batch(states, actions)

    args = (shared.warmups["training"], shared.starts["training"], shared.kicks["training"])
    brittle = roll_out(FxBrittle(ctx, core), *args, "fx-brittle")
    plain = roll_out(CoreAsModel(), *args, "core")
    box = ctx.training_state_box
    left = np.any(np.any((brittle[0] < box[:, 0]) | (brittle[0] > box[:, 1]), axis=2), axis=1)
    assert left.sum() >= 50, int(left.sum())  # many familiar trials really do drift out of the box
    assert np.array_equal(brittle[0], plain[0]) and np.array_equal(brittle[1], plain[1])
