"""The end-to-end timing's stand-ins are what they claim to be (P6-C02d decision 14; TC-NF2-01 provisional).

In plain words: before the freeze, the whole run is timed (`build/measurements/p6-c02d-timing.py`). The two real
learned models are trained for real, because training costs what it costs and measures nothing about the
evaluation trials. But no evaluation trial may ever be run on a trained `direct` or `ensemble`, or on a test model
built round `direct`'s trained core, before the freeze (models ADR-M5; the pre-registration rule). So every network
the timing runs on evaluation trials is a real-size stand-in: the same shape and member count, its starting
weights drawn from a stream of its own, never trained.

These tests hold the script to that, so the rule is enforced by test, not by care. On a tiny world they check
that the timing's roster:
- names exactly the models the real run finds;
- gives `direct` and `ensemble` networks of the real sizes whose weights are exactly freshly drawn starting
  weights, and so are not the trained networks the same factories also produced;
- wraps every fixture round that same untrained stand-in core, never a trained one;
- uses the two real baselines unchanged;
- really trains the real models, by the very training calls their real factories make, on the run's own data
  (and the training time it records is not zero).
- and that the script's own `main()` hands that stand-in roster to `run_trials`, never leaving it out.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from tests.unit.harness._standin import small_config
from wmj.harness import trials
from wmj.models import baselines, direct, ensemble, fixtures
from wmj.models.base import SeedSource
from wmj.models.mlp import MLP

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "build" / "measurements" / "p6-c02d-timing.py"
FIXTURE_CLASSES = {"fx-action-blind": fixtures.FxActionBlind, "fx-brittle": fixtures.FxBrittle,
                   "fx-honest-rough": fixtures.FxHonestRough, "fx-overconfident": fixtures.FxOverconfident}


def _script():
    spec = importlib.util.spec_from_file_location("p6_c02d_timing", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # the script runs nothing on import: main() is behind __name__
    return module


@pytest.fixture(scope="module")
def timing():
    return _script()


@pytest.fixture(scope="module")
def shared():
    config = small_config()
    return trials.build_world_trials("lv", trials.WORLDS["lv"], config), config.run_seed


@pytest.fixture(scope="module")
def built(timing, shared):
    """Every model of the timing's roster, built as `run_trials` builds them (sorted names, the same data)."""
    world, seed = shared
    phases = timing.Phases()
    roster = timing.stand_in_roster(phases)
    models = {name: roster[name](world.ctx, SeedSource(seed, name), world.training) for name in sorted(roster)}
    return models, phases


def _weights(net):
    return [array for layer in net.layers for array in layer]


def _same(a, b):
    return len(_weights(a)) == len(_weights(b)) and all(
        x.shape == y.shape and np.array_equal(x, y) for x, y in zip(_weights(a), _weights(b))
    )


def test_the_timing_roster_names_exactly_the_models_the_real_run_finds(timing):
    assert set(timing.stand_in_roster(timing.Phases())) == set(trials.roster())


def test_direct_is_a_real_size_stand_in_that_was_never_trained(timing, shared, built):
    world, seed = shared
    models, _phases = built
    model = models["direct"]
    assert type(model) is direct.DirectModel
    net = model._net
    d, a = world.ctx.state_dim, world.ctx.action_dim
    assert net.layer_sizes == (d + a, direct.HIDDEN_UNITS, direct.HIDDEN_UNITS, 2 * d)  # Model A's shape
    fresh = MLP(net.layer_sizes, SeedSource(seed, timing.STAND_IN).rng("direct", "weights"))
    assert _same(net, fresh)  # exactly its starting weights: no training step ever touched them
    trained = direct.train_direct(world.ctx, SeedSource(seed, "direct"), world.training)
    assert trained.layer_sizes == net.layer_sizes and not _same(net, trained)
    assert direct._LAST_CORE is None or direct._LAST_CORE[2] is not net


def test_the_ensemble_is_five_real_size_stand_ins_that_were_never_trained(timing, shared, built):
    world, seed = shared
    models, _phases = built
    model = models["ensemble"]
    assert type(model) is ensemble.EnsembleModel
    assert len(model._nets) == ensemble.ENSEMBLE_MEMBERS
    trained = ensemble.train_ensemble(world.ctx, SeedSource(seed, "ensemble"), world.training)
    d, a = world.ctx.state_dim, world.ctx.action_dim
    for k, net in enumerate(model._nets):
        assert net.layer_sizes == (d + a, direct.HIDDEN_UNITS, direct.HIDDEN_UNITS, d) == trained[k].layer_sizes
        fresh = MLP(net.layer_sizes, SeedSource(seed, timing.STAND_IN).rng("ensemble", "member", str(k), "weights"))
        assert _same(net, fresh) and not _same(net, trained[k])


def test_every_fixture_wraps_the_untrained_stand_in_core_of_direct(built):
    models, _phases = built
    core = models["direct"]._net
    for name, cls in FIXTURE_CLASSES.items():
        model = models[name]
        assert type(model) is cls and model.is_fixture and model.name == name
        assert type(model._inner) is direct.DirectModel and model._inner._net is core  # the stand-in, not a trained core


def test_the_baselines_are_the_real_ones(timing):
    roster = timing.stand_in_roster(timing.Phases())
    assert roster["persistence"] is baselines.persistence_factory and roster["linear"] is baselines.linear_factory


def test_the_real_models_are_really_trained_and_the_time_is_recorded(built):
    _models, phases = built
    assert phases.seconds["training"] > 0.0


def test_the_real_models_are_trained_by_their_own_training_calls_on_the_runs_data(timing, shared, monkeypatch):
    world, seed = shared
    calls = []

    def spy(name, real):
        def call(ctx, seeds, training, **kwargs):
            calls.append((name, seeds.run_seed, seeds.my_name, training is world.training, kwargs))
            return real(ctx, seeds, training, **kwargs)
        return call

    monkeypatch.setattr(direct, "train_direct", spy("direct", direct.train_direct))
    monkeypatch.setattr(ensemble, "train_ensemble", spy("ensemble", ensemble.train_ensemble))
    roster = timing.stand_in_roster(timing.Phases())
    for name in ("direct", "ensemble"):
        roster[name](world.ctx, SeedSource(seed, name), world.training)
    # each trained once, as its real factory trains it: direct under the seed name "direct" (shared_direct_core),
    # the ensemble under its own; on the very data object the harness hands every model; the recipe's settings
    assert calls == [("direct", seed, "direct", True, {}), ("ensemble", seed, "ensemble", True, {})]


def test_the_stand_ins_forecast_like_models(shared, built):
    world, _seed = shared
    models, _phases = built
    region = world.region_names[0]
    states = np.asarray(world.starts[region])
    actions = np.asarray(world.kicks[region][:, 0])
    for name, model in models.items():
        if name in trials.BASELINES:
            continue  # the real baselines, tested on their own; the linear one keeps memory (no predict_batch)
        model.reset()
        mean, spread = model.predict_batch(states, actions)
        assert mean.shape == spread.shape == states.shape and np.all(np.isfinite(mean)) and np.all(spread > 0), name


def test_the_timing_is_checked_to_be_the_recipes_own_run(timing):
    config = timing.production_config()
    assert config.n_trials == trials.N_TRIALS and config.horizon is None  # the production sizes, no shrinking


class _Stopped(Exception):
    """Raised by the spy in place of the run: the arguments are recorded, nothing is trained or judged."""


def test_the_timing_script_hands_run_trials_the_stand_in_roster(timing, monkeypatch, tmp_path):
    """`main()` itself, with `trials.run_trials` replaced by a spy that records what it was given and stops. The
    roster it is handed must be the stand-in one: with `models` left out, `run_trials` would discover the real
    roster and judge the trained models (review of P6-C02d, pass 1, B-5). The startup scan's cost is not what is
    tested, so the scan is skipped; nothing is built or trained, and the test takes a few seconds."""
    from wmj.harness import confidentiality

    seen = {}

    def spy(config, meta, **kwargs):
        seen.update(config=config, meta=meta, **kwargs)
        raise _Stopped

    monkeypatch.setattr(confidentiality, "scan_repository", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(trials, "run_trials", spy)
    with pytest.raises(_Stopped):
        timing.main(["--out", str(tmp_path / "scratch")])
    models = seen.get("models")
    assert models is not None, "run_trials was not handed a roster: it would discover the real one"
    assert set(models) == set(trials.roster())
    real = trials.roster()
    for name in ("direct", "ensemble", *FIXTURE_CLASSES):
        assert models[name] is not real[name]
        assert models[name].__qualname__.startswith("stand_in_roster.<locals>."), (name, models[name].__qualname__)
    assert models["persistence"] is baselines.persistence_factory and models["linear"] is baselines.linear_factory
