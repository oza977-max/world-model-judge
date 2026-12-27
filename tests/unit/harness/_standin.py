"""A stand-in roster and small run sizes for tests of the orchestration loop (P6-C01a).

In plain words: the two real learned models (`direct`, `ensemble`) may not be measured before the
pre-registration is frozen, and the four fixtures are built on `direct`'s trained core, so they may not be
either (backlog A42 item 2). These tests therefore run the real loop on a roster that contains:
- the two real baselines;
- the real fixture classes, wrapped round a stand-in core that is not a trained network;
- two small test-only "honest" models (`standin`, `standin-two`): MU-5 compares exactly two unrigged models.
Nothing here describes the real `direct` model.
"""

from __future__ import annotations

import numpy as np

from wmj.harness import derive_thresholds
from wmj.harness.training import TrainingRecipe
from wmj.models.base import Prediction
from wmj.models.baselines import linear_factory, persistence_factory
from wmj.models.fixtures import FxActionBlind, FxBrittle, FxHonestRough, FxOverconfident, hashed_standard_normal

N_SMALL = 36  # the smallest trial count whose pre-registered bands leave amber on both sides of green
H_SMALL = 12
META = {"seed": 11, "platform": "test-platform", "prereg_commit": "stand-in-no-freeze", "thresholds_file": "stand-in"}
RECIPE = TrainingRecipe(training_trajectories=40, subsample_pairs=400, kick_pairs=1, heldout_pairs=50, gradcheck_pairs=4)


def small_thresholds(n: int = N_SMALL) -> dict:
    """The real thresholds file's contents, with bands derived for `n` trials instead of 200.

    Every other value is the real one: the hedge widths, the agreement mark and the movement mark
    (`activity_threshold`, measured at P6-C02c stage D, build/measurements/d21-activity-mark.md)."""
    raw = derive_thresholds.build_thresholds()
    raw["bands"] = derive_thresholds.binomial_bands(n=n)
    return raw


class StandInCore:
    """Not a trained network: the next state is the current one, nudged by the action. Same call shape as
    Model A's core (`predict_batch`), so the real fixture wrappers can be built round it."""

    def __init__(self, ctx) -> None:
        self._scale = np.asarray(ctx.scale, dtype=float)

    def predict_batch(self, states, actions):
        states = np.asarray(states, dtype=float)
        actions = np.asarray(actions, dtype=float)
        mean = states + 0.05 * self._scale * actions[:, :1]
        spread = np.broadcast_to(0.02 * self._scale, states.shape).copy()
        return mean, spread


HONEST_SPREAD_FACTOR = 1e-4  # models ADR-M5 checklist item 4: fixed in advance, 1e-4 x the world's scale


class HonestStandInCore:
    """An honest stand-in for Model A's core, for judging the fixtures before the freeze (models ADR-M4, ADR-M5
    checklist item 4; freeze condition 3). Never the trained `direct` network.

    In plain words: it knows the true world. Its guess is the true next state of the state and action it is
    handed, plus seeded noise whose size is exactly the error bar it states, so its one-step error bar is
    honest by construction. The stated bar is fixed in advance at 1e-4 x the world's `scale` in every quantity —
    an order of magnitude below the true world's smallest one-step movement measured before any judging — so
    `fx-brittle`'s "nothing changes" answer cannot pass as honest at step 1.

    The noise is `hashed_standard_normal` (the fixtures' own row-hashed draw), keyed by `key`: a pure function of
    the row, so a row gets the same numbers alone or inside a batch (TC-MU1-04). It has variance exactly 1 and is
    the sum of twelve uniforms, a close approximation to a bell curve; measured over 2,000,000 rows, it falls
    inside the judge's joint 90% region 90.07% of the time in 2 quantities and 90.27% in 4 (the bell curve:
    90.00%)."""

    def __init__(self, world, key: int = 20261226) -> None:
        self._world = world
        self._key = int(key)
        self.spread = HONEST_SPREAD_FACTOR * np.asarray(world.scale, dtype=float)

    def predict_batch(self, states, actions):
        states = np.asarray(states, dtype=float)
        actions = np.asarray(actions, dtype=float)
        noise = hashed_standard_normal(np.hstack([states, actions]), self._key, states.shape[1])
        mean = np.asarray(self._world.transition_batch(states, actions), dtype=float) + self.spread * noise
        return mean, np.broadcast_to(self.spread, states.shape).copy()


class StandInModel:
    """A test-only model that is neither a baseline nor a fixture."""

    is_fixture = False
    is_baseline = False
    stateless = True

    def __init__(self, ctx) -> None:
        self._core = StandInCore(ctx)

    def reset(self) -> None:
        """Stateless."""

    def predict_batch(self, states, actions):
        return self._core.predict_batch(states, actions)

    def predict(self, state, action) -> Prediction:
        mean, spread = self.predict_batch(np.asarray(state)[None, :], np.asarray(action)[None, :])
        return Prediction(mean=mean[0].copy(), spread=spread[0].copy())


class StandInModelTwo(StandInModel):
    """A second test-only unrigged model, so a run has the two unrigged models MU-5 compares (P6-C02d). Its guess
    is the first stand-in's; its stated spread is half as wide again, so the two are judged differently."""

    def predict_batch(self, states, actions):
        mean, spread = self._core.predict_batch(states, actions)
        return mean, 1.5 * spread


def standin_roster() -> dict:
    return {
        "fx-action-blind": lambda ctx, seeds, training: FxActionBlind(ctx, StandInCore(ctx)),
        "fx-brittle": lambda ctx, seeds, training: FxBrittle(ctx, StandInCore(ctx)),
        "fx-honest-rough": lambda ctx, seeds, training: FxHonestRough(
            ctx, StandInCore(ctx), int(seeds.rng("noise").integers(0, 2**63 - 1))  # keyed like the real factory
        ),
        "fx-overconfident": lambda ctx, seeds, training: FxOverconfident(ctx, StandInCore(ctx)),
        "linear": linear_factory,
        "persistence": persistence_factory,
        "standin": lambda ctx, seeds, training: StandInModel(ctx),
        "standin-two": lambda ctx, seeds, training: StandInModelTwo(ctx),
    }


def small_config(**overrides):
    from wmj.harness.trials import RunConfig

    values = {
        "run_seed": META["seed"], "recipe": RECIPE, "thresholds": small_thresholds(), "n_trials": N_SMALL,
        "horizon": H_SMALL, "training_horizon": 60, "divergence_starts": 4, "climatology_starts": 4,
        "climatology_steps": 400, "climatology_bins": 4, "climatology_min_samples": 20, "probe_states": 4,
    }
    values.update(overrides)
    return RunConfig(**values)


def honest_core_fixture_roster() -> dict:
    """The two baselines and the four fixtures, each fixture wrapped round the honest stand-in core (freeze
    condition 3, models ADR-M5 checklist item 4). Never the trained `direct` network.

    In plain words: the four deliberately broken test models are each "a good core with one thing broken". Before
    the freeze they may not be built on the real trained core, so here the core is one whose one-step error bar is
    honest by construction (`HonestStandInCore`). `fx-honest-rough`'s noise key comes from its own seed stream,
    as in the real factory, so its noise is independent of the core's."""
    from wmj.harness.trials import WORLDS

    def core(ctx):
        return HonestStandInCore(WORLDS[ctx.world_name])

    return {
        "persistence": persistence_factory,
        "linear": linear_factory,
        "fx-overconfident": lambda ctx, seeds, training: FxOverconfident(ctx, core(ctx)),
        "fx-honest-rough": lambda ctx, seeds, training: FxHonestRough(
            ctx, core(ctx), int(seeds.rng("noise").integers(0, 2**63 - 1))
        ),
        "fx-brittle": lambda ctx, seeds, training: FxBrittle(ctx, core(ctx)),
        "fx-action-blind": lambda ctx, seeds, training: FxActionBlind(ctx, core(ctx)),
    }
