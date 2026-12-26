"""The open risk for the real core (models ADR-M4; backlog A49 "Settled", P6-C02c stage D, D5).

In plain words: on the real trained core (`direct`), `fx-brittle`'s "nothing changes" answer away from home can be
caught at step 1 only if the world really moves, in one step, by much more than the error bar `direct` states.
If `direct`'s error bar were as wide as a step's movement, "nothing changes" would look honest and `fx-brittle`
could not fail there. This script measures the two sides of that comparison without judging anything:

1. `direct` is trained for each world exactly as the run trains it (the harness's training data at the
   pre-registered run seed and counts, the registered factory). On its **held-out training pairs only** — the
   sufficiency check's held-out set, a training-region measurement permitted before the freeze (backlog A42
   item 2) — it reports, per quantity, the RMS one-step error and the mean stated error bar, both divided by
   scale. Nothing is computed on any evaluation trial for `direct`, and no fixture is run on its core.
2. For each away region, the true world's one-step movement on the real evaluation trials (truth only: the
   start, the step-1 kick, the true step-1 state; no model). For each trial, the movement measured in `direct`'s
   mean held-out error bar (RMS over quantities of |movement| / bar) is compared with the edge of the joint 90%
   region the judge uses (`rms_limit(d, 0.9)`). "Nothing changes" is a miss on a trial exactly when its movement
   lies beyond that edge, if `direct` states its held-out bar there.

What it cannot know, by the pre-registration rule: the bar `direct` actually states away from home. It may be
wider there (a network asked about unfamiliar inputs can say anything); this uses the bar it states on its training data
(its held-out training pairs; for the pendulum most training states lie outside the home box).

Run:  PYTHONPATH=src:. OMP_NUM_THREADS=1 python build/measurements/p6-c02c-direct-heldout.py
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from tests.unit.harness._standin import small_config
from wmj.harness import trials
from wmj.harness.prereg import parse_run_seed
from wmj.harness.training import build_training_data, make_world_context, parse_training_recipe
from wmj.judge._chi2 import rms_limit
from wmj.models.base import SeedSource
from wmj.models.direct import direct_factory

REPO = Path(__file__).resolve().parents[2]
TEXT = (REPO / "prereg" / "recipe.md").read_text(encoding="utf-8")
RUN_SEED = parse_run_seed(TEXT)
RECIPE = parse_training_recipe(TEXT)
N_EVAL = 200
GREEN_TOP, AMBER_TOP = 29, 35  # the pre-registered bands at n = 200 (prereg/thresholds.json)
FMT = {"float_kind": lambda x: f"{x:.3e}"}


def main() -> None:
    t0 = time.time()
    for name in ("lv", "pendulum"):
        world = trials.WORLDS[name]
        scale = np.asarray(world.scale, dtype=float)
        ctx = make_world_context(name, world)
        training = build_training_data(name, world, SeedSource(RUN_SEED, None), RECIPE)  # as build_world_trials does
        model = direct_factory(ctx, SeedSource(RUN_SEED, "direct"), training)  # as the run builds `direct`
        held = training.heldout_pairs
        mean, spread = model.predict_batch(held.state, held.action)  # held-out TRAINING pairs only
        error = np.sqrt(np.mean((mean - held.next_state) ** 2, axis=0)) / scale
        bar = np.mean(spread, axis=0) / scale
        print(f"\n## {name} ({time.time() - t0:.0f}s): direct on {held.state.shape[0]} held-out training pairs "
              f"({int(held.is_kick.sum())} kicked)")
        print(f"  RMS one-step error / scale, per quantity:  {np.array2string(error, formatter=FMT)}")
        print(f"  mean stated spread / scale, per quantity:  {np.array2string(bar, formatter=FMT)}")
        print(f"  error / stated spread:                     {np.array2string(error / bar, formatter={'float_kind': lambda x: f'{x:.2f}'})}")

        shared = trials.build_world_trials(name, world, small_config(run_seed=RUN_SEED, n_trials=N_EVAL))  # truth only
        limit = rms_limit(world.d, 0.9)
        print(f"  joint 90% edge on the RMS scale, rms_limit({world.d}, 0.9) = {limit:.4f}")
        for out in world.regions().out_regions:
            region = out.region_name
            moved = np.abs(shared.truth[region][:, 0] - shared.starts[region]) / scale  # per quantity, [N, d]
            in_bars = np.sqrt(np.mean((moved / bar) ** 2, axis=1))  # RMS over quantities of movement / direct's bar
            typical = float(np.median(in_bars))
            beyond = int(np.sum(in_bars > limit))
            band = "could be red" if beyond > AMBER_TOP else "could be amber at most" if beyond > GREEN_TOP else "could NOT fail"
            print(f"  {region:20s} ({out.axis}-axis): median movement in direct's bars {typical:10.3f}; "
                  f"/ edge = {typical / limit:9.2f}; smallest / edge = {float(in_bars.min()) / limit:8.2f}; trials beyond the edge {beyond:3d}/{N_EVAL} -> {band}")
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
