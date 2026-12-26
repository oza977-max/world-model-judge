"""Freeze condition 3: the TC-MU3 judged halves at step 1, on the honest stand-in core (P6-C02c stage D, D4).

In plain words: the four deliberately broken test models ("fixtures") are each a good core with one thing broken.
Before the freeze they may not be built on the real trained core (`direct`), so they are wrapped round an honest
stand-in core: the true next state plus seeded noise of exactly the error bar it states, that bar fixed in
advance at 1e-4 x the world's scale. Each is then run and judged by the real harness and the real judge, at the
pre-registered run seed, 200 trials in every region of both worlds, with the real warm start and the forced
step-1 kick. Only step 1 is read, because that is the one step whose error bar is graded (owner decision D22).

The run uses a short horizon (12 steps). This script shows, rather than assumes, that step 1 does not depend on
it. With the full horizon, the drawn points, the starts, the step-1 kicks, the true step-1 states and every
trial's region label come out the same, bit for bit (checked below).

It also prints the one-step movement of the true world in each region (median, 18th percentile and smallest, as
scale-divided RMS), the figures the stand-in's error bar rests on.

Run:  PYTHONPATH=src:. OMP_NUM_THREADS=1 python build/measurements/p6-c02c-fixtures-step1.py
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from tests.unit.harness._standin import HONEST_SPREAD_FACTOR, honest_core_fixture_roster, small_config, small_thresholds
from wmj.harness import trials
from wmj.harness.prereg import parse_run_seed
from wmj.judge.distance import rms_distance

REPO = Path(__file__).resolve().parents[2]
RUN_SEED = parse_run_seed((REPO / "prereg" / "recipe.md").read_text(encoding="utf-8"))
N_EVAL = 200
FIXTURES = ("fx-overconfident", "fx-honest-rough", "fx-brittle", "fx-action-blind")
META = {"seed": RUN_SEED, "platform": "measurement", "prereg_commit": "stand-in-no-freeze", "thresholds_file": "stand-in"}


def step1_is_independent_of_the_horizon(name: str) -> None:
    """Everything step 1 is graded on comes out the same with the 12-step horizon and with the world's full one."""
    world = trials.WORLDS[name]
    full = max(int(t.horizon) for t in world.tasks())
    short = trials.build_world_trials(name, world, small_config(run_seed=RUN_SEED, n_trials=N_EVAL))
    long = trials.build_world_trials(name, world, small_config(run_seed=RUN_SEED, n_trials=N_EVAL, horizon=full))
    for region in short.region_names:
        assert np.array_equal(short.warmups[region], long.warmups[region]), region
        assert np.array_equal(short.starts[region], long.starts[region]), region
        assert np.array_equal(short.kicks[region][:, 0], long.kicks[region][:, 0]), region
        assert np.array_equal(short.truth[region][:, 0], long.truth[region][:, 0]), region
        assert short.labels[region] == long.labels[region], region
    print(f"{name}: step 1 is the same with horizon 12 and {full} (drawn points, starts, kicks, truth, labels)", flush=True)


def movement_figures(name: str) -> dict[str, tuple[float, float, float]]:
    """(median, 18th percentile, smallest) one-step true movement per region, scale-divided RMS (truth only)."""
    world = trials.WORLDS[name]
    shared = trials.build_world_trials(name, world, small_config(run_seed=RUN_SEED, n_trials=N_EVAL))
    scale = np.asarray(world.scale, dtype=float)
    out = {}
    for region in shared.region_names:
        moved = rms_distance(shared.truth[region][:, 0] / scale, shared.starts[region] / scale)
        out[region] = (float(np.median(moved)), float(np.quantile(moved, 0.18)), float(moved.min()))
    return out


def side(entry: dict) -> str:
    """Which side of green a count lies on: high (too many misses), low (too few), or inside."""
    lo, hi = entry["bands"]["green"]
    return "high" if entry["observed"] > hi else "low" if entry["observed"] < lo else "-"


def main() -> None:
    t0 = time.time()
    for name in ("lv", "pendulum"):
        step1_is_independent_of_the_horizon(name)
    config = small_config(run_seed=RUN_SEED, n_trials=N_EVAL, thresholds=small_thresholds(N_EVAL))
    result = trials.run_trials(config, dict(META), models=honest_core_fixture_roster())
    print(f"[{time.time() - t0:.0f}s] judged", flush=True)
    for name in ("lv", "pendulum"):
        world = trials.WORLDS[name]
        print(f"\n## {name}: stand-in spread = {HONEST_SPREAD_FACTOR:g} x scale = {(HONEST_SPREAD_FACTOR * np.asarray(world.scale)).tolist()}")
        figures = movement_figures(name)
        for region, (median, p18, low) in figures.items():
            print(f"  one-step movement {region:20s} median {median:.5f}  18th pct {p18:.5f}  smallest {low:.6f}")
        print("  fixture            region                observed band   side  cov90   width90    hedge-flag")
        for fixture in FIXTURES:
            (env,) = [e for e in result.envelopes if e["model_name"] == fixture and e["verdict"]["world"] == name]
            assert env["is_fixture"] is True
            verdict = env["verdict"]
            for region in sorted({e["region"] for e in verdict["exceptions"]["per_task"]}):
                ex = [e for e in verdict["exceptions"]["per_task"] if e["region"] == region]
                cal = [e for e in verdict["calibration"]["per_task"] if e["region"] == region]
                sharp = [e for e in verdict["sharpness"]["per_task"] if e["region"] == region]
                assert all(e["horizon_step"] == 1 for e in ex + cal + sharp)
                # both tasks grade the same step, so their numbers are the same; print one, check the other
                assert len({(e["observed"], e["band"], e["low_side_sharpness_flag"]) for e in ex}) == 1, ex
                e, c, s = ex[0], cal[0], sharp[0]
                cov90 = c["coverage"][c["levels"].index(0.9)]
                print(f"  {fixture:18s} {region:20s} {e['observed']:4d}/{e['n_trials']}  {e['band']:6s} {side(e):5s} "
                      f"{cov90:.3f}  {s['mean_width_90']:.3e}  {e['low_side_sharpness_flag']}")
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
