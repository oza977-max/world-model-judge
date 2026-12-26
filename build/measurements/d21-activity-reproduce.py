"""Measures the D21 movement (activity) mark exactly as `build/measurements/d21-activity-mark.md` pins it.

In plain words: the judge's climatology-agreement test now also asks "does the forecast still move like the
world?" (owner decision D21). Its score, activity, is the forecast's mean step-to-step movement divided by the
truth's, over the judge's window; the median over a region's 200 trials is the score. This script finds every
place the test runs, then builds 100 sets of 200 trials the way the real run builds them (a drawn point, one
true step with no kick, then the benchmark's seeded kicks), and scores an honest forecast: the true world run
again from a start a hair away (the divergence benchmark's own 1e-6 sign-alternating nudge) under the same
kicks — perfect dynamics that has lost the path. The mark is 0.90 x the smallest of the 100 honest scores,
rounded down to two decimals. Then, never to move the mark, it scores two plainly wrong forecasts built from
the truth alone: one frozen at its start, and the true path with 10% too much energy. No model is involved.

The script checks its own arithmetic against the judge's own movement check (`wmj.judge.climatology`) on the
first trial set, exactly (the same float).

Run:  PYTHONPATH=src:. OMP_NUM_THREADS=1 python build/measurements/d21-activity-reproduce.py
"""

from __future__ import annotations

import math
import sys
import time

import numpy as np

from wmj.harness.benchmarks import benchmark_kicks, build_divergence_artefact, declared_regions, sample_region_starts
from wmj.judge.climatology import compute_climatology, switch_step
from wmj.judge.distance import rms_distance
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
from wmj.models.base import SeedSource
from wmj.worlds import lv, pendulum
from wmj.worlds.divergence import perturb

RUN_SEED = 20260825  # the pre-registered run seed (prereg/recipe.md); the cells come from its divergence curves
TRIAL_SEEDS = tuple(range(101, 201))  # 100 trial sets (recipe step 2)
PURPOSE = "d21-activity-starts"
N_TRIALS = 200
DELTA0 = 1e-6  # the divergence benchmark's own perturbation (worlds ADR-W3)
HEADROOM = 0.90
WORLDS = {"lv": lv.WORLD, "pendulum": pendulum.WORLD}


def cells() -> list[tuple]:
    """(world name, world, region, box, kick band, task, switch step, curve) for every cell where the test runs."""
    found = []
    for name, world in WORLDS.items():
        artefact = build_divergence_artefact(name, world, SeedSource(run_seed=RUN_SEED, my_name=None))
        for region, box, band in declared_regions(world):
            curve = np.array(artefact["regions"][region]["median_separation"])
            for task in world.tasks():
                switch = switch_step(curve, task.tolerance, task.horizon)
                print(f"{name:9s} {region:20s} {task.name:12s} switch: {switch}", flush=True)
                if switch is not None:
                    found.append((name, world, region, box, band, task, switch, curve))
    return found


def rollout(world, starts: np.ndarray, kicks: np.ndarray) -> np.ndarray:
    """The true world from `starts` under `kicks` [n, H, a]: states after steps 1..H, [n, H, d]."""
    n, horizon = kicks.shape[:2]
    out = np.empty((n, horizon, starts.shape[1]))
    state = starts
    for k in range(horizon):
        state = world.transition_batch(state, kicks[:, k, :])
        out[:, k, :] = state
    return out


def trial_set(name, world, region, box, band, horizon, seed):
    """One seeded set, built as the real run builds its trials (recipe steps 2 and 3).

    Returns (starts, truth [n, H, d], honest twin [n, H, d]), raw units."""
    seeds = SeedSource(run_seed=seed, my_name=None)
    drawn = sample_region_starts(seeds.rng_for(name, region, PURPOSE), box, N_TRIALS)
    starts = world.transition_batch(drawn, np.zeros((N_TRIALS, world.a)))  # the warm start: one true step, no kick
    kicks = benchmark_kicks(name, world, region, band, seeds, N_TRIALS, horizon)
    both = rollout(world, np.concatenate([starts, perturb(starts, DELTA0)]), np.concatenate([kicks, kicks]))
    return starts, both[:N_TRIALS], both[N_TRIALS:]


def activity(forecast: np.ndarray, truth: np.ndarray, scale: np.ndarray, first: int, last: int) -> float:
    """The judge's arithmetic (ADR-J5): per trial, mean movement of the forecast over steps first..last divided by
    the truth's, movement at step s = the scale-divided RMS distance between steps s - 1 and s; median over trials.
    Arrays are [n, H, d], index s - 1 for step s."""
    now, before = slice(first - 1, last), slice(first - 2, last - 1)
    f, t = forecast / scale, truth / scale
    moved_f = np.mean(rms_distance(f[:, now], f[:, before]), axis=-1)
    moved_t = np.mean(rms_distance(t[:, now], t[:, before]), axis=-1)
    return float(np.median(moved_f / moved_t))


def judge_activity(name, world, region, task, curve, truth, forecast) -> tuple[float, int]:
    """The judge's own movement check on one set: (agreement_activity, switch step) from `compute_climatology`."""
    n, steps, d = truth.shape
    scale = np.asarray(world.scale, dtype=float)
    t, f = truth / scale, forecast / scale
    one_bin = (RegionClimatology(region, (ClimatologyBin(-np.inf, np.inf, np.zeros(d), np.ones(d), 1),)),)
    inp = JudgeInput(
        world=name, dt=world.dt, natural_cycle_length=world.natural_cycle_length,
        predictions=Forecasts(f, np.ones((n, steps, d))), outcomes=t,
        persistence=Forecasts(t, np.ones((n, steps, d))), linear=Forecasts(t, np.ones((n, steps, d))),
        region_labels=tuple(RegionLabel(region, "state") for _ in range(n)),
        divergence_curves=(RegionCurve(region, curve),), climatology=one_bin,
        invariant_bins=np.zeros((n, steps), dtype=np.int64),
        tasks=(TaskSpec(task.name, task.kind, task.tolerance, task.horizon),),
        thresholds=Thresholds(Bands(n=n, p=0.1, green=(12, 29), amber_outer=(8, 35)), np.ones(d), 1.0, 1.0),
    )
    (entry,) = compute_climatology(inp)["per_task"]
    return entry["agreement_activity"], entry["switch_step"]


def pendulum_energy(states: np.ndarray) -> np.ndarray:
    """`pendulum.conserved` on many states at once (checked against the scalar function on the first set)."""
    m, length, g = pendulum.M, pendulum.L, pendulum.G
    th1, th2, w1, w2 = (states[..., k] for k in range(4))
    return (m * length**2 * w1**2 + 0.5 * m * length**2 * w2**2 + m * length**2 * w1 * w2 * np.cos(th1 - th2)
            - (2.0 * m) * g * length * np.cos(th1) - m * g * length * np.cos(th2))


def energy_inflated(states: np.ndarray) -> np.ndarray:
    """The true path with each state's angular velocities scaled so its energy is E + 10% of |E| (recipe step 6b,
    as in d21-pass-mark.md step 6). Kinetic energy is quadratic in the velocities, so the factor is
    sqrt((E + 0.1|E| - potential) / kinetic); where there is no kinetic energy to scale, the state is kept."""
    total = pendulum_energy(states)
    still = states.copy()
    still[..., 2:] = 0.0
    potential = pendulum_energy(still)
    kinetic = total - potential
    out = states.copy()
    moving = kinetic > 0.0
    factor = np.sqrt((total[moving] + 0.1 * np.abs(total[moving]) - potential[moving]) / kinetic[moving])
    out[moving, 2:] = states[moving, 2:] * factor[:, None]
    return out


def main() -> None:
    t0 = time.time()
    found = cells()
    print(f"[{time.time() - t0:.0f}s] cells where the test runs: {[(c[0], c[2], c[5].name, c[6]) for c in found]}", flush=True)
    smallest: dict[str, float] = {}
    for name, world, region, box, band, task, switch, curve in found:
        horizon = task.horizon
        first, last = max(switch, 2), horizon  # the judge's window (ADR-J5)
        scale = np.asarray(world.scale, dtype=float)
        honest, frozen_scores, inflated_scores = [], [], []
        for seed in TRIAL_SEEDS:
            starts, truth, twin = trial_set(name, world, region, box, band, horizon, seed)
            frozen = np.broadcast_to(starts[:, None, :], truth.shape)
            score = activity(twin, truth, scale, first, last)
            if seed == TRIAL_SEEDS[0]:  # the arithmetic is the judge's own, to the bit
                judged, judged_switch = judge_activity(name, world, region, task, curve, truth, twin)
                assert judged_switch == switch, (judged_switch, switch)
                assert score == judged, (score, judged)
                assert activity(frozen, truth, scale, first, last) == judge_activity(
                    name, world, region, task, curve, truth, np.array(frozen))[0]
                print(f"  self-check on set {seed}: the judge's own movement check gives {judged!r}, the same float", flush=True)
            honest.append(score)
            frozen_scores.append(activity(frozen, truth, scale, first, last))
            if name == "pendulum":
                window = truth[:, first - 2:last]  # the steps the movement check reads (first - 1 .. last)
                bumped = energy_inflated(window)
                if seed == TRIAL_SEEDS[0]:
                    sample = window[:5, :7].reshape(-1, 4)
                    exact = np.array([world.conserved(s) for s in sample])
                    assert np.allclose(pendulum_energy(sample), exact, rtol=1e-12, atol=1e-12)
                    e0, e1 = pendulum_energy(window), pendulum_energy(bumped)
                    moving = (e0 - pendulum_energy(np.concatenate([window[..., :2], 0.0 * window[..., 2:]], axis=-1))) > 0
                    assert np.allclose(e1[moving], (e0 + 0.1 * np.abs(e0))[moving], rtol=1e-9, atol=1e-12)
                    print(f"  energy check: +10% of |E| exactly in {int(moving.sum())} of {moving.size} window states "
                          f"(the rest have no kinetic energy and are kept)", flush=True)
                # place the window back at its steps, so the same window arithmetic applies
                full = np.empty_like(truth)
                full[:, first - 2:last] = bumped
                inflated_scores.append(activity(full, truth, scale, first, last))
            if (seed - TRIAL_SEEDS[0]) % 10 == 9:
                print(f"[{time.time() - t0:.0f}s] sets to {seed}: honest {min(honest):.4f}..{max(honest):.4f}", flush=True)
        h = np.array(honest)
        print(f"\n{name}/{region}/{task.name} (switch {switch}, window {first}..{last}), 100 honest scores:")
        print(f"  min {h.min():.6f}  median {np.median(h):.6f}  95th {np.quantile(h, 0.95):.6f}  max {h.max():.6f}")
        print(f"  5th {np.quantile(h, 0.05):.6f}")
        for label, values in (("frozen", frozen_scores), ("energy +10%", inflated_scores)):
            if values:
                v = np.array(values)
                print(f"  {label:12s} min {v.min():.6f}  median {np.median(v):.6f}  max {v.max():.6f}")
        smallest[name] = min(smallest.get(name, math.inf), float(h.min()))
        np.save(f"/tmp/d21_activity_{name}_{region}_{task.name}.npy",
                np.stack([h, np.array(frozen_scores), np.array(inflated_scores) if inflated_scores else np.full(h.size, np.nan)]))
    for name in WORLDS:
        if name in smallest:
            mark = math.floor(HEADROOM * smallest[name] * 100.0) / 100.0
            print(f"\nMARK {name}: 0.90 x {smallest[name]:.6f} = {HEADROOM * smallest[name]:.6f} -> rounded down {mark:.2f}")
        else:
            print(f"\nMARK {name}: the test runs in no cell -> 1.0, inert")
    print(f"total {time.time() - t0:.0f}s")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
