"""What fx-brittle's per-trial latch costs, batched against trial by trial (P6-C02c, models ADR-M4, design-review-011).

In plain words: `fx-brittle` decides "am I on familiar ground?" once per test run and remembers the answer (the
latch). That is memory kept within a run, so there were two ways to build it. Option (b), the one built: keep
the model marked `stateless = True` and keep one latched answer per row, so the harness can still roll all 200
trials out together in one batch. Option (a): mark it `stateless = False`, so the harness rolls it out one
trial at a time, resetting between trials. Both must give the same numbers bit for bit (TC-MU1-04). This script
times the two on the harness's own `roll_out` and checks the numbers are identical.

What it runs: the `out-large-action` region (where the push is unusual, so the latch and the action check both
matter), 200 trials, the world's full horizon (predator-prey 700 steps, pendulum 5,000), at the pre-registered
run seed. The trials (drawn points, starts, kicks) are built by the harness's `build_world_trials`; the run-size
settings `small_config` shrinks (training and climatology sizes) do not touch those arrays. Only stand-in cores
are used, never the trained `direct` network (backlog A42 item 2):
- predator-prey with the honest stand-in core (the true next state plus seeded noise, `HonestStandInCore`);
- predator-prey with the cheap stand-in core (the state nudged by the push, `StandInCore`);
- the pendulum with the cheap stand-in core.
The pendulum with the honest core is too slow to run in full under option (a): every one of its 1,000,000
one-row calls hashes its row for the noise and steps the true pendulum, about 4 seconds a trial here, so
200 trials would take some 13 minutes. So for that case option (b) is timed in full, option (a) is timed on the
first 4 trials and scaled by 50 (marked "estimated"), and the bits are compared on those 4 trials.

Timings vary by machine; the ratio is what matters.

Run:  PYTHONPATH=src:. OMP_NUM_THREADS=1 python build/measurements/p6-c02c-latch-cost.py
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from tests.unit.harness._standin import HonestStandInCore, StandInCore, small_config
from wmj.harness import trials
from wmj.harness.prereg import parse_run_seed
from wmj.models.fixtures import FxBrittle

REPO = Path(__file__).resolve().parents[2]
RUN_SEED = parse_run_seed((REPO / "prereg" / "recipe.md").read_text(encoding="utf-8"))
N_EVAL = 200
REGION = "out-large-action"


def timed_rollout(model, shared, stateless: bool, first: int = N_EVAL) -> tuple[float, np.ndarray, np.ndarray]:
    """Seconds taken, and the `(mean, spread)` of one `roll_out` of `model` over the region's first `first` trials,
    with the given `stateless` flag."""
    model.stateless = stateless  # an instance attribute: option (a) is the same model, forced down the one-at-a-time path
    warmups, starts, kicks = (getattr(shared, f)[REGION][:first] for f in ("warmups", "starts", "kicks"))
    t0 = time.perf_counter()
    mean, spread = trials.roll_out(model, warmups, starts, kicks, "fx-brittle")
    return time.perf_counter() - t0, mean, spread


def main() -> None:
    cases = (("lv", "honest"), ("lv", "cheap"), ("pendulum", "cheap"))
    built = {}
    rows = []
    for name, core_kind in cases:
        world = trials.WORLDS[name]
        if name not in built:
            full = max(int(t.horizon) for t in world.tasks())
            built[name] = trials.build_world_trials(name, world, small_config(run_seed=RUN_SEED, n_trials=N_EVAL, horizon=full))
        shared = built[name]

        def core():
            return HonestStandInCore(world) if core_kind == "honest" else StandInCore(shared.ctx)

        t_b, mean_b, spread_b = timed_rollout(FxBrittle(shared.ctx, core()), shared, stateless=True)
        t_a, mean_a, spread_a = timed_rollout(FxBrittle(shared.ctx, core()), shared, stateless=False)
        same = np.array_equal(mean_a, mean_b) and np.array_equal(spread_a, spread_b)
        same = same and mean_a.tobytes() == mean_b.tobytes() and spread_a.tobytes() == spread_b.tobytes()
        assert same, f"{name}/{core_kind}: option (a) and option (b) disagree"
        rows.append((name, core_kind, shared.kicks[REGION].shape[1], t_b, t_a, t_a / t_b, same))
        print(f"{name:9s} {core_kind:7s} horizon {rows[-1][2]:5d}  (b) batched {t_b:8.2f} s  (a) one at a time "
              f"{t_a:8.2f} s  ratio {t_a / t_b:7.1f}  bit-identical {same}", flush=True)
    # the pendulum with the honest core: (b) in full, (a) on the first 4 trials, scaled to 200 (see the docstring)
    shared, world, k = built["pendulum"], trials.WORLDS["pendulum"], 4
    t_b, mean_b, spread_b = timed_rollout(FxBrittle(shared.ctx, HonestStandInCore(world)), shared, stateless=True)
    t_a4, mean_a, spread_a = timed_rollout(FxBrittle(shared.ctx, HonestStandInCore(world)), shared, stateless=False, first=k)
    same = mean_a.tobytes() == mean_b[:k].tobytes() and spread_a.tobytes() == spread_b[:k].tobytes()
    assert same, "pendulum/honest: option (a) on the first 4 trials disagrees with option (b)"
    t_a = t_a4 * N_EVAL / k
    rows.append(("pendulum", "honest", shared.kicks[REGION].shape[1], t_b, t_a, t_a / t_b, same))
    print(f"pendulum  honest  horizon  5000  (b) batched {t_b:8.2f} s  (a) one at a time {t_a:8.2f} s (estimated from "
          f"{k} trials, {t_a4:.2f} s)  ratio {t_a / t_b:7.1f}  bit-identical on those {k} trials {same}", flush=True)
    print("\n| world | core | horizon | (b) batched, s | (a) trial by trial, s | (a) / (b) | same bits |")
    print("|---|---|---|---|---|---|---|")
    for name, core_kind, horizon, t_b, t_a, ratio, same in rows:
        estimated = " (estimated)" if (name, core_kind) == ("pendulum", "honest") else ""
        print(f"| {name} | {core_kind} | {horizon} | {t_b:.2f} | {t_a:.2f}{estimated} | {ratio:.0f}{estimated} | "
              f"{'yes' if same else 'NO'} |")


if __name__ == "__main__":
    main()
