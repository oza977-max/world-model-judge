# P6-C02c — what `fx-brittle`'s latch costs: batched (option b) against trial by trial (option a)

**In plain words:** the deliberately broken test model `fx-brittle` asks "am I on familiar ground?" once, at the
start of each test run, and remembers the answer for that run (the latch; models ADR-M4, design review Round 11).
Remembering something within a run could be built two ways. **Option (b), the one built:** the model keeps one
remembered answer per trial and stays marked `stateless = True`, so the harness still rolls all 200 trials out
together in one batch. **Option (a):** mark it `stateless = False`, so the harness rolls it out one trial at a
time, resetting it between trials. Both must give exactly the same numbers. This measures how much slower option
(a) is. Answer: roughly 100 to 250 times slower, with the same bits; the ratio varies with the machine's load (the first run gave 150 to 175, re-runs at review pass 3 gave 89 to 266). So option (b) stays.

It is a fixture measurement, the judge's own test equipment: never a finding (MU-4, RP-8). No trained network is
involved, only stand-in cores.

## Method

Run: `PYTHONPATH=src:. OMP_NUM_THREADS=1 python build/measurements/p6-c02c-latch-cost.py` (about 4 minutes).

- **Trials.** The `out-large-action` region (an unusual push, so both the latch and the per-step action check
  are exercised), 200 trials, the world's full horizon (predator–prey 700 steps, pendulum 5,000), at the
  pre-registered run seed (20260825). The drawn points, starts and kicks are built by the harness's own
  `build_world_trials`.
- **The rollout.** The harness's own `roll_out` (`src/wmj/harness/trials.py`), timed with a wall clock.
  Option (b) is `FxBrittle` as built. Option (a) is the same class, a fresh instance with `stateless` set to
  `False` on that instance only, so `roll_out` takes its trial-by-trial path (`reset()`, then one-row
  `predict` calls).
- **Cores (stand-ins only, backlog A42 item 2).** The honest stand-in core (`HonestStandInCore`: the true next
  state plus seeded noise of exactly the error bar it states) and the cheap stand-in core (`StandInCore`: the
  state nudged by the push), both in `tests/unit/harness/_standin.py`.
- **Same bits.** The script compares the two options' guesses and error bars byte for byte, and stops if they
  differ.
- **The pendulum with the honest core** is too slow to run in full under option (a): its 1,000,000 one-row calls
  each hash the row for the noise and step the true pendulum, about 4 seconds a trial here. So option (b) is
  timed in full, option (a) on the first 4 trials and scaled by 50 (marked *estimated*), and the bits are
  compared on those 4 trials.

## Result (2026-12-26)

| world | core | horizon | (b) batched, s | (a) trial by trial, s | (a) ÷ (b) | same bits |
|---|---|---|---|---|---|---|
| predator–prey | honest | 700 | 0.34 | 60.49 | 175 | yes |
| predator–prey | cheap | 700 | 0.03 | 4.39 | 157 | yes |
| pendulum | cheap | 5,000 | 0.22 | 32.98 | 152 | yes |
| pendulum | honest | 5,000 | 4.66 | 775.52 (estimated from 4 trials) | 166 (estimated) | yes (on those 4 trials) |

Stage B's first figures, taken earlier the same day the same way, were: predator–prey honest 0.33 s against
56.76 s, predator–prey cheap 0.03 s against 4.22 s, pendulum cheap 0.21 s against 30.41 s. The re-run agrees
to within a few per cent.

Timings vary by machine; the ratio is what matters. (This run: a 4-core Intel Xeon at 2.30 GHz, numpy 1.26.4,
one thread.)

## Decision

**Option (b), keeping `stateless = True`.** It gives the same bits as option (a) at about one hundred-and-fiftieth
to one hundred-and-seventy-fifth of the time. On the real run that is the difference between seconds and many
minutes for each world on every judged run of `fx-brittle`. Its cost is a wording one: the latch is memory kept
within one rollout, which `stateless`'s wording in models ADR-M1 ("depends only on (state, action)") does not
describe. It is safe because the harness calls `reset()` before every batched rollout, and a call with a
different number of rows than the one that set the latch is refused. The rewording goes to the next design review.
