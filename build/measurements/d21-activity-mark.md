# D21 movement check — the activity pass mark, measured from the true world

**In plain words:** the climatology-agreement test now has a second condition: a long forecast must
keep moving like the real world (owner decision D21, design review Round 11). Its score, *activity*,
is how far the forecast moves from one step to the next, divided by how far the truth moves: about 1
for a forecast that still moves like the world, 0 for one that has frozen. This file sets the pass
mark for that score from what an honest forecast actually scores, measured from the true world
alone, with stated headroom. **The recipe below was committed before anything was measured**, so it
cannot have been chosen to fit the numbers. No model is involved at any point.

## The recipe (fixed before measuring — P6-C02c, 2026-12-26)

1. **Cells.** The cells where the judge's agreement test runs: every (world, task, region) whose
   switch step exists, from the world's divergence curve exactly as the real run builds it
   (`build_divergence_artefact`, run seed 20260825), after the step-1 kick rule of P6-C02c (which
   touches only action-axis regions). Measured on 2026-10-22 (`d21-pass-mark.md`), that is one cell:
   pendulum, `out-near-inverted`, `dp-control`, switch step 4,750, window 4,750–5,000. This is checked
   again, not assumed. A world with no such cell gets the mark 1.0, recorded as inert, because the
   judge never reads it there (as `agreement_threshold[lv]`).
2. **Trials.** There are 100 trial sets, at run seeds 101 to 200, with purpose key
   `"d21-activity-starts"`. Each set holds 200 points (the real trial count per region), drawn
   uniformly in the region's box. Each set is built the way the real run builds its trials:
   - each point is stepped once by the true world with no kick (the warm start, models ADR-M1);
   - the resulting true state is the trial's start;
   - each trial is kicked with the benchmark kick generator (`benchmark_kicks`, that set's seed) and
     run by the true world for the task's horizon.
3. **The honest forecast ("a perfect model that has lost the path").** For each trial, the true
   world runs again from the same start perturbed by the divergence benchmark's own perturbation
   (relative 1e-6 per quantity, sign-alternating, worlds ADR-W3), under the same kicks. Its dynamics
   are exact, so the only thing it gets wrong is the path, which it has lost by the switch step.
   That is exactly what a perfect model looks like in the window.
4. **Score.** The judge's own movement check (judge ADR-J5, built in P6-C02c stage A):
   - per trial, activity = (mean scale-divided RMS step-to-step movement of the forecast over the
     window) ÷ (the same for the truth);
   - `agreement_activity` = the median over the set's 200 trials.

   That gives 100 honest scores per cell. The script checks its arithmetic against the judge's own
   function on the first set.
5. **Mark.** For each world, take the smallest of the 100 honest scores over every cell where the
   test runs, multiply by 0.90, and round **down** to two decimal places. That becomes
   `activity_threshold[world]` in `prereg/thresholds.json`, as a dated pre-freeze revision written by
   `harness.derive_thresholds`. This is the mirror of the D21 agreement mark: there, 1.10 × the
   largest, rounded up; here, 0.90 × the smallest, rounded down, because a low score fails.
6. **Bad-forecast check (afterwards, and never used to move the mark).** On the same 100 sets, two
   model-free bad forecasts are scored:
   - (a) **frozen**, which holds the start state at every step;
   - (b) **energy-inflated truth**, which is the true path with each state's angular velocities
     scaled so that its energy is the true energy + 10% of |true energy| (as in `d21-pass-mark.md`
     step 6).

   We report whether each lands below the mark (fails). If one does not, the report says the
   movement check cannot tell that bad forecast from the truth, and the mark is not changed to make
   it work.

## Results (measured 2026-12-26, after the recipe above was committed in 19e1f74)

Run: `PYTHONPATH=src:. OMP_NUM_THREADS=1 python build/measurements/d21-activity-reproduce.py` (189 s wall
clock on the build machine). On the first trial set (run seed 101) the script checks that its activity
equals, to the bit, the `agreement_activity` that the judge's own `compute_climatology` gives for the same
truth and forecast (0.9999492109543527 from both), and that the judge finds the same switch step. It also
checks the frozen forecast's score the same way, and that the energy-inflated path has exactly +10% of |E|
in every window state it changes. All 50,400 window states of that set had kinetic energy to scale, so none
was left as it was.

**Cells (recipe step 1, re-derived, not assumed).** The divergence curves at run seed 20260825, with the
step-1 kick rule in place, give a switch step in exactly one cell: pendulum, `out-near-inverted`,
`dp-control`, switch step **4,750**, window **4,750–5,000**. That is the same cell as on 2026-10-22. No
other (world, region, task) has a switch step, including both tasks in `out-large-action`, whose curves
the step-1 kick changed. Predator–prey has no cell, so its mark is **1.0, inert**: the judge never reads
it.

**The honest forecast (perfect dynamics from a start 1e-6 away, the same kicks), 100 scores** (100 trial
sets × 200 trials, run seeds 101–200):

| | min | 5th percentile | median | 95th percentile | max |
|---|---|---|---|---|---|
| honest forecast | 0.99884 | 0.99938 | 1.00000 | 1.00115 | 1.00151 |

The smallest score is 0.9988433757 (set 127).

**The mark, by the pinned rule (recipe step 5):** 0.90 × 0.9988434 = 0.8989590, rounded **down** to two
decimals = **0.89**. So `activity_threshold` is `{"lv": 1.0, "pendulum": 0.89}`.

**The bad-forecast check (recipe step 6), on the same 100 sets, never used to move the mark:**

| bad forecast | min | median | max | below 0.89 (fails)? |
|---|---|---|---|---|
| (a) frozen at the start state | 0.000 | 0.000 | 0.000 | always (100 of 100) |
| (b) true path, energy +10% (checked: exactly +10% of \|E\|) | 1.012 | 1.016 | 1.019 | never (0 of 100) |

**In plain words — what this shows:**
- The mark does what it was asked to. An honest forecast, one with exact dynamics that has drifted off the
  true path, moves almost exactly as much as the truth does (0.9988 to 1.0015 of it). So a mark of 0.89 never
  fails it.
- A forecast that has frozen scores exactly 0 and fails every time. That is the failure this check was added
  to catch (owner decision D21).
- A forecast with 10% too much energy moves about 1.5% *more* than the truth, so it passes. **The movement
  check cannot tell a 10% energy error from the truth.** The judge's own disclosure already says this
  (JU-10, ADR-J7 sentence 10: the test catches freezing, but still not a 10% energy error). Following the
  recipe, the mark was not changed to make it work.
- One thing to note honestly. In the window, the honest twin is only just past the task's tolerance from
  the truth: the switch step is where the *median* separation first passes 0.05. So it still moves nearly in
  step with the truth, which is why its scores sit so close to 1. The reviewers' figures of 0.96–1.05 (A49
  item 6) came from a different construction, so the two ranges are not the same measurement. This is the
  recipe as committed; the recipe was not changed.
