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

## Results

*Not yet measured. This section is filled in by P6-C02c stage D, in a later commit than the recipe.*
