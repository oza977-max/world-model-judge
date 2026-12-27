# Pre-registration recipe — World Model Judge

**In plain words:** this file is written and committed *before* any unrigged
model is judged. It fixes, in advance, every choice that could otherwise be
nudged after seeing results — the model architecture, how much data and how
long we train, how the two models derive their uncertainty, the seeds policy,
and the margin at which we will call the two models "accuracy-matched." The
harness (`check_prereg`) refuses to judge an unrigged model unless this file
was **frozen** first — locked by the one commit that adds `prereg/FREEZE` —
and has not changed since (models ADR-M5, MU-6). Until the freeze, a number
that turns out to need changing is revised **openly**, with a dated entry in
the revision log at the end of this file — never by nudging a trained model.
After the freeze, nothing here changes.

The two unrigged contestants this recipe governs are **direct** and
**ensemble** (named here so `check_prereg` can confirm each was declared in
advance — TC-MU6-03).

---

## Machine-readable pinned counts

These lines are parsed by the training chunks and the margin check; the
format (a `key: value` line) is fixed so there is one defined source.

```
training_trajectories: 2000
epochs: 100
batch_size: 256
subsample_pairs: 100000
subsample_pairs_fallback: 100000
kick_pairs: 12500
heldout_pairs: 10000
gradcheck_pairs: 64
heldout_kick_pairs: 1000
lr_initial: 0.001
lr_final: 0.00001
lr_schedule: cosine
sufficiency_seeds: 5
sufficiency_tolerance: 0.10
beta_nll: 0.5
matching_margin: 0.05
ensemble_members: 5
run_seed: 20260825
lv_kick_rate_per_s: 0.5
lv_action_max: 0.1
pendulum_kick_rate_per_s: 1.0
pendulum_action_max: 1.0
```

- `training_trajectories: 2000` — trajectories drawn per world for training
  (models §4; a round figure, ample for a 2-hidden-layer 64-unit MLP on a
  2–4-dimensional system, fixed in advance, not derived).
- `epochs: 100` — fixed epoch count, **no early stopping** (early stopping
  peeks at validation loss, a tuning channel MU-6 exists to close). This
  value is a pre-registered modelling choice; its convergence-and-runtime
  feasibility against the NF-2 budget is validated when training is built
  (P3-C03/C06) — see `build/spec-corrections-backlog.md` A12.
- `batch_size: 256` — mini-batch training (models ADR-M3). Was 32 until the
  2026-09-28 revision; measured 2.84 µs vs 7.05 µs per example.
- `subsample_pairs: 100000` (was 50,000 until the 2026-10-04 fallback — see the
  revision log) — each MLP trains on this many one-step pairs,
  drawn once per world by the harness from the 2,000 trajectories and shared
  by every network (models §4). The full trajectories are kept; training on
  all ~1.4M (LV) / ~10M (pendulum) highly correlated pairs would take ~14
  hours, against a run meant to finish in minutes.
- `subsample_pairs_fallback: 100000` — the **only** other value
  `subsample_pairs` may take, and only if the sufficiency test below fails.
- `kick_pairs: 12500` — exactly this many of the training pairs are kick
  pairs (a non-null action), so the models see the lever often enough to
  learn it. Fewer available → the harness refuses; it never shrinks the count.
- `heldout_pairs: 10000` — pairs *not* used for training, kept for the
  sufficiency test and the kick/non-kick report only — never for early
  stopping or tuning.
- `heldout_kick_pairs: 1000` — exactly this many of the `heldout_pairs` are kick
  pairs (added 2026-10-04, owner decision D17, before any model was judged).
  Without it the held-out set held 6 (predator–prey) / 10 (pendulum) kick pairs
  out of 10,000, because the training quota takes most of the kicks the worlds
  supply, so the "held-out error split by kick and non-kick" report would have
  rested on a handful of examples. They are drawn from the kick pairs the
  training set did not take (predator–prey has about 1,370 of them, the
  pendulum about 7,400); fewer available → the harness refuses, as for the
  training quota. Held-out kick pairs are 10% of the held-out set against ~1%
  (predator–prey) / ~0.2% (pendulum) of evaluation steps — a shift disclosed,
  not hidden, and the split report names both counts.
- `gradcheck_pairs: 64` — the one-time backprop check runs on this many
  pairs (models ADR-M3; tolerance 1e-5, backlog A10 ratified).
- `sufficiency_tolerance: 0.10` — see "Is 50,000 pairs enough?" below.
- `sufficiency_seeds: 5` — how many training seeds the sufficiency test takes
  the median over (D18).
- `lr_initial`, `lr_final`, `lr_schedule` — the cosine learning-rate decay (D18;
  see "Shared MLP architecture").
- `beta_nll: 0.5` — Model A's loss weight (β-NLL; see Model A).
- `lv_kick_rate_per_s`, `lv_action_max`, `pendulum_kick_rate_per_s`,
  `pendulum_action_max` — how often the lever is pulled (kicks per second
  of world time) and its trained half-width. The per-step kick probability
  is `p_step = kick_rate_per_s × dt`: **LV 0.5 × 0.02 = 0.01, pendulum
  1.0 × 0.002 = 0.002**. These must equal the world modules' own constants
  (TC-MU6-09), so the frozen recipe pins them.
- `matching_margin: 0.05` — the MU-5 headline: the two unrigged models' one-
  step skill scores, per task and region, must differ by **less than 0.05**.
  **Publish and mark** (revised 2026-12-27, before the freeze; models ADR-M3):
  once every verdict exists, `wmj run` computes the difference for every
  (task, region, baseline), and a cell is matched only when that difference,
  either way round, is strictly less than 0.05 (exactly 0.05 is not
  matched). It is recorded in the run manifest as `accuracy_match`. A cell
  that is not matched is published unchanged and marked
  "not accuracy-matched; the headline comparison is not claimed here".
  Nothing is refused, this file is not changed and nothing is re-run
  (TC-MU5-01, TC-MU5-06).
- `ensemble_members: 5` — K for Model B.
- `run_seed: 20260825` — the one seed every random choice in the judged run
  comes from (training data, test starts, kicks, model initialisation). Added
  2026-12-21, before the freeze, by owner decision: pinned here so the run
  cannot be repeated under many seeds and the luckiest published (MU-6).
  The value is the one the project has used throughout.

## Shared MLP architecture (models ADR-M3)

- 2 hidden layers × 64 units, tanh hidden, **linear output** (outputs are a
  state change / log-spread / mean — unbounded), hand-rolled in NumPy.
- Weight init: `W ~ U(-1/√fan_in, 1/√fan_in)`, biases 0, drawn from a seeded
  `Generator`.
- Optimiser: Adam, β₁ `0.9`, β₂ `0.999`, ε `1e-8` (all pinned — two
  implementers picking different defaults would get bit-different weights
  under NF-1 determinism), with a **cosine learning-rate decay** from
  `lr_initial: 0.001` to `lr_final: 0.00001` over the fixed epochs
  (`lr_schedule: cosine`; the rate is constant within an epoch, epoch `e` of `E`
  uses `lr_final + ½(lr_initial − lr_final)(1 + cos(π·e/(E−1)))`). Added
  2026-10-04 (owner decision D18): with a constant rate the final error of the
  *same* network on the *same* data swung by a factor of 20 from the random seed
  alone; with the decay the seeds agree to within about 1.1–1.4× at 50,000
  pairs and up to about 2.3× for the pendulum at 100,000 pairs (corrected
  2026-10-07 — an earlier wording said "~1.3" for all; see
  `build/measurements/p3-c03-model-a-real-run.md`, sections 5 and 6).
- Units and loss scaling (stated 2026-10-07; they change trained bytes, so they
  belong here): Model A's network outputs the predicted *change in raw state
  units* and the log of the spread. Each ensemble member's loss is
  `mean(((prediction − truth)/scale)²)` over examples and quantities, with
  `scale` the world's declared per-quantity scale — the same scaled metric the
  sufficiency test uses — not unscaled mean-squared error.
- Gradient check: one finite-difference check of backprop on the fixed
  64-pair batch, run once before training — `direct`'s network under plain
  Gaussian NLL, each ensemble member under MSE; relative-error denominator
  floored at 1e-3 of the largest gradient, tolerance 1e-5 (models ADR-M3).

## Model A — "direct" (Nix & Weigend)

One MLP taking `(state, action)` — state normalised by the world's `scale`,
action by its training half-width — and outputting per-dimension `(Δmean,
log σ)`. `mean = state + Δmean`, `spread = exp(log σ)`. Trained with
**β-NLL, β = 0.5** (Seitzer et al., ICLR 2022): per dimension, with
`r = y − μ`, `s = log σ` and weight `w = σ^(2β)` computed from the current
forward pass and **held constant**,
`L = w · [0.5·log(2π) + s + r² / (2σ²)]`, summed over dimensions, averaged
over the batch. Gradients handed to backprop: `∂L/∂μ = −w·r/σ²`,
`∂L/∂s = w·(1 − r²/σ²)`, each divided by the batch size. *Why not plain
NLL:* plain NLL down-weights the squared error wherever the model predicts a
large variance, which degrades its mean fit — leaving any result open to
"you picked a known-weak Model A". β-NLL keeps Model A a self-predicted-
error-bar model, so the comparison with the ensemble is unchanged.

## Model B — "ensemble" (Lakshminarayanan et al.)

`K = 5` MLPs, same architecture minus the variance head (mean output only),
identical training data (the same `subsample_pairs` set), trained on
mean-squared error of the state change, differing only in seeded
initialisation and seeded batch shuffling (member `k` draws from
`seeds.rng("member", str(k), …)`).

- **Point prediction:** the arithmetic mean of the K member means.
- **Spread mapping:** per-dimension `spread = sqrt(1 + 1/K) × std(member_means,
  ddof=1)` — sample standard deviation with Bessel's correction, inflated by
  the standard `sqrt(1 + 1/K)` small-ensemble underdispersion factor.

These two rules are fixed here and checked against this text at judging time
(TC-MU5-02, TC-MU5-03), not against what "seems reasonable" then.

## Baselines (models ADR-M2)

- **persistence:** mean = current state; spread = sample std (`ddof=1`) of
  one-step training changes.
- **linear:** mean = current + (current − previous), persistence on the first
  step; spread = sample std (`ddof=1`) of that rule's own training residuals.

Baselines declare `is_baseline=True` and are prereg-exempt (TC-MU6-05).

## How the lever is pulled (worlds ADR-W2)

Training trajectories, evaluation trials and the divergence benchmark all
draw their actions from one generator: at each step a kick with probability
`p_step` (above), otherwise no action. In-range kicks are uniform on
`[−max, max]`; the action-axis test region `out-large-action` uses kicks
with `|u|` uniform on `(max, 2·max]`. Predator–prey kicks are small (trained
`[−0.1, 0.1]`) because larger ones were measured to crash the prey
population through its floor on full-length runs.

**Disclosed:** training pairs are 12.5% kicks (`kick_pairs / subsample_pairs`
= 12,500 / 100,000; it was 25% before the 2026-10-04 fallback to 100,000, and
the sufficiency build at twice that has 6.25%) while evaluation steps are about
1% (LV) and 0.2% (pendulum) kicks. Both
unrigged models share this. The build reports each model's held-out error
separately on kick and non-kick pairs.

## Is 50,000 pairs enough? (fixed now, checked once, before the freeze)

Decided by a test that never looks at the comparison it must stay
independent of. For each unrigged model, train at `subsample_pairs` and at
twice that (the same 12,500 kick pairs plus more non-kick pairs, everything
else identical); held-out error = mean over the held-out pairs of the mean
over dimensions of `((prediction − truth) / scale)²`. **Enough iff
`err(50,000) ≤ 1.10 × err(100,000)` for both models, each error being the
**median over `sufficiency_seeds: 5` training seeds** (seed `k` is the run seed
plus `k`; added 2026-10-04, owner decision D18 — a single run is partly luck).**
Both versions are scored on the held-out set of the 100,000-pair build (disjoint
from both training sets). If either fails,
`subsample_pairs` becomes 100,000 for both — the only fallback — recorded
in the revision log below; there is no further iteration. The test never
reads evaluation trials, skill scores or `matching_margin`.

## Seeds policy (cross-cutting ADR-002)

Every random draw comes from a content-addressed `SeedSource` keyed on stable
name strings, never iteration position — so adding a model never shifts
another model's stream. Training starts and evaluation starts use distinct
seed purposes (`"train-starts"` / `"eval-starts"`), making the two sets
disjoint by construction (MU-7). The 2026-09-28 revision adds its own
purposes, each distinct: `"train-kicks"`, `"eval-kicks"`, `"benchmark-kicks"`
(one stream per trajectory, trial or start), `"subsample-kick"`,
`"subsample-nonkick"`, `"heldout"`, `"gradcheck-batch"`, and — added 2026-10-04
with the held-out kick quota — `"heldout-kick"`. Streams used outside the
training recipe are recorded in the build notes (`fx-honest-rough`'s noise key,
backlog A25; the action-response probe states, A26).

## The uncertainty format (MU-1)

Every model — baseline, unrigged, or fixture — states its uncertainty in one
fixed format: **per-dimension mean + one standard deviation** (cross-cutting
data model, `Prediction`). This is recorded here because MU-6's own text
names the uncertainty format as one of the things fixed before judging.

## Thresholds

The judge's exception bands, the sharpness-hedge threshold, the
climatology agreement threshold and its movement mark are derived by
`derive_thresholds.py` and committed alongside this file as
`prereg/thresholds.json` (JU-11).

## Measurement definitions

**In plain words:** these are the settings that decide *what is measured* —
how each test run starts, how many test runs there are, how long they last,
how strict each task is, which regions the tests start in, which two models
are the real contestants, and which machine set-up counts. They live in the
code, which the freeze does not lock, so they are written here as well, and
`wmj run` compares every line below with the value the code actually uses,
read from the code's own module. If one differs, the run stops before any
model is built and says which line, with both values (cross-cutting ADR-003
"Freeze integrity", TC-MU6-11). Added 2026-12-27, before the freeze.

```
warm_start: one-quiet-true-step
rollout_rule: own-guesses
graded_step: 1
trials_per_region: 200
rollout_horizon: longest-task
training_horizon: longest-task
climatology_tables: one-per-region
climatology_starts: 50
climatology_steps_per_start: 20000
climatology_bins: 16
climatology_min_samples_per_bin: 50
divergence_starts: 64
action_response_tolerance: 1e-9
action_response_probe_states: 16
lv_control_tolerance: 0.10
lv_control_horizon: 700
lv_planning_tolerance: 0.40
lv_planning_horizon: 700
dp_control_tolerance: 0.05
dp_control_horizon: 5000
dp_planning_tolerance: 0.30
dp_planning_horizon: 5000
region_boxes_sha256: 6038299b648463a57e379b309c91522cb373e08828c5168ee41265658ac8ec51
unrigged_models: direct, ensemble
reference_environment: {"blas": "openblas64 0.3.23.dev", "cpu_features": ["AVX", "AVX2", "AVX512BITALG", "AVX512BW", "AVX512CD", "AVX512DQ", "AVX512F", "AVX512FP16", "AVX512IFMA", "AVX512VBMI", "AVX512VBMI2", "AVX512VL", "AVX512VNNI", "AVX512VPOPCNTDQ", "AVX512_CLX", "AVX512_CNL", "AVX512_ICL", "AVX512_SKX", "AVX512_SPR", "F16C", "FMA3", "MMX", "POPCNT", "SSE", "SSE2", "SSE3", "SSE41", "SSE42", "SSSE3"], "numpy": "1.26.4", "platform": "linux-x86_64", "python": "3.11.18"}
```

- `warm_start: one-quiet-true-step` — each test run's drawn point is stepped
  once by the true world with no kick, every model is shown that step
  (unscored), and grading starts from the true state after it (models ADR-M1,
  ratified at design review Round 11).
- `rollout_rule: own-guesses` — a model is given the true start once; every
  later step is predicted from its own previous guess, with the trial's true
  kick (cross-cutting ADR-004).
- `graded_step: 1` — a stated error bar is graded one step ahead only (owner
  decision D22); the error curve and trust horizons use the whole run.
- `trials_per_region: 200` — test runs per region, the same for every model
  (judge ADR-J4; the thresholds' bands are derived for this number).
- `rollout_horizon`, `training_horizon: longest-task` — test runs and training
  trajectories last as long as the world's longest task (700 steps for
  predator–prey, 5,000 for the pendulum).
- `climatology_tables: one-per-region` and the four `climatology_` numbers —
  the long-run tables behind the climatology check: one table per region,
  built from 50 starts × 20,000 steps, split into 16 bins of at least 50
  samples each (backlog A36, A39 item 15; D21's mark was measured on these).
- `divergence_starts: 64` — kicked starts per region for the world's own
  divergence reference (worlds ADR-W3).
- `action_response_tolerance: 1e-9`, `action_response_probe_states: 16` — the
  lever check (MU-3): a model "responds" if its guess or error bar moves by
  more than a billionth of the world's scale, over 16 probe states with three
  action pairs each (backlog A26).
- `lv_…` and `dp_…` `_tolerance` / `_horizon` — each task's tolerance (in the
  world's own scale) and horizon in steps (worlds §4).
- `region_boxes_sha256` — a fingerprint of every region the tests start in:
  the SHA-256 of the canonical serialisation (`wmj.harness.serialize`) of each
  world's training box, trained action interval and out-of-training regions
  (name, axis, state box, action box). Change one number of one box and the
  fingerprint changes.
- `unrigged_models: direct, ensemble` — the two real contestants. The run also
  refuses if the models it finds (the roster) do not hold exactly these two
  as unrigged models — one dropped or one added.
- `reference_environment` — the machine set-up of the published run (the five
  fields of the runtime fingerprint, `harness/fingerprint.py`, as this machine
  reported them on 2026-12-27). It is compared with the machine the run is on,
  not with a code constant: `wmj run` refuses to start on any other set-up,
  naming each differing field, so the first run to finish is on this set-up
  and is the published one (cross-cutting ADR-002 rule 1). `wmj verify` runs
  anywhere and reports the differences. **To re-confirm on the day of the
  freeze**, in the same session as the judged run: a cloud session can land on
  a different processor.
- **The training constants** are the keys already in "Machine-readable pinned
  counts" above — `epochs`, `batch_size`, `beta_nll`, `lr_initial`,
  `lr_final`, `ensemble_members`, `sufficiency_tolerance` and
  `sufficiency_seeds` — not repeated here. From this revision `wmj run`
  compares them with the code too (backlog A45 item 3), where before only the
  unit tests did.

## Revision log

Every change to this file before the freeze is listed here, dated, with its
reason. Earlier versions stay readable in git history.

- **2026-09-11 — first committed** (P3-C07).
- **2026-09-28 — one open revision, before any model was trained or
  judged** (design-review-010, owner-triaged; detail in
  `build/spec-corrections-backlog.md`, "Disposition (Round 10)"). Why: the
  first version would have taken ~14 hours to train against a run meant to
  finish in minutes, and never said how actions are chosen. Changed:
  `batch_size` 32 → 256; added `subsample_pairs`, its fallback,
  `kick_pairs`, `heldout_pairs`, `gradcheck_pairs`, `sufficiency_tolerance`,
  `beta_nll` and the four kick keys; Model A's loss from plain NLL to
  β-NLL; the gradient check from "one full batch" to 64 pairs at tolerance
  1e-5; the kick generator and the sufficiency test added. Unchanged:
  `training_trajectories`, `epochs`, `matching_margin`, `ensemble_members`,
  the architecture, the ensemble rules, the baselines, the uncertainty
  format.
- **2026-10-04 — one open revision, before any model was judged** (owner
  decision D17; `build/spec-corrections-backlog.md` A19, A23). Added
  `heldout_kick_pairs: 1000`. Why: the measured held-out kick share was 6 / 10
  in 10,000. Unchanged: every other key.
- **2026-10-04 — a second open revision the same day, before any model was
  judged** (owner decision D18; `build/spec-corrections-backlog.md` A22, A23).
  Added `lr_initial`, `lr_final`, `lr_schedule: cosine` (Model A and every
  ensemble member) and `sufficiency_seeds: 5`; the sufficiency test now uses the
  median over seeds and the larger build's held-out set. Why: measured on
  identical data, the ratio err(50,000)/err(100,000) ranged from 0.15 to 39 by
  seed alone, and error was still falling at 200 epochs. Epochs stay at 100
  (with the decay, 200 epochs lowered error a little more at twice the cost).
  Unchanged: every other key.
- **2026-10-04 — the pre-registered fallback is enacted: `subsample_pairs`
  50,000 → 100,000** (the rule in "Is 50,000 pairs enough?"; no owner choice
  involved). The check was run once for Model A with the final settings (held-out
  kick quota, cosine decay, median of 5 seeds): predator–prey ratio
  err(50,000)/err(100,000) = 1.29 and pendulum 2.75, both above 1.10, every seed
  agreeing in direction (`build/measurements/p3-c03-model-a-real-run.md`, section
  6). The rule says one failing model switches both worlds and both models, so
  the ensemble's later check cannot change the outcome; there is no further
  iteration. `subsample_pairs_fallback: 100000` stays as the record of the only
  other value. Unchanged: every other key. Consequence: one Model A training now
  takes about 35 s instead of 17 s, and the held-out kick quota (1,000) plus the
  training kick quota (12,500) use 13,500 of predator–prey's ~13,870 kick pairs.
- **2026-10-07 — corrections to this file's own statements, before any model was
  judged** (code-review-002; `build/spec-corrections-backlog.md` A23, A24). No
  pinned number changed. (1) The "Disclosed" paragraph said training pairs are 25%
  kicks; with `subsample_pairs: 100000` it is 12.5% (the fallback entry above said
  "unchanged: every other key" and missed this derived figure). (2) The seed-agreement
  claim for the cosine decay is restated to the measured range. (3) The scaled-MSE
  loss for the ensemble and the raw-unit outputs of Model A are now written down in
  "Units and loss scaling" — they were pinned in code and the build notes but not
  here, so a re-implementer from this file alone would have trained different
  weights. (4) The seed-purpose list gained `"heldout-kick"`. Unchanged: every key.
- **2026-10-22 — a disclosure in `prereg/prediction.md`, before the freeze and
  before any model was judged** (owner decision D19). It records that the
  build-time held-out calibration was seen (direct close to honest, the
  ensemble too narrow; one-step, training region), and that the prediction was
  deliberately left unchanged. No key in this file changed.
- **2026-10-22 — one open revision to `thresholds.json`, before the freeze and
  before any model was judged** (owner decision D21; measurement
  `build/measurements/d21-pass-mark.md`, whose recipe was committed in 4bd2728
  before anything was measured). `agreement_threshold` changes from one number,
  1.0, to one per world: **pendulum 1.63**, predator–prey 1.0 (inert, because no
  region or task of predator–prey has a switch step, so the test never runs there).
  Why: in the one place the test runs (pendulum `out-near-inverted`, control task,
  steps 4,750–5,000), the true world itself scores 0.82–1.48 against tables built
  from that region's own long runs (50 starts × 20,000 steps), so a mark of 1.0
  would fail a perfect model. The mark is 1.10 × the largest of the 100 perfect-model
  scores, rounded up. Disclosed: the same measurement found that the test cannot
  tell a forecast frozen at its start (0.32–0.80) or one with 10% too much energy
  (0.84–1.50) from the truth. A replacement statistic goes to the next design
  review. The tables the judged run uses must be built per region with 50 × 20,000,
  not the 200 × 1,000 default. Unchanged: every other threshold and every recipe key.

- **2026-12-26 — one open revision to `thresholds.json`, before the freeze and
  before any model was judged** (design review Round 11; `build/spec-corrections-backlog.md`
  A49). Written only by `python -m wmj.harness.derive_thresholds`. Two changes:
  (a) **`activity_threshold` added**, the pass mark of owner decision D21's movement
  check (a forecast past the switch step must keep moving like the truth):
  **pendulum 0.89**, predator–prey 1.0 (inert, because no region or task of
  predator–prey has a switch step). Measurement `build/measurements/d21-activity-mark.md`,
  whose recipe was committed in 19e1f74 before anything was measured: in the one
  place the test runs (pendulum `out-near-inverted`, control task, steps 4,750–5,000),
  100 sets of 200 trials of a perfect-dynamics forecast that has lost the path score
  0.9988–1.0015; the mark is 0.90 × the smallest, rounded down. A frozen forecast
  scores 0 and fails; one with 10% too much energy scores 1.01–1.02 and passes
  (already disclosed). (b) **`sharpness_hedge_threshold` re-derived for step 1**
  (owner decision 2026-12-26). Why: the error bars are now graded at step 1 only
  (owner decision D22), and the old rule, one scale-width, was inert there: the flag
  could fire only for ranges 5–500 times wider than an honest one-step range. New
  rule: 2 × 1.6449 × the RMS one-step change of each quantity over every step of
  every training trajectory (the data the models learn from, at this file's run
  seed; no model involved), the 90% range a "nothing changes" forecast would need
  to be honest one step ahead on the training data. This is not the do-nothing
  range at the home test starts: measured on the truth (mean over quantities of
  width ÷ scale), the pendulum threshold 0.00588 is about 2.6× the home trials'
  step-1 do-nothing range 0.00227, because most pendulum training states lie
  outside the home box and move faster; predator–prey 0.0211 against 0.0206,
  about 1×. Predator–prey (4.0, 2.5) → (0.0901, 0.0491);
  pendulum (π, π, 2π, 2π) → (0.00526, 0.00752, 0.0884, 0.0339). Unchanged: the
  bands, `agreement_threshold`, and every recipe key.
- **2026-12-27 — one open revision, before the freeze and before any model was
  judged** (design review Round 11; `build/spec-corrections-backlog.md` A49 items 5
  and 7; build chunk P6-C02d). Added the section "Measurement definitions": the
  settings that decide what is measured but live in code (the warm start, the
  rollout rule, the graded step, the trial count, the run and training lengths,
  the climatology tables, the divergence starts, the lever check, every task's
  tolerance and horizon, a fingerprint of the region boxes), the two unrigged
  models by name, and the reference machine set-up. `wmj run` now refuses when any
  of them, or any training constant above, differs from the code. Why: Round 11
  showed that an uncommitted edit to a task tolerance passed the freeze check,
  because the freeze locked only the files in `prereg/`. Every value written is
  the one the code already used; nothing about the measurement changed.
  Unchanged: every key above. **In plain words:** the numbers that decide what is
  measured are now written down here too, and the run stops if the code ever
  disagrees with them.
- **2026-12-27 — one open revision, before the freeze and before any model was
  judged** (design review Round 11; `build/spec-corrections-backlog.md` A49 item
  4; models ADR-M3; build chunk P6-C02d). The `matching_margin` paragraph above
  now says **publish and mark**. It used to say: "If any pair exceeds it,
  pre-registration is "not yet satisfied" and judging does not proceed
  (TC-MU5-01)", and `prediction.md` named the remedy, revising this file
  openly and re-running. Why that changed: the match can only be computed
  from evaluation trials, and no evaluation-trial number of either unrigged model may be
  computed before the freeze, while after the freeze this file never changes.
  The old rule could therefore never be followed. Now `wmj run` computes the
  match after judging; the comparison is strict (`<`, as "less than" always
  said; the code had `<=`); a cell that is not matched is published unchanged
  and marked
  "not accuracy-matched; the headline comparison is not claimed here";
  there is no recipe change and no re-run. Unchanged: the margin (0.05) and
  every key in this file. **In plain words:** if the two real models turn
  out not to be equally accurate somewhere, that result is still published
  exactly as it came out, with a plain note that the headline comparison is not
  claimed there.
