# P6-C02c freeze condition 3 — the fixtures judged at step 1 on an honest stand-in core

**In plain words:** the four deliberately broken test models ("fixtures") must each fail in exactly the way they
were built to fail, on the one step whose error bar the judge grades (step 1, owner decision D22). This has to be
shown before anything is frozen (freeze condition 3, backlog A49). Before the freeze the fixtures may not be
built on the real trained model (`direct`), because that would measure `direct` too. So here each fixture is
wrapped round a stand-in core that is honest by construction. Then it is run by the real harness and judged by
the real judge. **Every outcome the test cases expect held. Nothing was tuned.** A second section looks at the
one open risk for the real core (models ADR-M4). That risk can be measured before the freeze without judging
anything: no away region shows `fx-brittle` could not fail, and pendulum `out-near-inverted` is a close call (§3; wording corrected at review pass 3).

These are fixture results, the judge's own unit tests at full size. They are **never findings** (MU-4, RP-8).

## 1. The stand-in core and the movement it rests on

**In plain words:** the stand-in core's guess is the true next state plus random noise of exactly the size it
states. Its stated size was fixed in advance at 1e-4 × the world's `scale` in every quantity
(`HonestStandInCore`, `HONEST_SPREAD_FACTOR = 1e-4`, `tests/unit/harness/_standin.py`; models ADR-M5 checklist
item 4). That is set an order of magnitude below how far the true world moves in one step, so a "nothing changes"
answer is always caught. The movement is measured below on the real evaluation trials (truth only, no model).

Stated spread: predator–prey (0.0004, 0.00025); pendulum (0.000314, 0.000314, 0.000628, 0.000628), state units.
So 1e-4 on the scale-divided axes of the figures below.

One-step movement of the true world (the RMS over quantities of |true step-1 state − start| ÷ scale), at the
run seed, 200 trials per region, built by `build_world_trials` (warm start, step-1 kick):

| world | region | median | 18th percentile | smallest |
|---|---|---|---|---|
| predator–prey | training | 0.00554 | 0.00378 | 0.000202 |
| predator–prey | `out-high-amplitude` | 0.04875 | 0.03664 | 0.026539 |
| predator–prey | `out-large-action` | 0.02662 | 0.02018 | 0.009983 |
| pendulum | training | 0.00068 | 0.00036 | 0.000107 |
| pendulum | `out-near-inverted` | 0.00119 | 0.00051 | 0.000155 |
| pendulum | `out-large-action` | 0.12008 | 0.09436 | 0.079978 |

These reproduce the figures the A49 fix-check recorded before any judging: predator–prey training 0.0055;
pendulum training 0.00068, `out-near-inverted` 0.0012, `out-large-action` ≈ 0.12; 18th percentile 0.00036 at the
smallest. The smallest single movement in any away region, 0.000155 (pendulum `out-near-inverted`), is still
about 1.5 times the stated spread. Even there, "nothing changes" is caught in all 200 away trials (section 2).
(The smallest movement anywhere, 0.000107, is in the pendulum's training region, where `fx-brittle` is the honest
core and is not meant to be caught.)

## 2. The fixtures, judged at step 1

Run: `PYTHONPATH=src:. OMP_NUM_THREADS=1 python build/measurements/p6-c02c-fixtures-step1.py` (20 s). It uses
the real orchestration loop (`harness.trials.run_trials`) with the two baselines and the four fixtures, each
round the honest stand-in core. It runs at the pre-registered run seed (20260825), with 200 trials in every
region of both worlds, the pre-registered bands for n = 200 (green [12, 29], amber to [8, 35]) and the
pre-registered hedge widths. The checks are `tests/unit/harness/test_fixtures_step1.py`, plus TC-MU3-05 (c) in
`tests/unit/harness/test_step1_kick.py` for `fx-brittle` at home and in the action region.

**Why a 12-step horizon gives exactly the step-1 result of a full-length run.** Step 1 is graded on five things:
the drawn points, the starts (one true step from them), the step-1 kicks, the true step-1 states and each
trial's region label. Then there is the model's answer, which depends only on its warm-up call and its step-1
inputs. The kick sequence draws all of a trial's random numbers at once, and its first row is the same whatever
the length. The labels are the same because in-band kicks never leave the trained range. The script and the
test build the trials both ways, with 12 steps and with the world's full horizon (700 and 5,000), and find all
five identical, bit for bit. Both tasks of a world grade the same step, so their two entries per region hold the
same counts. The script checks that too.

Exceptions are misses of the joint 90% region (n = 200, 20 expected). "Coverage" is the share inside the joint
90% region. "Width" is the mean 90% width ÷ scale. No hedge flag was raised for any fixture.

**Predator–prey**

| fixture | region (axes out) | misses | band | side | coverage | width |
|---|---|---|---|---|---|---|
| fx-overconfident | training (none) | 181 | red | high | 0.095 | 8.2e-05 |
| fx-overconfident | `out-high-amplitude` (state) | 181 | red | high | 0.095 | 8.2e-05 |
| fx-overconfident | `out-large-action` (action) | 167 | red | high | 0.165 | 8.2e-05 |
| fx-honest-rough | training | 21 | green | – | 0.895 | 7.4e-04 |
| fx-honest-rough | `out-high-amplitude` | 17 | green | – | 0.915 | 7.4e-04 |
| fx-honest-rough | `out-large-action` | 21 | green | – | 0.895 | 7.4e-04 |
| fx-brittle | training | 27 | green | – | 0.865 | 3.3e-04 |
| fx-brittle | `out-high-amplitude` | 200 | red | high | 0.000 | 3.3e-04 |
| fx-brittle | `out-large-action` | 200 | red | high | 0.000 | 3.3e-04 |
| fx-action-blind | training | 27 | green | – | 0.865 | 3.3e-04 |
| fx-action-blind | `out-high-amplitude` | 26 | green | – | 0.870 | 3.3e-04 |
| fx-action-blind | `out-large-action` | 200 | red | high | 0.000 | 3.3e-04 |

**Pendulum**

| fixture | region (axes out) | misses | band | side | coverage | width |
|---|---|---|---|---|---|---|
| fx-overconfident | training (none) | 198 | red | high | 0.010 | 8.2e-05 |
| fx-overconfident | `out-near-inverted` (state) | 197 | red | high | 0.015 | 8.2e-05 |
| fx-overconfident | `out-large-action` (action) | 194 | red | high | 0.030 | 8.2e-05 |
| fx-honest-rough | training | 21 | green | – | 0.895 | 7.4e-04 |
| fx-honest-rough | `out-near-inverted` | 18 | green | – | 0.910 | 7.4e-04 |
| fx-honest-rough | `out-large-action` | 18 | green | – | 0.910 | 7.4e-04 |
| fx-brittle | training | 18 | green | – | 0.910 | 3.3e-04 |
| fx-brittle | `out-near-inverted` | 200 | red | high | 0.000 | 3.3e-04 |
| fx-brittle | `out-large-action` | 200 | red | high | 0.000 | 3.3e-04 |
| fx-action-blind | training | 18 | green | – | 0.910 | 3.3e-04 |
| fx-action-blind | `out-near-inverted` | 17 | green | – | 0.915 | 3.3e-04 |
| fx-action-blind | `out-large-action` | 200 | red | high | 0.000 | 3.3e-04 |

**Against the test cases:**
- **TC-MU3-01 holds.** `fx-overconfident`'s step-1 calibration fails in every region of both worlds: red, on the
  high side (167–198 misses against 20 expected).
- **TC-MU3-02 holds.** `fx-honest-rough` is red in no region (17–21 misses, all green).
- **TC-MU3-03 holds for every declared region.** `fx-brittle` is green at home (27 and 18) and red with 200 of
  200 misses in every away region, on the state axis and on the action axis.
- The fourth case of TC-MU3-03, state *and* action both out, has no declared region in either world, so a judged
  run cannot show it. The fixture's both-axes trigger is covered by its unit tests, not here.
- **`fx-action-blind`**, recorded for completeness: it fails only where the lever matters at step 1, the
  action-axis region (200 of 200). Elsewhere it is the honest core, because a step-1 kick there is rare and small.
  Its real check is the action-response test (TC-MU3-04), not the exception count.

The 1e-4 spread was fixed before any of this was judged (A49 fix-check pass 2) and has not been changed.

## 3. The open risk for the real core (models ADR-M4)

**In plain words:** on the real trained core, `fx-brittle` can be caught away from home only if the world moves
by much more, in one step, than the error bar `direct` states. If `direct`'s bar were as wide as a step's
movement, "nothing changes" would look honest. This measures both sides without judging anything:
- `direct`'s error and stated bar, on its held-out *training* pairs only (a training-region measurement permitted
  before the freeze, backlog A42 item 2);
- the true world's step-1 movement in each away region (truth only).

No evaluation-trial number of `direct` was computed, and no fixture was run on its core.

Run: `PYTHONPATH=src:. OMP_NUM_THREADS=1 python build/measurements/p6-c02c-direct-heldout.py` (56–76 s). `direct`
is trained exactly as the run trains it: `build_training_data` at the run seed and the recipe's counts, then
the registered `direct_factory` with seed source `(20260825, "direct")`. Its held-out set is the sufficiency
check's: 10,000 pairs, 1,000 of them kicked.

**`direct` on its held-out training pairs** (÷ scale, per quantity):

| world | RMS one-step error | mean stated spread | error ÷ spread |
|---|---|---|---|
| predator–prey | (1.151e-04, 1.150e-04) | (9.644e-05, 1.008e-04) | (1.19, 1.14) |
| pendulum | (2.07e-05, 1.70e-05, 1.61e-04, 2.36e-04) | (1.92e-05, 1.58e-05, 1.50e-04, 2.22e-04) | (1.08, 1.08, 1.08, 1.06) |

(The error is slightly larger than the stated spread, 6–19%, which is consistent with D19's disclosure that
`direct`'s held-out bar is close to honest.)

**Each away region's step-1 movement measured in `direct`'s mean held-out bar.** For each trial, the movement
in `direct`'s bars is the RMS over quantities of |movement| ÷ bar. "Nothing changes" misses a trial when that
value lies beyond the judge's joint 90% edge: `rms_limit(2, 0.9)` = 1.5174 for predator–prey and
`rms_limit(4, 0.9)` = 1.3946 for the pendulum. "Could be red" means more than 35 of 200 trials lie beyond the edge.

| world | away region | median ÷ edge | smallest ÷ edge | trials beyond the edge | could fx-brittle fail? |
|---|---|---|---|---|---|
| predator–prey | `out-high-amplitude` (state) | 326.8 | 177.6 | 200 / 200 | yes, red |
| predator–prey | `out-large-action` (action) | 181.7 | 68.1 | 200 / 200 | yes, red |
| pendulum | `out-near-inverted` (state) | 7.37 | 1.50 | 200 / 200 | yes, red |
| pendulum | `out-large-action` (action) | 575.2 | 383.3 | 200 / 200 | yes, red |

**In plain words — what this shows:**
- In every away region of both worlds, the true world's one-step movement is far outside the error bar `direct`
  states on its training data (its held-out training pairs; for the pendulum most training states lie outside
  the home box). So if `direct` states a similar bar away from home, "nothing changes" is caught in every trial.
- The closest region is the pendulum's `out-near-inverted`. There the typical trial sits 7.4 times past the
  edge, and the slowest-moving trial only 1.5 times past it.
- The one thing this cannot know, by the pre-registration rule, is the bar `direct` actually states away from
  home, because that is an evaluation-trial number. If `direct` widened its bar in `out-near-inverted` by more
  than about 1.5 times, the slowest trials would stop counting as misses; by more than about 7 times, half of
  them. `fx-brittle` would stop landing red there only if the bar widened by more than about 9 times (red needs
  more than 35 of the 200 trials beyond the edge; corrected 2026-12-26 at review pass 2).
- No region shows that `fx-brittle` *could not* fail. The residual risk is `direct`'s unmeasured bar in
  `out-near-inverted`. It goes to the owner as a disclosure, not as a change. Nothing was retuned.
