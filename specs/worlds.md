# World Model Judge — Worlds Specification

Version 1.7 · 26 December 2026 · Domain 1 of Requirements v1.5 · References: cross-cutting spec v2.1

> **Change note (v1.7 — design-review-011, owner-triaged 2026-12-26).** Round 11's rulings for the worlds (authoritative detail: `build/spec-corrections-backlog.md` A49; report `design-review/design-review-011.html`). **(1) The step-1 kick** (ADR-W2, ADR-W4): every evaluation trial in an action-axis region now carries an out-of-range kick at step 1, its size and sign taken from that step's existing draws, so no extra random numbers are drawn and every later step is unchanged. Measured before the rule, at the run seed: only 3 of 200 (predator–prey) and 0 of 200 (pendulum) such trials had one, so step-1 grading in that region would almost always have graded a step with no kick at all. This closes A17 item 3 and owner question D16: no such trial can now go unkicked. **(2) Region labels after the warm start** (§5): a trial's state axis is judged at its drawn point, and its start — one quiet true step later — may lie just outside the box. **(3) The climatology table** (§5): one per region, 50 starts × 20,000 null-action steps, 16 bins, built by `wmj.harness.climatology`, real field names, open outer edges written as `null`; the judged run keeps the tables in memory and does not write them as a separate file. **(4)** The World protocol lists `kick_rate_per_s` and `natural_cycle_length` (A17 item 1, A43 item 2), and the `dp-planning` table cell writes its bars as `\|θ₁\|` (A48 item 4). **In plain words:** in the big-kick test region every run now begins with a big kick, so the first graded step really tests the lever; a test run's region is decided where it was drawn; and the reference table is described as it is actually built. *Corrected by the A49 fix-check, pass 1 (2026-12-26):* a familiar trial is familiar "by the point it is drawn from" (§5); the header cites requirements v1.5 and cross-cutting v2.1. **In plain words:** wording aligned with the judge's disclosure list. *Corrected by the A49 fix-check, pass 2 (2026-12-26):* the divergence benchmark's starts in an action-axis region get the same forced step-1 kick as the graded trials, from their own draws (ADR-W2, ADR-W3). **In plain words:** the world's own drift line is measured under the same pushes as the test runs it is compared with. *Corrected by the A49 fix-check, pass 3 (2026-12-26):* ADR-W2 names TC-MU3-05 among its tests. **In plain words:** the step-1 kick rule now points to the test that checks it.

> **Change note (v1.6 — design-review-010, owner-triaged 2026-09-28).** The action lever is now fully specified, and measured before being pinned (authoritative detail: `build/spec-corrections-backlog.md`, "Disposition (Round 10)", R10-P6/P7). **(1) How kicks are chosen** (ADR-W2): one seeded generator, `wmj.worlds.actions.kick_sequence`, gives sparse discrete kicks — at each step a kick with probability `p_step = rate × dt` (LV 0.5/s → 0.01; pendulum 1/s → 0.002), size drawn from a named band. **(2) LV's kicks are smaller** (§4.1): trained `[−0.1, 0.1]`, out-of-range `(0.1, 0.2]` — the proposal's `[−0.5, 0.5]` at 1/s crashed the prey floor in 7 of 2,000 training runs, 477 of 2,000 high-amplitude runs and 337 of 2,000 runs with out-of-range kicks over the full horizon; the new setting crashed none of the 6,000. **(3) A third region per world, `out-large-action`** (ADR-W4): training-box starts with out-of-range kicks — the first region that can produce WD-5's action axis. **(4) The divergence benchmark now uses the same kicks** on both twins (ADR-W3), so the reference line compares like with like; the drift check stays null-action. **(5) A batched world step** (ADR-W1, §4.3): `transition_batch`, through the same `rk4_step` and one batch-aware derivative, bit-identical to `transition` (TC-WD3-04, new); `transition` now refuses batched input. **In plain words:** the pushes are now small enough never to crash predator–prey, the same kind of push is used everywhere they are compared, and the worlds can run 200 test runs at once with exactly the same answers.

> **Change note (v1.4 — design-review-005 repair).** Round 5 found `RegionSpec` (the producer the harness builds `WorldContext` from) had no declared field schema, and that `training_action_interval` was a flat `[2]` where a per-action-dimension `[a, 2]` is correct. §4.3 now gives `RegionSpec` and `Task` full field schemas and adds the action-dimension `a` to the World protocol, so the one `WorldContext` construction site has a contract to read against. This supports the models-spec fix (WorldContext now carries `scale` and a training-data channel, models spec ADR-M1). See design-review-005.html.

> **Change note (v1.3 — the design-review-004 structural repair).** Round 4 found this document was the missing third leg of the `region_labels` "unified across all three domain specs" claim (its version banner and changelog carried no trace of the Round 3 unification, because none was ever applied here). Fixed: §5 now states the canonical `{region_name, axis}` label shape verbatim, ADR-W4 states the `null`-when-in-region fourth axis value it was cited for but never contained, and §4.2 declares the pendulum's natural cycle **absent** explicitly (grounding judge spec ADR-J5's nullable `natural_units` convention) rather than leaving the field's pendulum value undefined. See design-review-004.html.

> **Change note (v1.2).** Revised after `/gvm-design-review` design-review-002 (Round 2, independent re-check under strict criteria). **The v1.1 double-pendulum equations of motion, written out explicitly to fix a Round 1 finding, contained a coefficient error**: re-deriving the equal-mass case from the Euler–Lagrange equations shows `denom1`, `denom2`, and θ̈₁'s leading gravity term all need the coefficient `(2m₁+m₂)`, which specializes to **3·m** for equal masses — the v1.1 text used `2·m` in all three places (θ̈₂'s numerator, which needs the different `(m₁+m₂)=2m` coefficient, was already correct). Because the reference implementation and TC-WD1-01's hand-verified 15-significant-digit constants were both stated to be computed from the v1.1 (buggy) formula, **the previous reference constants are invalid and must be recomputed from the corrected formula below before TC-WD1-01 can be implemented** — this is flagged explicitly rather than silently carried forward, since no test in the suite as designed could have caught the original error (it was self-consistently wrong). See design-review-002.html for the full findings.

> **Change note (v1.1).** Revised after `/gvm-design-review` design-review-001. Fixed: ADR-W1's integrator gate described comparing "the model-rollout driver's integrator" against the world's — but no model under test (models spec ADR-M1–M4) ever calls an integrator, so that component didn't exist; restated as two checks that do exist (ground-truth generator consistency, model rollout dt-alignment). The double pendulum's equations of motion, given only as "textbook" in v1.0, are now written out explicitly with a named sign convention, since TC-WD1-01's hand-verified reference values need one unambiguous source. The LV clamp-handling rule (§4.1 vs §7) is now stated once, consistently. Added the conditioned-climatology table's producer contract to §5 (judge spec v1.1 ADR-J5 needed a source for it) and a worked pendulum region-key example. See design-review-001.html for the full findings.

**What this document is.** The complete design of the two reference worlds — Lotka–Volterra and the double pendulum — including the shared integrator, the action levers, the divergence benchmark, the declared regions, and the evaluation tasks. Everything the judge later grades against is defined here.

**In plain words:** this spec builds the pretend worlds where every correct answer is knowable. It fixes the exact equations, the exact numbers, and the exact meaning of "familiar territory" and "the world's own unpredictability" — so no later stage can fudge them.

---

## Expert Panel

| Expert | Work | Role in This Document |
|--------|------|----------------------|
| Edward Lorenz | *Deterministic Nonperiodic Flow* (1963) | The divergence benchmark's whole rationale: grade against the world's own drift, not zero |
| Ernst Hairer, Nørsett & Wanner | *Solving Ordinary Differential Equations I* | Integrator selection (ADR-W1) and the drift-is-systematic argument behind WD-3's bound |
| David Goldberg | *Floating-Point Arithmetic* (1991) | Why trajectory determinism (WD-7) is an ordering discipline |
| Jolliffe & Stephenson | *Forecast Verification* | Regime-dependence of predictability — the reason WD-4 is a curve per region, not a number |
| Michael Keeling | *Design It!* | ADR format |

---

## 1. Purpose

Covers requirements **WD-1 through WD-8**. The worlds package (`wmj.worlds`, per cross-cutting ADR-003) provides: two dynamical systems with exact discretised ground truth (WD-1), a single state-and-action interface (WD-2), the shared integrator with measured drift (WD-3), the empirical divergence benchmark (WD-4), declared training/out-of-training regions for states *and* actions (WD-5), two tasks per world with different tolerances (WD-6), and byte-identical seeded trajectories (WD-7). Randomness, hidden state, and high-dimensional input are excluded (WD-8, Won't).

## 2. Architecturally Significant Requirements

- **WD-3** forces a *single shared integrator module*, used by every generator of ground truth (training data, benchmarks, evaluation truth) via one call site; models under test are direct function approximators (models spec ADR-M1) that never call an integrator at all, so the gate that matters for them checks `dt`-alignment of their rollout loop against ground truth's, not code-object identity (design-review fix, ADR-W1).
- **WD-4** forces divergence to be *measured artefacts, computed once per world per region and cached as data* — the judge receives curves as input (JU-1), so they must exist as plain arrays before judging.
- **WD-7 + NF-1** force the worlds to be pure functions of (state, action): all sampling randomness lives in the harness, none in the worlds.
- **WD-6** forces tasks to be world-owned data (name + tolerance + horizon), not judge logic — the judge reads tolerances; it never defines them.

## 3. Design Decisions

### ADR-W1 — Integrator: shared fixed-step RK4, drift measured and bounded

**Status:** Accepted. [Requirement: WD-1, WD-3] [Test: TC-WD3-01, TC-WD3-02, TC-WD3-03]

**Context:** WD-3 requires ground truth and every model to advance on the same integrator and step size, test-enforced, with the integrator's own drift in each world's conserved quantity measured and bounded over the JU-6 horizons.

**Options considered:**
1. **Fixed-step classical RK4, one shared module** — O(h⁴) local error, well-characterised (Hairer), trivially deterministic, same code for both worlds.
2. **Symplectic integrator for the pendulum (leapfrog), RK4 for LV** — near-zero energy drift for the pendulum; but two integrator families to gate, no comparable structure-preserving choice for LV's non-canonical invariant, and WD-3 demands drift be *measured and bounded*, not eliminated.
3. **Adaptive-step methods (e.g. RK45)** — rejected outright: adaptive steps make "the same step size" (WD-3) meaningless and break byte-determinism across state regions.

**Decision:** Option 1. One module `wmj.worlds.integrator` exposing `rk4_step(deriv_fn, state, dt)`.

**The WD-3 gate, precisely (design-review fix — the original wording named "the model-rollout driver's integrator," but no model under test calls an integrator at all; models.md ADR-M1 defines every contestant as a direct `(state, action) → Prediction` function approximator):** the gate is two checks, both real and both implementable against the actual architecture:
1. **Ground-truth consistency:** every ground-truth generator — `wmj.harness.benchmarks` (WD-4), training-data generation (models spec §4), and evaluation-truth generation — calls the *same* `wmj.worlds.integrator.rk4_step` function object with the *same* `dt` constant for a given world. This is checked by identity comparison (TC-WD3-01), since all three call sites genuinely exist and genuinely share code.
2. **Model dt-alignment:** the harness's model-rollout loop advances a model exactly once per ground-truth step — checked by comparing the loop's step-count-to-horizon mapping against ground truth's for the same rollout length, which is a real, checkable property of a learned model that has no integrator of its own to compare.

The negative test proves check 1 fails on a mismatched `dt` between two ground-truth call sites (TC-WD3-02).

**The batched step (design-review-010, R10-P7).** Generating 2,000 full-horizon trajectories and rolling 200 trials per region forward needs many states stepped at once. Each world has **one** batch-aware derivative function (it indexes `S[..., i]` and uses `np.sin`/`np.cos`, so it accepts a single state `[d]` or a batch `[n, d]`), used by both `transition(state, action)` (1-D only; any other shape raises `WorldInputShapeError`) and `transition_batch(states[n,d], actions[n,a])`. Both call the **same `rk4_step` function object**, so check 1 above is unchanged. Row `i` of `transition_batch` must be **bit-identical** to `transition(states[i], actions[i])` — TC-WD3-04, `np.array_equal`, n ∈ {1, 2, 7, 64, 200}, both worlds, kicked actions included. Executed (2026-09-28): bit-identical in both worlds, 25–100× faster per state; `np.sin`/`np.cos` equalled `math.sin`/`math.cos` on 2,000,000 values here — but that is library- and platform-dependent, which is exactly why it is a test, not an assumption. `transition_batch` applies the same action-range and floor checks row by row; any failing row aborts the call (§7).

**Drift bound (the TC-WD3-03 numbers):** over each world's full JU-6 horizon (§4), the relative drift of the conserved quantity under the true dynamics with null action shall stay below **1e-6 (relative)**, checked **per declared region** — never pooled across regions (design-review-009 I1/I2 correction, below). RK4 at the step sizes below sits orders of magnitude under this in preliminary hand calculation for the training regions; the bound is deliberately loose enough to be stable across platforms and tight enough that JU-6's conditioned climatology cannot be corrupted by integrator error. The measured drift curve is stored alongside the divergence benchmark and re-checked by the gate on every full run.

**The normaliser, pinned (corrected design-review-009 A7/I1/I2 — executed evidence found "relative" underspecified and the build's first fix, briefly, wrong in the opposite direction):** "relative" means relative to the conserved quantity's **own dynamic range over that region's declared box** — `max|ΔV| / (grid-max V − grid-min V, that region's box)` — computed by a deterministic grid over the box (`wmj.worlds.divergence.conserved_quantity_range`), never by pooling several regions' spans into one denominator and never sampled from the benchmark's own RNG-drawn starts. Two failure modes this rules out, both found by execution: (1) LV's invariant V(x, y) crosses zero inside the training box (values from −0.225 to +0.245 across the region), so "relative to each start's initial value" divides by numbers as small as 8e-4 and reports a drift over the bound for an absolute leak four orders of magnitude below it — an artefact of the normaliser, not a measurement; (2) an interim fix normalised by the span of *every* declared region's sampled starts pooled together, which dilutes the training region's own figure with a wider out-of-region span (design-review-009's blind panel executed this: 3.4e-8 reported where the training region alone gives ~4.7e-9) — the wrong direction for a safety gate, and entangled with the benchmark's `n_starts`/RNG for a quantity that should depend on neither. At full scale (design-review-009, executed): LV training 4.7e-9, LV out-high-amplitude 4.6e-8, pendulum training 1.3e-10, pendulum out-near-inverted 3.6e-7 — every region comfortably under the 1e-6 bound, though the chaotic out-region is not "orders of magnitude" under it (≈2.7×); the bound is real headroom there, not a formality. The literal drift-relative-to-each-start's-own-initial-value figure is still reported alongside, per region, for transparency.

**Consequences:** Energy/orbit drift exists (RK4 is not structure-preserving — Hairer) but is measured, bounded, and small relative to every task tolerance. If a future world violates the bound, the gate fails the run loudly rather than producing an untrustworthy climatology (TC-WD3-03's "fails loudly" branch).

### ADR-W2 — Action semantics: impulse at step boundary

**Status:** Accepted. [Requirement: WD-2] [Test: TC-WD2-01, TC-MU3-05]

**Context:** WD-2 requires `(state, action) → next_state`. The action must genuinely change the successor state, and the integrator must stay shared and autonomous (ADR-W1).

**Options considered:** (1) action as a forcing term inside the ODE right-hand side — makes the derivative function action-dependent and complicates the shared-integrator gate; (2) **action as an instantaneous impulse applied to the state at the step boundary, followed by one null-action integration step** — keeps the ODE autonomous, the integrator identical for truth and models, and the action's effect exact and explainable.

**Decision:** Option 2. `transition(state, action) = rk4_step(deriv, apply_action(state, action), dt)`. A null action (`0.0`) makes `apply_action` the identity, so TC-WD2-01's non-null-action-changes-outcome check is exact.

**Consequences:** The action's physical meaning is a discrete intervention ("remove rabbits now", "kick the pivot now") — which matches the essay's lever language and makes "what happens if I do this" literal.

**How action sequences are drawn — one generator for everything (design-review-010, R10-P6; backlog A15).** `wmj.worlds.actions.kick_sequence(rng, horizon, p_step, band, umax) -> float64[horizon, 1]` is pure (the harness passes a seeded `Generator`). It draws `r = rng.random((horizon, 3))` — three numbers per step, unconditionally, so the stream layout never depends on the outcomes — and at step `t` puts a kick iff `r[t,0] < p_step`; for `band="in"` the kick is `u = umax·(2·r[t,1] − 1)` (uniform on `[−umax, umax]`), for `band="out"` it is `u = s·umax·(2 − r[t,1])` with `s = +1` if `r[t,2] < 0.5` else `−1` (so `|u| ∈ (umax, 2·umax]`); every other step is the null action `0.0`. `p_step = kick_rate_per_s × dt`: **LV 0.5/s × 0.02 = 0.01, pendulum 1.0/s × 0.002 = 0.002**. `umax` is the world's trained half-width (§4). The same function draws training trajectories, evaluation trials and benchmark kicks, each from its own seed purpose (cross-cutting ADR-002 rule 2: `"train-kicks"`, `"eval-kicks"`, `"benchmark-kicks"`, indexed per trajectory/trial/start). *Why sparse:* measured, kicking every step drives both worlds far off their declared regions (LV 16/20 runs crashed; the pendulum reached ~13× its scale); an occasional kick keeps each trajectory recognisably the world while still exercising the lever. *Disclosed cost:* in LV the lever is small — the mean distance at the horizon between a kicked run and its unkicked twin is 0.12 state units in the training region (0.93 under the rejected `[−0.5, 0.5]` at 1/s). P3-C08's action-response check reports whether that is enough for the action-blind fixture to be caught.

**Where the generator is called (design-review-011, ratifying backlog A17 item 2).** The harness reaches `kick_sequence` only through `wmj.harness.kicks.seeded_kick_sequences(seeds, world_name, world, region_name, band, purpose, n, horizon)`, which draws rollout `i` from `seeds.rng_for(world, region, purpose, str(i))` at the world's `p_step` and trained `umax`, and refuses any purpose but the three above. Every world validates its regions through one shared function, `wmj.worlds.regionspec.validate_out_regions` (§7).

**The step-1 kick in an action-axis region (design-review-011, A49 item 3, owner decision "force a kick at step 1"; closes backlog A17 item 3 and owner question D16).** Every **evaluation** trial in a region that is out on the action axis — a region whose trials draw from the `"out"` band, which today is `"out-large-action"` in both worlds — carries an out-of-range kick at **step 1**, the first graded step (row `t = 0` of its sequence, the action applied to the trial's start). It is made from the numbers `kick_sequence` already draws for that row: whatever `r[0,0]` says, row 0 is kicked, with `u₁ = s·umax·(2 − r[0,1])` and `s = +1` if `r[0,2] < 0.5` else `−1`, so `|u₁| ∈ (umax, 2·umax]` exactly as for any other out-band kick. **No extra random numbers are drawn**, so rows `1..H−1` are exactly the kicks they were, and every other stream is untouched. Training trajectories and evaluation trials in the training region and the state-axis regions are unchanged; the divergence benchmark's starts in an action-axis region get the same forced step-1 kick from their own draws, so the reference is measured under the same kicks as the graded trials (ADR-W3; fix-check pass 2, 2026-12-26); the warm-up step before the start (ADR-W4, §5) is never kicked.
- **Why.** Exceptions, calibration and sharpness are now graded one step ahead only (judge ADR-J2/J3/J4, owner decision D22), and skill is a one-step score. Measured at the run seed (20260825, 200 trials per region): only **3 of 200** (predator–prey) and **0 of 200** (pendulum) `out-large-action` trials had an out-of-range kick at step 1 — every trial had one *somewhere*, but the region's one-step results would have graded steps with no kick, and `fx-brittle` scored green there, as at home.
- **Consequence.** Every action-axis trial is labelled `"action"` by construction (ADR-W4), so the case A17 item 3 raised — an `out-large-action` trial with no kick, labelled fully in-region — can no longer arise; the full-scale gate's "kicked at least once" assertion becomes the check of a guarantee. TC-MU3-05 asserts that 100% of the region's evaluation trials have `|u₁| > umax` and that `fx-brittle` lands red there at step 1; TC-WD2-02's full-scale floor check runs with the rule in place.

*In plain words:* in the test region that is about big pushes, every test run now starts with a big push, so the one-step grades in that region really are about a push the models never trained on. The push's size and direction come from random numbers already drawn for that step, so nothing else about any run changes.

### ADR-W3 — Divergence benchmark: empirical median curve per region

**Status:** Accepted. [Requirement: WD-4] [Test: TC-WD4-01, TC-WD4-02, TC-MU3-05 (the benchmark's step-1 kick in action-axis regions)]

**Context:** WD-4 requires each world to report separation growth between nearby trajectories as a measured curve, for a declared perturbation size, distance measure, and starting region — explicitly not a single rate.

**Decision — the declared quantities:**
- **Perturbation:** relative size **δ₀ = 1e-6** applied to each state dimension (state × (1 + δ₀ per-dimension, sign-alternating)).
- **Distance measure:** RMS over *normalised* state dimensions — each dimension divided by its world's declared scale vector (§4), so populations and radians are comparable. This same normalised distance is the error metric the judge uses (one metric everywhere; the judge spec references this definition).
- **Sampling:** **64 starting states** per declared region (training region and each out-region), sampled by the harness's seeded generator. **Kicks, not null actions (design-review-010, R10-P6 — Round 10 found every evaluation trial carries kicks while the reference was measured without them, so "only the gap above the line is the model's fault" compared unlike things):** start `i` of region `r` draws one kick sequence from `seeds.rng_for(world, r, "benchmark-kicks", str(i))` with that region's band, and the **same** sequence is applied to the trajectory and to its perturbed twin — the benchmark still measures the *world's* own drift (no model, no policy), now under the same kind of kicks the graded trials get. The conserved-quantity drift check (ADR-W1, TC-WD3-03) stays **null-action**, because the quantity is conserved only without kicks. Executed with kicks (2026-09-28): LV final/initial ratio 0.92 (gate 0.1–10), pendulum inverted/training at half-horizon ≈3,500× (gate ≥5×) — both sanity gates below still hold.
- **The step-1 kick applies to the benchmark too (design-review-011, A49 item 3; ruled at the A49 fix-check pass 2, 2026-12-26, recorded in A49 "Settled").** The divergence reference must be measured under the same kicks as the graded trials (the R10-P6 principle above), and in an action-axis region every graded trial now carries an out-of-range kick at step 1 (ADR-W2). So in each action-axis region (today `out-large-action` in both worlds), benchmark start `i`'s step-1 kick — row `t = 0` of its sequence, the first transition from the start — is forced out of range by the same formula as the evaluation trials: whatever `r[0,0]` says, row 0 is kicked, with `u₁ = s·umax·(2 − r[0,1])` and `s = +1` if `r[0,2] < 0.5` else `−1`, all from that start's own `"benchmark-kicks"` draws. No extra random numbers are drawn, rows `1..H−1` are unchanged, and the perturbed twin gets the same sequence. The action-axis regions' divergence curves change as a result; that is a truth-only measurement (no model), made before any model is judged. Built in P6-C02c (TC-MU3-05). *In plain words:* in the big-push region, the line showing how fast the world drifts from itself is now measured with the same big first push every test run gets, so like is compared with like.
- **The curve:** median separation at each step out to the world's JU-6 horizon, reported per region, stored as arrays `(region, step) → separation` in the divergence artefact. Median, not mean, because chaotic separations are heavy-tailed and one saturated trajectory would swamp a mean.
- **Sanity assertions built into the artefact (corrected design-review-009 A6/D3):** LV's curve is bounded and grows sub-exponentially **over the declared horizon** (asserted two-sided — TC-WD4-01: the final-to-initial separation ratio stays inside a declared band, catching an exponential runaway above it and a broken integrator collapsing the twin trajectories together below it), and the pendulum's low-energy and high-energy curves differ by a declared factor (≥5× separation at half-horizon — TC-WD4-02's regime check). **The previous wording here ("concave/linear... linear-in-phase") described a shape only visible over dozens of cycles (LV's genuine linear phase-drift shows at ≈20 cycles ≈7,000 steps); at the declared H=700 (≈2 cycles) LV's orbits are neutrally stable and the curve is flat, oscillating within roughly a 0.6×–1.4× band of its initial value — executed evidence corrected the claim to what the declared horizon actually shows.**

**Consequences:** The benchmark is data, computed by one harness command, cached under `out/benchmarks/`, and handed to the judge as arrays. Regenerating it is deterministic (seeded).

### ADR-W4 — Region declarations: closed boxes, in-region on the boundary

**Status:** Accepted. [Requirement: WD-5] [Test: TC-WD5-01, TC-WD5-02]

**Decision:** Regions are axis-aligned boxes over state dimensions and an interval over the action. Membership is **closed on the training region**: a point exactly on the training boundary is in-region (TC-WD5-01's boundary determinism). An evaluation is labelled out-of-region if *either* its start state — since the warm start, the trial's drawn point (design-review-011, below) — is outside the training state box *or* any action in its rollout is outside the trained action interval — and the label records *which axis* (`"state"`, `"action"`, or `"both"`; **`null` when the trial is fully in-region** — design-review-004 repair: judge.md's schema always carried this fourth value, but this ADR, cited as its source, never stated it), per WD-5's "say which" clause (TC-WD5-02).

**An action-axis region per world (design-review-010, R10-P6 — Round 10 found no world declared one, so no trial could ever carry the `"action"` label WD-5 and TC-WD5-02 require):** each world declares a third region, **`"out-large-action"`**, `axis="action"`: its state box is the training box, and its trials' kicks come from the out-of-range band (`band="out"` above). Every world now has three regions — `"training"`, one state-axis out-region, and `"out-large-action"` — each with its own 200 evaluation trials and 64 benchmark starts.

**Which point is labelled, and the step-1 kick (design-review-011, ratifying backlog A43 item 6 and applying A49 item 3).** A trial's region is the region its point was **drawn** in; the trial's start is that drawn point after one quiet step of the true world (the warm start, models ADR-M1). The **state axis is judged at the drawn point**, the point the region's box was drawn for — so a start the quiet step carried just outside its box keeps its drawn point's label (§5 gives the counts). The **action axis** is judged over the trial's kicks, as before. In an action-axis region every evaluation trial carries an out-of-range kick at step 1 (ADR-W2), so its label is `"action"` (or `"both"` for a state-and-action region) by construction, never `null`. *In plain words:* a test run belongs to the region it was drawn in, and in the big-kick region every run is guaranteed its big kick.

## 4. Component Design — the two worlds, exactly

### 4.1 Lotka–Volterra (foxes and rabbits)

**Equations:** dx/dt = αx − βxy, dy/dt = δxy − γy, with x = prey, y = predator.

| Constant | Value | Meaning |
|---|---|---|
| α, β, γ, δ | 1.0, 0.4, 0.8, 0.2 | growth/predation/death/conversion; equilibrium at (γ/δ, α/β) = (4.0, 2.5) — **do not use as the §8 TC-WD1-01 reference point (design-review-009 I4/D1): both derivatives are exactly zero there, so RK4 of an identically-zero field returns the input unchanged for any correct or incorrect integrator implementation, catching only a wrong-constant bug, never an integrator bug. §8 pins (4.5, 2.0) instead.** |
| dt | 0.02 | step size (shared, WD-3); near-equilibrium period ≈ 2π/√(αγ) ≈ 7.0 time units ≈ 351 steps |
| Horizon H | 700 steps (14.0 time units, ≈2 cycles) | rollout + JU-6 + drift-measurement horizon |
| Scale vector | (4.0, 2.5) | normalisation for the shared distance measure (equilibrium values) |
| Conserved quantity | V(x,y) = δx − γ·ln x + βy − α·ln y | the "orbit" WD-3 bounds and JU-6 conditions on |
| Action | u = Action[0] ∈ [−1.0, 1.0] (declared full range), prey impulse: x ← x + u, a floor breach aborting per §7 (the earlier "max(x + u, 0.05)" wording contradicted §7's abort rule and the built code; corrected design-review-010) (design-review Minor fix: `u` below is shorthand for the single component of the `Action` type cross-cutting §Data-Model Overview declares as `float64[1]`) | the lever: remove (u<0) or add (u>0) rabbits; floor keeps populations positive |
| State floor | both dimensions clamped ≥ 0.05 after every step | LV populations are positive by construction; the clamp is a guard against an unphysical excursion — every clamp activation aborts the run it occurs in, per §7's single rule (design-review fix: this used to read merely "logged," contradicting §7's "aborts"; one rule now, no exceptions by run type) |

**Regions (WD-5):** training region name `"training"`, states x ∈ [2.0, 6.0] × y ∈ [1.0, 4.0]; out-region name **`"out-high-amplitude"`**, states x ∈ [8.0, 12.0] × y ∈ [4.0, 6.0] (high-amplitude orbits); action-axis region **`"out-large-action"`**, states = the training box. Trained actions u ∈ **[−0.1, 0.1]**; out-of-range actions |u| ∈ **(0.1, 0.2]** (design-review-010, owner decision "smaller/rarer kicks", measured: at kick rate 0.5/s over the full 700-step horizon, 2,000 runs each of training/in-range, out-high-amplitude/in-range and training/out-of-range crashed the floor **0** times; the earlier [−0.5, 0.5] at 1/s crashed 7, 477 and 337. The high-amplitude orbits dip to prey ≈ 0.34 against a 0.05 floor, which is what forces kicks this small). Kick rate **0.5 per second** of world time (`p_step = 0.01`).

**Tasks (WD-6):**
| Task | Kind | Tolerance τ (normalised distance, §3 ADR-W3) | Description |
|---|---|---|---|
| `lv-control` | control (tight) | 0.10 | hold prey inside the band [3.5, 4.5] by working the lever; predictions graded to tight tolerance |
| `lv-planning` | planning (loose) | 0.40 | will prey crash below 1.0 within the horizon; predictions graded to loose tolerance |

### 4.2 Double pendulum

**Equations, written out explicitly (design-review fix — "textbook equations of motion" left the sign convention ambiguous; several physically-equivalent, numerically-different parameterizations exist, and TC-WD1-01's 15-significant-digit hand-verified reference values need exactly one to check against).** Angles θ₁, θ₂ measured from the downward vertical, positive counter-clockwise; equal masses m₁ = m₂ = m, equal lengths l₁ = l₂ = l:

```
Δ = θ₁ − θ₂

denom1 = l·(3·m − m·cos(2Δ))
denom2 = l·(3·m − m·cos(2Δ))   # same closed form, second link

θ̈₁ = ( −g·(3·m)·sin(θ₁) − m·g·sin(θ1 − 2·θ2)
        − 2·sin(Δ)·m·(ω₂²·l + ω₁²·l·cos(Δ)) ) / denom1

θ̈₂ = ( 2·sin(Δ)·(ω₁²·l·(2·m) + g·(2·m)·cos(θ1)
        + ω₂²·l·m·cos(Δ)) ) / denom2
```

(the standard equal-mass, equal-length double pendulum EOM, as derived via the Euler–Lagrange equations for this coordinate/sign convention — the exact form above, not a differently-signed equivalent, is what the reference implementation and the hand-verified TC-WD1-01 constants are computed from. **Design-review-002 correction:** the general-mass formula's denominator and θ̈₁'s leading gravity term carry the coefficient `(2m₁+m₂)`, not `(m₁+m₂)` — for equal masses this is `3·m`, not `2·m`. θ̈₂'s numerator genuinely does use `(m₁+m₂)=2·m` and was already correct in v1.1; only `denom1`, `denom2`, and θ̈₁'s first term changed. Verified independently by re-deriving from the Euler–Lagrange equations and by cross-checking against the general two-mass form specialised to `m₁=m₂=m`.)

**Energy, explicitly:**

```
E(θ1, θ2, ω1, ω2) = m·l²·ω1² + 0.5·m·l²·ω2² + m·l²·ω1·ω2·cos(Δ)
                     − (2·m)·g·l·cos(θ1) − m·g·l·cos(θ2)
```

State (θ₁, θ₂, ω₁, ω₂).

| Constant | Value | Meaning |
|---|---|---|
| m₁ = m₂ | 1.0 kg | link masses |
| l₁ = l₂ | 1.0 m | link lengths |
| g | 9.81 m/s² | gravity |
| dt | 0.002 s | step size (shared, WD-3) |
| Horizon H | 5000 steps (10.0 s) | rollout + JU-6 + drift-measurement horizon |
| Scale vector | (π, π, 2π, 2π) | normalisation for the shared distance measure |
| Conserved quantity | total mechanical energy E(θ₁, θ₂, ω₁, ω₂) | the "energy shell" WD-3 bounds and JU-6 conditions on |
| Action | u = Action[0] ∈ [−2.0, 2.0] rad/s, pivot impulse: ω₁ ← ω₁ + u | the lever: kick the first joint's angular velocity |
| Angles | stored unwrapped (not mod 2π) | distance and the flip task need the winding; reporting may display wrapped |
| Natural cycle | **none — declared absent, not omitted** (design-review-004 repair) | the double pendulum is chaotic with no natural period; JU-7's `natural_units` is therefore `null` for this world (judge spec ADR-J5's nullable convention), unlike LV, whose near-equilibrium period is declared in §4.1 |

**Regions (WD-5):** training region name `"training"`; out-region name **`"out-near-inverted"`** (design-review fix — the naming convention was demonstrated only for LV in v1.0; region names are the join key models.md's `region_labels` and this document's own §5 artefacts use to pick a specific curve/table, so every out-region needs one, named for what makes it out-of-distribution): states θ₁, θ₂ ∈ [−0.3, 0.3] rad, ω₁, ω₂ ∈ [−0.5, 0.5] rad/s (low-energy, near-regular) for training; θ₁ ∈ [2.5, π] (near-inverted, chaotic regime), θ₂ ∈ [−0.3, 0.3], ω ∈ [−0.5, 0.5] for `"out-near-inverted"`; action-axis region **`"out-large-action"`**, states = the training box. Trained actions u ∈ [−1.0, 1.0]; out-of-range |u| ∈ (1.0, 2.0] (unchanged — the pendulum has no floor; 300 full-horizon runs with kicks crashed none). Kick rate **1.0 per second** (`p_step = 0.002`).

**Tasks (WD-6):**
| Task | Kind | Tolerance τ | Description |
|---|---|---|---|
| `dp-control` | control (tight) | 0.05 | hold the tip near a target angle; tight grading |
| `dp-planning` | planning (loose) | 0.30 | will the first link flip (unwrapped \|θ₁\| exceeds π) within the horizon; loose grading |

Tolerances are quantitatively different within each world by construction (TC-WD6-01); band-edge classification uses ≤ (closed), so exact-boundary values pass deterministically (TC-WD6-02).

### 4.3 The world interface (WD-2)

```
World (protocol, wmj.worlds.base):
  d: int                      # state dimensionality
  a: int                      # action dimensionality (LV a=1, pendulum a=1 — see §4.1/§4.2)
  dt: float                   # shared step size (the WD-3 constant)
  transition(state, action) -> next_state        # pure; ADR-W2 semantics; 1-D only (WorldInputShapeError otherwise)
  transition_batch(states[n,d], actions[n,a]) -> next_states[n,d]
                                                 # design-review-010: same rk4_step, same derivative;
                                                 # row i bit-identical to transition(states[i], actions[i]) (TC-WD3-04)
  conserved(state) -> float                      # V or E; used by WD-3 gate and JU-6
  regions() -> RegionSpec                        # training + out boxes, state and action
  tasks() -> tuple[Task, ...]                    # name, kind, tolerance, horizon
  scale: float64[d]                              # per-state-dimension normalisation vector (ADR-W3)
  kick_rate_per_s: float                         # design-review-011 (A17 item 1): kicks per second of world time;
                                                 #   the harness computes p_step = kick_rate_per_s × dt (ADR-W2)
  natural_cycle_length: float | None             # design-review-011 (A43 item 2): LV 2π/√(αγ) time units (§4.1);
                                                 #   pendulum None — declared absent, not omitted (§4.2)
```

**`RegionSpec` and `Task`, given their field schema (design-review-005 repair — Round 5 found `RegionSpec` was named as the producer the harness builds `WorldContext` from, but its fields were never declared, unlike every other cross-package type; a builder had to invent them):**

```
RegionSpec (frozen dataclass, wmj.worlds.base):
  training_state_box: float64[d, 2]     # per-state-dimension [low, high] of the WD-5 training box
  training_action_interval: float64[a, 2]  # per-action-dimension [low, high] of the trained action range
  out_regions: tuple[OutRegion, ...]    # each: {region_name: str, axis: "state"|"action"|"both",
                                        #        state_box: float64[d,2], action_box: float64[a,2]}
      # region_name is the world's declared out-region vocabulary (§5); "training" is reserved
Task (frozen dataclass, wmj.worlds.base):
  name: str                   # "lv-control" | "lv-planning" | "dp-control" | "dp-planning"
  kind: str                   # "control" | "planning"
  tolerance: float            # τ, normalised distance (ADR-W3)
  horizon: int                # the task's evaluation horizon in steps
```

The **harness** reads `training_state_box`, `training_action_interval`, and `scale` straight off `RegionSpec`/`World` to construct each `WorldContext` (models spec ADR-M1) — one producer, one construction site; the field names above are that construction's contract. `Task` and `RegionSpec` are frozen dataclasses in `wmj.worlds.base`. Worlds hold **no mutable state and no RNG** — `transition` is a pure function, which is what makes TC-WD7-01's cross-process byte-identity achievable and TC-WD7-02's injected-RNG mutation detectable.

**Note on `training_action_interval`'s shape (design-review-005):** it is `[a, 2]` — per-action-dimension, not a flat `[2]`. Both worlds declared here have `a = 1`, so it is a single `[1, 2]` row today; the per-dimension shape is stated so a later multi-action world needs no schema change (the same generalise-without-change discipline §5 applies to region labels). `WorldContext` mirrors this shape (models spec ADR-M1).

## 5. API Boundary Contracts

The divergence artefact — the shape the judge and reporting consume (produced by `wmj.harness.benchmarks`, serialized canonically per cross-cutting ADR-002):

```json
{
  "world": "lv",
  "perturbation": 1e-06,
  "distance": "rms-normalised",
  "regions": {
    "training": {"steps": [0, 1, "...", 700], "median_separation": [0.0, 1.1e-06, "..."]},
    "out-high-amplitude": {"steps": ["..."], "median_separation": ["..."]}
  },
  "drift": {
    "per_region": [
      {"region": "training", "conserved_rel_drift_max": 4.7e-09,
       "conserved_rel_drift_max_vs_initial": 1.6e-06, "within_bound": true},
      {"region": "out-high-amplitude", "conserved_rel_drift_max": 4.6e-08,
       "conserved_rel_drift_max_vs_initial": 4.2e-08, "within_bound": true}
    ],
    "bound": 1e-06, "within_bound": true
  },
  "seed": 20260825, "n_starts": 64
}
```

Field names, nesting, and units are fixed here; the judge spec references this contract rather than restating it. **Nullability, stated (code-review-001, Panel B):** `conserved_rel_drift_max_vs_initial` is `float | null` — it is the transparency-only "relative to each start's own initial value" figure, and a start whose invariant is exactly `0.0` has no such ratio; if every sampled start in a region lands there the field is `null`, never `inf`/`NaN` (which the canonical serializer refuses, ADR-002 rule 4). Every other numeric field in this artefact is a non-null finite float. Consumers must type this one field accordingly, as they do `natural_units: null` in the judge spec. A trajectory artefact is simply `float64[H+1, d]` plus the action sequence `float64[H, a]`. Note the `steps` array runs 0..H inclusive (`H+1` entries) — judge spec §4 matches this exactly rather than the earlier, mismatched `[H]` shape, so every step-indexed curve in the system (divergence, error-vs-horizon) shares one zero-based origin.

**The region label, canonical shape stated here as well as cited (design-review-004 repair — Round 4 found cross-cutting.md claiming this shape was "cited by worlds/models/judge specs alike" while this document, the label's own producer spec, described it only in prose):** every trial the harness hands to the judge carries one label of the exact shape

```
{"region_name": "training" | "out-high-amplitude" | "out-near-inverted" | "out-large-action" | <any declared region key>,
 "axis": "state" | "action" | "both" | null}
```

— `region_name` naming exactly one key in the `regions` object above, never a bare in/out boolean, and `axis` per ADR-W4's four-value convention (`null` = fully in-region). Identical, field for field, to judge spec §4's `region_labels` entry shape and models spec §5's boundary example. This is what lets the judge and reporting pick the correct divergence curve and climatology bin table for a given trial now that each world declares two out-regions (one state-axis, plus `"out-large-action"` on the action axis — design-review-010); the mechanism needed no change to take the second.

**The state axis is judged at the drawn point; a start may lie just outside the box (design-review-011, ratifying backlog A43 item 6).** The label is computed from the trial's **drawn point** (`label_trial(spec, region, drawn_point, kicks)`) and its kicks, not from its start. The warm start's one quiet true step (models ADR-M1) can carry a start just outside the box its point was drawn in. Such a trial keeps its drawn point's label, and is judged as part of that region. Measured 2026-12-26 at the run seed (20260825, 200 trials per region, true worlds only), starts outside the box their point was drawn in:

| World | Region | Starts outside their own box | Starts inside the training box |
|---|---|---|---|
| predator–prey | `training` | 4 of 200 | 196 of 200 |
| predator–prey | `out-high-amplitude` | 26 of 200 | 0 of 200 |
| predator–prey | `out-large-action` | 1 of 200 | 199 of 200 |
| pendulum | `training` | 0 of 200 | 200 of 200 |
| pendulum | `out-near-inverted` | 5 of 200 | 0 of 200 |
| pendulum | `out-large-action` | 2 of 200 | 198 of 200 |

A state-axis out-region's starts that leave its box still lie outside the training box (0 of 200 inside it, in both worlds), so "unusual" still means unusual. A "familiar" (training-region) trial is familiar by the point it is drawn from (one quiet step before grading begins); its rollout can drift out of the training region later, so its long-horizon results are partly extrapolation — the verdict discloses this (JU-10, the ADR-J7 list). `fx-brittle` decides "at home" at the same drawn point (models ADR-M4), so the fixture and the label agree on the state axis for every trial. *In plain words:* a test run's region is decided where it was drawn; the one quiet step that follows can nudge a few runs just over their box's edge, and those runs still count for the region they were drawn in.

**The conditioned-climatology table (design-review fix — this artefact was consumed by the judge spec's ADR-J5 but never given a producer contract here, the section reserved for exactly that; recipe corrected design-review-011, ratifying backlog A36 and A39 item 15 and settling A36 item 5):** produced by `wmj.harness.climatology.build_climatology_table`, **one table per declared region** (owner decision D21). For each region: **50 starts** drawn in that region's box (`seeds.rng_for(world, region, "climatology-starts")`), each run **20,000 null-action steps** by the true world — **1,000,000 pooled samples** — and binned by the world's own `conserved()` value into **16 equal-population bins**. The 15 inner edges are the pooled samples' `k/16` quantiles (k = 1..15); a value exactly on an edge belongs to the bin above it; the outermost two bins are open-ended, so every value has a bin. Each bin records the population mean and standard deviation (`ddof=0`) of its states, in the world's own units, and its sample count. The build refuses a degenerate reference: fewer than 16 distinct conserved values, tied edges, a bin with fewer than 50 samples, a bin whose spread in some quantity is not above 1e-9 × the larger of that quantity's bin mean (in size) and the world's scale, or a non-finite conserved value. *Why not the earlier recipe:* "one continuous 200,000-step trajectory from the training region's centre" cannot work, because in both worlds that centre is a resting point — the run never moves and has one conserved value, no bins and no spread (A36); and the interim 200 starts × 1,000 steps was too short for even the true world to agree with its own table at a 5,000-step task's late steps (D21, `build/measurements/d21-pass-mark.md`).

The table, as built (predator–prey, `training` region; the values are the real first and last bins at the run seed 20260825, rounded to four figures here for display):

```json
{
  "world": "lv",
  "reference_region": "training",
  "reference_starts": 50,
  "steps_per_start": 20000,
  "reference_run_steps": 1000000,
  "bin_method": "equal-population",
  "n_bins": 16,
  "bins": [
    {"invariant_range": [null, -0.2208], "mean": [4.002, 2.501], "sd": [0.2024, 0.1130], "n_samples": 62500},
    "...(14 inner bins)",
    {"invariant_range": [-0.001629, null], "mean": [3.993, 2.487], "sd": [2.166, 1.210], "n_samples": 62500}
  ]
}
```

- **`reference_run_steps`** is the total pooled sample count, `reference_starts × steps_per_start` (A36 item 7), not one run's length.
- **Open outer edges are written as `null`** (A36 item 5, settled design-review-011). In memory the outer edges are −∞ and +∞; the project's one serializer refuses non-finite numbers (cross-cutting ADR-002 rule 4), so the written form is `null` — as the lower edge, "no lower limit"; as the upper edge, "no upper limit". `-Infinity` is never written. `serialisable_table` makes the written form and `judge_tables` reads either form.
- **Not written as a separate artefact.** `wmj run` builds the tables in memory, measures each true state's bin at every step (`measure_invariant_bins`, TC-JU6-02), and hands the judge the tables converted to its units (each bin's `mean` and `sd` divided by the world's `scale`, backlog A30). It does not write the tables out as a file of their own; today `serialisable_table` is called only by the tests. A table written to disk later uses the `null` form above.

Field names and the open-outer-bin convention are fixed here; the judge spec's ADR-J5 references this contract rather than restating it. *In plain words:* the reference for "does the forecast still look like the world?" is made, for each region, from fifty long runs of the true world, sorted by the world's conserved quantity into sixteen equal-sized groups; for each group it records the typical state and how much states vary.

## 6. Integration Points

- **→ models:** models are trained on trajectory datasets the harness generates by sampling training-region starts and trained-range actions (models spec owns the recipe; the *regions* are owned here).
- **→ judge:** the judge receives task tolerances, the divergence curves, and region labels as plain data (JU-1) — never a `World` object.
- **→ harness:** the WD-3 gate, the drift check, and benchmark generation run in `wmj.harness`; worlds expose the pieces (`conserved`, `dt`, integrator identity) the gates inspect.

## 7. Error Handling & Edge Cases

- **One rule, no scope exceptions (design-review fix — v1.0 said clamp activations were merely "logged" in §4.1 but "abort loudly" in this section, and never said whether training-data generation counted as one of the aborting scopes):** any LV state-floor clamp activation, and any pendulum energy-drift bound violation, aborts the run it occurs in — loudly, with the clamp/drift event logged in the abort message — whether that run is benchmark generation, training-data generation, or a judged evaluation. It means the region/action declarations allowed an unphysical excursion, which is a spec bug to fix (tighten the region or action bounds), never data to train on or grade against; tolerating a clamped state anywhere would silently corrupt MU-7/MU-8's determinism-and-honesty guarantees.
- `transition` called with an action outside the world's declared full range → `ActionRangeError` (the declared range is the world's contract; out-of-*trained*-range is legitimate and labelled, out-of-*declared*-range is a caller bug).
- Region boxes are validated at construction: training box strictly inside the state-floor-safe domain; out-region disjoint from training box on at least one axis (for the action-axis region `"out-large-action"`, the disjoint axis is the action band).
- **Kick safety is tested, not assumed (design-review-010, R10-P6).** Every kick sequence is seeded, so the real training-data job and every evaluation and benchmark rollout either always pass the floor or always fail it — at build time, loudly. TC-WD2-02 (new) runs the pinned generator at full scale in every declared region (2,000 training trajectories; 200 trials and 64 benchmark starts per region) and asserts no floor breach. A failure is a spec bug (tighten the kick band or rate, openly, before the freeze), never a run to filter out.
- `transition` given anything but a 1-D state → `WorldInputShapeError` (design-review-010: it used to return a wrong-shaped array silently).

## 8. Testing Strategy

| Concern | Cases |
|---|---|
| Ground truth correctness | TC-WD1-01 (hand-verified reference values, both worlds) |
| Action lever real | TC-WD2-01 |
| Kicks never breach the floor, full scale, every region (design-review-010) | TC-WD2-02 |
| Integrator gate + drift | TC-WD3-01, TC-WD3-02 (negative), TC-WD3-03 |
| Batched step bit-identical to the single step (design-review-010) | TC-WD3-04 |
| Divergence curve shape + regime dependence | TC-WD4-01, TC-WD4-02 |
| Region labelling incl. action axis | TC-WD5-01, TC-WD5-02 |
| Task distinctness + boundary determinism | TC-WD6-01, TC-WD6-02 |
| Byte-identical trajectories | TC-WD7-01, TC-WD7-02 (negative) |

**Hand-verified reference values for TC-WD1-01 (corrected design-review-009 A1/A2 — both filled from the build's executed evidence, each independently re-derived a second time before being pinned here):**

- **LV:** one step from **(4.5, 2.0)**, u=0, dt=0.02, giving `(4.517962843950525, 2.0040760496001093)`. *(4.0, 2.5) — this document's own §4.1 equilibrium — is unsuitable: both derivatives are exactly zero there, so this case would only ever catch a wrong dynamics constant, never a broken integrator, since RK4 of an identically-zero field returns its input unchanged regardless of whether the four-stage weighting is implemented correctly. (4.5, 2.0) has genuinely nonzero derivatives (dx/dt=0.9, dy/dt=0.2) and lies inside the declared training box. Computed by two independent plain-Python RK4 implementations of the exact equations in §4.1 (no NumPy, no shared code with `wmj.worlds.lv`), matching to every printed digit.*
- **Pendulum:** one step from (0.1, 0.1, 0, 0), u=0, giving `[0.0999980412811115, 0.0999999999872539, -0.0019587061423893717, -2.5492225466702998e-08]`. *(The pre-review v1.1 formula's `2·m` coefficients were wrong — design-review-002 — and no recomputed value had been pinned here since. This one is computed from the corrected EOM (§4.2) by two independent plain-Python RK4 implementations, matching to all 16 printed significant digits.)*

Both values are embedded as constants to floating-point tolerance in the corresponding unit tests.

---

## Changelog

| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-08-25 | Initial version. All world constants pinned; integrator ADR decided (RK4 fixed-step, drift bound 1e-6 relative). |
| 1.1 | 2026-08-25 | Design-review fixes (design-review-001): WD-3's gate restated as two real checks (ground-truth call-site identity; model dt-alignment) since no model calls an integrator; double-pendulum EOM and energy written out explicitly with a named sign convention; LV clamp-handling unified into one rule with no run-type exceptions; named every region (including the pendulum's out-region, previously unnamed) as the join key judge/models specs use; added the conditioned-climatology table's producer contract to §5. |
| 1.2 | 2026-08-30 | Design-review fixes (design-review-002, Round 2): corrected a coefficient error in the v1.1 double-pendulum EOM (`denom1`/`denom2`/θ̈₁'s gravity term needed `3·m`, not `2·m`, for equal masses) — the v1.1 formula was self-consistently wrong and undetectable by any test as designed; flagged the TC-WD1-01 pendulum reference constant as invalid and requiring recomputation from the corrected formula. |
| 1.3 | 2026-08-30 | Design-review-004 structural repair: canonical `{region_name, axis}` label shape stated verbatim in §5; ADR-W4 gains the `null` axis value judge.md always cited it for; pendulum's natural cycle declared absent explicitly (§4.2), grounding the nullable `natural_units` convention. |
| 1.4 | 2026-08-31 | Design-review-005 repair: `RegionSpec` and `Task` given full field schemas (§4.3) so the `WorldContext` construction site has a producer contract; `training_action_interval` shape corrected from flat `[2]` to per-action-dimension `[a, 2]`; action-dimension `a` added to the World protocol. |
| 1.5 | 2026-09-04 | Design-review-009 repair, post-construction (verdict: Build with caveats), reconciling `build/spec-corrections-backlog.md`'s executed evidence: §8's TC-WD1-01 reference points pinned — LV moved off its own degenerate equilibrium (4.0, 2.5) to (4.5, 2.0), the pendulum's previously-unrecorded recomputed value filled in, both independently re-derived twice (A1/A2); ADR-W3's divergence-growth wording corrected from "grows roughly linearly" (falsified at the declared horizon — LV's orbits are neutrally stable and the curve is flat over H=700, not H≈7,000) to "bounded / sub-exponential," asserted two-sided (A6); ADR-W1's drift-bound normaliser pinned exactly — per declared region, from a deterministic grid over that region's own box, never pooled across regions (an interim fix had pooled them, diluting the training region's figure — executed and corrected within the same round, A7/I1/I2); §5's worked drift example updated to the corrected per-region shape. |
| 1.6 | 2026-09-28 | Design-review-010 (owner-triaged): sparse seeded kicks from one generator (ADR-W2); LV action intervals shrunk to [−0.1, 0.1] / (0.1, 0.2] at 0.5/s after full-horizon crash measurements (§4.1); `out-large-action` region per world (ADR-W4); kicked divergence benchmark, drift check still null-action (ADR-W3); batched world step + TC-WD3-04, TC-WD2-02 (ADR-W1, §4.3, §7). Banner corrected (it still read v1.4 after v1.5). |
| 1.7 | 2026-12-26 | Design-review-011 (owner-triaged; backlog A49): every evaluation trial in an action-axis region carries an out-of-range kick at step 1 from that step's existing draws, closing A17 item 3 / D16 (ADR-W2, ADR-W4); `seeded_kick_sequences` and `validate_out_regions` named (A17 item 2); labels judged at the drawn point, starts that leave their box after the warm start counted at the run seed (ADR-W4, §5); the climatology table restated as built — per region, 50 × 20,000, 16 bins, real keys, open edges as `null`, not written as its own artefact (§5; A36, A39 item 15); `kick_rate_per_s` and `natural_cycle_length` in the World protocol (§4.3); `\|θ₁\|` escaped in the `dp-planning` row (A48 item 4). |

---

*Developed using the Grounded Vibe Methodology*
