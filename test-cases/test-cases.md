# World Model Judge — Test Cases

Version 1.8 · Derived from Requirements v1.5 (26 December 2026 — design-review-011, the pre-freeze review)

> **Change note (v1.8, 26 December 2026 — design-review-011, owner-triaged 2026-12-26).** Applies the Round 11 rulings (detail: `build/spec-corrections-backlog.md` A49; report `design-review/design-review-011.html`). The central change: a model states an error bar for one step ahead only, so calibration, sharpness, the hedge flag and exceptions are graded at step 1 (`horizon_step` = 1); the free-running rollout still drives the error curve, trust horizons and climatology agreement. **Amended:** TC-JU4-01 (evaluated one step ahead); TC-MU3-01/02/03 (graded at step 1; TC-MU3-02's fixture is wrapped round a core whose own one-step bar is honest; TC-MU3-03 relies on the forced step-1 kick); TC-JU8-02 (exactly 90%-calibrated, not 95%); TC-JU9-01, TC-JU10-01 and TC-RP-CARD-01 (the ADR-J7 list, word for word, in order, with no count); TC-JU9-03 (adds `is_exception == (outcome_distance > band_hi)`); TC-MU5-01 (an unmatched cell is published and marked, never refused); TC-MU7-01 (the warm start: drawn point and graded start both checked); TC-RP1-01 (what Chart 1 now draws, RP-1 v1.5); TC-RP7-01 (after the one-time clone setup); TC-NF1-10 (every seed purpose the code uses); TC-NF2-01 (timed first with real-size stand-ins; over budget is reported, not an abort); TC-MU9-01(a) (backlog A43 item 5); TC-NF6-10 (`wmj.harness.serialize`, backlog A39 item 24). **New (13):** TC-MU3-05, TC-MU3-06, TC-MU5-06, TC-MU6-10, TC-MU6-11, TC-MU6-12, TC-JU6-03, TC-JU7-03, TC-JU9-04, TC-RP7-03, TC-NF1-11, TC-NF4-04, TC-NF4-05. New and amended cases carry an **In plain words** line. **In plain words:** the tests now check each error bar at the one step it was stated for, and every new freeze safeguard has a test that fails if the safeguard is missing. *Corrected by the A49 fix-check, pass 1 (2026-12-26):* TC-MU3-01/02/03/05's judged halves run on an honest stand-in core, not a perfect one; TC-RP7-03 adds the later-commit and changed-code checks; TC-NF1-11 checks the recorded environment against `reference_environment` and does not refuse `OPENBLAS_NUM_THREADS=1`; TC-MU6-11 lists `reference_environment`; TC-JU12-01/04 follow the purity guard as built (A37, D8); TC-RP7-01 names the private terms; TC-NF4-05 adds that `wmj verify` still runs with zero terms; TC-JU6-03 adds the non-moving-truth refusal; TC-RP2-01 (zero floor) and TC-RP3-01 (`horizon_step` must be 1) are extended; TC-JU4-01 says "the joint region at each level". **In plain words:** an independent re-read tightened the cases so each one tests what the corrected specs now say. *Corrected by the A49 fix-check, pass 2 (2026-12-26):* TC-MU3-01 pins the stand-in core's stated spread (1e-4 × `scale`; pointers in TC-MU3-02/03/05); TC-MU3-05 adds (d), the benchmark's step-1 kicks; TC-NF1-11 defines "matches" and adds that `wmj verify` refuses the same overrides; TC-MU3-06's plain words say "drawn from". **In plain words:** the tests now fix the stand-in's error bar in advance and check the benchmark's pushes too. *Corrected by the A49 fix-check, pass 3 (2026-12-26):* TC-NF1-11 refuses `wmj run`, not `wmj verify`, on a `reference_environment` mismatch, and TC-MU6-11 says so; TC-MU1-03/04 cover `fx-brittle`'s latch (compared after the same warm-up); TC-MU6-10(b) says what "untracked" means; TC-RP7-01 names `wmj verify` as the reader's command; TC-RP7-03 names the marked block of `results.html`; WD-4's coverage row adds TC-MU3-05 (d); the totals list the cases amended at the fix-check. **In plain words:** the tests now say which command refuses the wrong machine, and check that the brittle test model's memory starts clean for every run.

> **Change note (v1.7, 28 September 2026 — design-review-010, owner-triaged).** Eleven new cases and two rewrites, each for a mechanism Round 10 pinned (detail: `build/spec-corrections-backlog.md`, "Disposition (Round 10)"). New: **TC-WD2-02** (kicks never breach the floor, full scale, every region), **TC-WD3-04** (batched world step bit-identical to the single step), **TC-MU1-04** (`predict_batch` rows bit-identical to `predict`), **TC-MU5-04** (β-NLL gradient matches its written formula), **TC-MU5-05** (the M-sufficiency test is outcome-independent), **TC-MU6-06** (one freeze, ever), **TC-MU6-07** (the freeze commit is the commit-of-record, recorded in metadata), **TC-MU6-08** (not frozen → refused), **TC-MU6-09** (recipe kick/interval keys equal the world constants), **TC-MU7-03** (one harness-drawn training subsample, exact kick count, shortfall refused), **TC-NF1-10** (the seven new seed purposes are distinct). Rewritten: **TC-MU6-01** and **TC-MU6-04** now anchor to the freeze commit instead of each file's first-added commit. **In plain words:** every new rule from the recipe revision has a test that would fail if the rule were broken.

> **Change note (v1.6, 5 September 2026 — post-construction: design-review-009 + code-review-001 + B1).** Three cases added by the executed build's own design review (TC-MU2-03 degenerate-spread phantom-gate; TC-NF6-10 reporting import gate; TC-NF6-11 metaclass structural-ban phantom-gate), and one accepted from outside the project (TC-MU3-04, the action-blind check + fixture, B1 — the one-layer-up analogue of TC-WD2-01, sourced from arXiv 2605.27589, routed through the front door before any build). The first code review (code-review-001) then wired every new case's requirement/case ID into its test's name, the convention this project relies on elsewhere. 104 IDs, 102 live (TC-NF6-05, TC-NF1-06 tombstones). See design-review-009.html and code-review-001.html.

> **Change note (v1.5, 31 August 2026 — design-review-008 repair, execution-verified).** Three new cases, each backed by a run proof: TC-NF6-09 (models→judge/reporting import gate — the same undisclosed asymmetry TC-NF6-07/08 closed for worlds/harness); TC-NF1-08 (seed-key non-str rejection — the sibling type-representation collision TC-NF1-07's colon fix left open, executed: `component_key(1,"a") == component_key("1","a")` before the fix); TC-NF1-09 (each `JudgeInput` carries every region a world declares, `n_trials = N × region count` — replaces TC-NF1-06, whose "one region per call" claim Round 8 found contradicted the multi-region `region_labels` design stable since Round 3; TC-NF1-06 tombstoned). Rewrites: TC-NF1-01 now pins ten *separate-process* runs, not ten in-process calls (executed: an in-process cached unseeded-RNG value passed ten "consecutive runs" while varying across processes — a phantom-gate risk for exactly the residual TC-JU12-04 depends on it catching); TC-JU12-04's disclosed residual narrowed (Round 8 executed the harness patched at both module and private-submodule level and found the Round 7 residual's own named example, `Generator(PCG64())` → `getrandom()`, is now actually caught — the residual is `ctypes` and pre-capture only, not both); TC-MU9-01(c)'s clean-pass fixture extended to cover `from wmj.models.base import SeedSource` (a literal join-and-compare implementation false-positived on the harness's own sanctioned import). 100 IDs, 98 live (TC-NF6-05, TC-NF1-06 tombstones). See design-review-008.html.

> **Change note (v1.4, 31 August 2026 — design-review-007 repair, execution-verified).** Eight new cases, each backed by a mechanism run before it was written: TC-NF6-08 (models→harness import gate — the layering the `SeedSource`-in-`models.base` design depends on, previously unenforced); TC-NF1-07 (seed-key colon rejection — the join is not injective across a `:`); TC-NF1-05/TC-NF1-06 (orchestration loop, cross-cutting ADR-004: paired eval starts across models, and one region per `JudgeInput` with n_trials=N — the harness-partitioning gap open since Round 5); TC-MU6-04 (prereg content-invariance — an honestly-dated second commit tuning the recipe now fails, executed with git); TC-MU6-05 (is_baseline is prereg-exempt but not a comparator); TC-JU12-04 (purity-harness disclosed residual: `ctypes`/`getrandom` uncatchable in-process, byte-identity is the backstop — BC-4); TC-RP7-02 (SVG byte-identity across processes needs `svg.hashsalt`+`metadata Date:None`, executed). Rewrite: TC-MU9-03 pinned to `cli.main(["list-models"])` so the argv→dispatch routing is exercised (Round 7 showed the "entry function" wording passes even with a broken subcommand table). 97 IDs, 96 live (TC-NF6-05 tombstone). See design-review-007.html.

> **Change note (v1.3, 31 August 2026 — design-review-006 repair, execution-verified).** The enforcement-mechanism cases now match mechanisms that were *run* before being written: TC-JU12-01 corrected to mutate-in-place (the `sys.modules` swap was executed failing), with TC-JU12-02 confirmed to fire and TC-JU12-03 added for numpy's C clock; TC-NF4-01 corrected to `--batch` (the `--batch-check` form emits no content — executed) with a plant-and-detect can-fail proof; TC-NF1-03 verified and TC-NF1-04 (two-implementation `component_key` convergence) added; TC-MU4-02 now rebuilds `direct` via `seeds.rng_for` (executed bit-identical); TC-MU9-03 made buildable via in-process `list-models`; TC-MU6-03 (per-model prereg) and TC-MU7-02 (seed-purpose independence) added; TC-JU9-01 now lists nine mandatory groups (adds `limitations`). Four new cases (TC-JU12-03, TC-NF1-04, TC-MU6-03, TC-MU7-02): 89 IDs, 88 live. See design-review-006.html.

> **Change note (v1.2, 31 August 2026 — design-review-005 repair session).** Six new cases wired to their chunks: TC-NF6-07 (models→worlds import gate — the claim the WorldContext ADR was built on, previously unenforced), TC-MU9-03 (the CLI path routes through the registry), TC-JU12-02 (runtime-purity phantom-gate — a `__globals__`-routed `os` read the guard must catch), TC-NF1-03 (seed derivation is content-addressed — no shift on roster change), TC-MU4-02 (fixture inner net weight-identical to `direct`), TC-RP-CARD-01 (the model card is rendered). Rewrites: TC-JU12-01 specified as the load-bearing effect-guarding purity control (the static AST lint no longer claims completeness — Round 5 executed reflection escapes it cannot see); TC-WD3-01 corrected to assert shared-ground-truth-integrator + dt-alignment (not the impossible "model used the identical integrator class"); TC-JU4-01 and TC-MU3-03 updated to the region-key shape and the both-axes `fx-brittle` scenario; TC-MU9-01 teardown clears `sys.modules` and force-registers before snapshot, part (c) joins module+name; TC-NF6-02/04 reframed as lint (completeness disclaimed). Three `<spec-value>` placeholders filled from the settled specs (N=200, 600 s, `{numpy, matplotlib}`). 85 IDs, 84 live (TC-NF6-05 tombstone). See design-review-005.html.

> **Change note (v1.1, 31 August 2026 — design-review-004 repair session).** TC-MU9-01 rewritten to mechanism v3: the Round 3 version wrote its stub into the real production `wmj/models/` directory (its own designed-to-fail case could leave a phantom model behind for a later real run to execute), proved nothing about the production code path, and used an identifier-grep with the same string-evasion weakness the NF-6 gate's history proves fatal. The TC-NF6 family restructured from denylist to allowlist + fixture corpus (cross-cutting spec v1.4): four rounds of enumerated "bad shapes" were each evaded within one round by a shape nobody enumerated; the allowlist has no omission problem, and the evasion-fixture corpus makes the gate's completeness claim executable instead of prose. TC-NF6-05 is superseded (tombstone — absorbed by TC-NF6-03's wholesale `numpy.random` ban); the stale "69 cases total" in the header paragraph (a v1.0 number three additions old) is corrected to the greped count.

---

## How to read this document

Each requirement gets at least one test case. Every case has a stable ID
(`TC-{REQ-ID}-{NN}`), names the technique it uses, and is written as
Given/When/Then. Cases are marked **executable** (a script can pass/fail it
mechanically) or **judged** (a human or reviewer reads the output and decides
— true for anything about plain-language quality). A case marked
**negative/phantom-gate** exists specifically to prove the gate it's paired
with can actually fail, not just always pass — the review board's own finding
that a gate with no fail-case is a gate that's never been tested.

Where a requirement depends on a number Open Questions 1, 2, or 5 haven't
fixed yet (exception-band thresholds, sample size, runtime budget), the case
is written against the *property* the number must satisfy, with the number
itself left as `<spec-value>` — filled in once the technical spec sets it,
never guessed here.

**Coverage discipline (no silent caps):** every Must requirement gets at
least one case below. 128 case IDs total, of which two (TC-NF6-05, TC-NF1-06) are
superseded tombstones, leaving 126 live cases — count verified by
`grep -c '^\*\*TC-'`, not carried forward by arithmetic (re-run at design-review-011; the previous "115"/"104"/"100"/"97"/"89"/"85"/"79"/"69"
here were exactly such carried-forward numbers, stale by later additions; design-review-009
added three — TC-MU2-03, TC-NF6-10, TC-NF6-11 — closing two orphan fail-loud
mechanisms with no phantom-gate case and reporting's missing import gate).
Depth varies deliberately: single
cases for straightforward requirements, two to three for the requirements
this project's own risk assessment or the review board flagged as
credibility-fatal (fixtures never-findings, pre-registration, the blind
judge, calibration honesty, exception counting, and every place a prior
finding showed a "phantom gate" was possible). Read the traceability matrix
at the end to see the full map; nothing is silently dropped.

Wont's (WD-8, MU-10) get no case — they describe what's deliberately absent,
not a behaviour to verify. JU-13 (no learned component) is the one
Won't that *is* mechanically checkable, so it gets one.

---

## Domain 1 — Worlds

**TC-WD1-01** · scenario test · executable
Given the Lotka–Volterra world and the double pendulum world, each with a declared initial state,
When the world's transition function is called with no action,
Then both return a next state computed from the known closed-form/numerically-integrated equations, matching a hand-verified reference value to floating-point tolerance.

**TC-WD2-01** · scenario test · executable
Given any world,
When its transition function is called with a state and an action,
Then it returns a next state that differs from the no-action case whenever the action is non-null — proving the interface is genuinely `(state, action) → next_state`, not a disguised `(state) → next_state` forecaster.

**TC-WD2-02 (kicks never breach the floor — full scale, every region)** (new, design-review-010) · scenario test · executable
Given each world's pinned kick generator (worlds ADR-W2: rate, band, `umax`) and the run's real seeds,
When the full-scale workloads are generated — 2,000 training trajectories, and per declared region 200 evaluation trials and 64 benchmark starts (both twins), each over the full horizon with its own seeded kick sequence —
Then no LV state-floor check fires and every pendulum state stays finite. A failure here is a spec bug (tighten the band or rate, openly, before the freeze), never a run to filter out. Measured before pinning (2026-09-28): the rejected LV setting (`[−0.5, 0.5]` at 1/s) crashed 7, 477 and 337 of 2,000 runs in the training, high-amplitude and out-of-range cases; the pinned one (`[−0.1, 0.1]` at 0.5/s) crashed none.

**TC-WD3-01** (rewritten design-review-005) · scenario test · executable
Given the world's shared integrator `wmj.worlds.integrator.rk4_step` and every ground-truth generator that must use it — `wmj.harness.benchmarks` (WD-4), training-data generation (models §4), and evaluation-truth generation,
When each generator's integrator call site is inspected and each is advanced one step from the same state,
Then all use the *same* `rk4_step` function object and the same step size `dt` — an identity check on the integrator and dt-alignment (worlds ADR-W1). **This does NOT assert a "model used the identical integrator class" (design-review-005 fix — Round 5 found the v1.1 wording asserted a property worlds.md's own ADR-W1 declares impossible: no model under test calls an integrator at all, since models are direct `(state, action) → Prediction` approximators; the checkable WD-3 property is that every *ground-truth* path shares one integrator, plus the model's `dt` matches the world's, TC-WD3-02 being the mismatched-dt negative).**

**TC-WD3-02 (negative/phantom-gate)** · boundary/mutation test · executable
Given the WD-3 integrator-match check,
When it is deliberately run against a model configured with a different step size,
Then the check must fail. (If it passes, WD-3's gate is a phantom — this case is the proof it actually inspects something.)

**TC-WD3-03** · scenario test · executable
Given the shared integrator advancing each world's conserved quantity (pendulum energy, LV orbit) over the rollout horizons JU-6 uses,
When drift in that quantity is measured against a declared bound,
Then the drift stays within bound, or the run fails loudly rather than silently producing an untrustworthy climatology reference.

**TC-WD3-04 (the batched world step is bit-identical to the single step)** (new, design-review-010) · property-based test · executable
Given each world's `transition` and `transition_batch` (worlds ADR-W1, §4.3),
When a batch of `n` states with actions — including non-null kicks from both bands — is stepped with `transition_batch`, for n ∈ {1, 2, 7, 64, 200}, and each row is also stepped alone with `transition`,
Then every row is equal under `np.array_equal` (exact, no tolerance), both calls go through the same `rk4_step` function object, and `transition` given a 2-D input raises `WorldInputShapeError` instead of returning a wrong-shaped array. (Executed before pinning: bit-identical in both worlds; `np.sin`/`np.cos` matched `math.sin`/`math.cos` on 2,000,000 values here — platform-dependent, which is why this is a test.)

**TC-WD4-01** (reworded design-review-009 A6/D3 — executed evidence corrected the growth claim) · scenario test · executable
Given two trajectories from the same world started a declared small distance apart,
When their separation is measured at each step out to the rollout horizon,
Then the result is a curve (separation vs. step), not a single scalar rate — and for Lotka–Volterra specifically, the curve is bounded and grows sub-exponentially over the declared horizon (proving the fix that replaced the old single-"rate" wording actually holds), asserted **two-sided**: the final-to-initial separation ratio stays inside a declared band (neither an exponential runaway above it nor a broken integrator collapsing the twin trajectories together below it). **The previous wording, "grows roughly linearly," was falsified by execution (design-review-009): LV's orbits are neutrally stable, so the curve is genuinely flat over the declared H=700 horizon — the linear phase-drift the original wording named is real but only visible over ~20 cycles (≈7,000 steps), not the declared horizon. A test asserting monotone/linear growth at H=700 would fail on correctly-behaving code — the exact implementability trap this correction closes.**

**TC-WD4-02** · equivalence partitioning · executable
Given the double pendulum at a low-energy (near-regular) start and a high-energy (chaotic) start,
When WD-4's divergence curve is computed for each,
Then the two curves differ meaningfully — proving the benchmark is regime-dependent, not a single constant misapplied across energy levels.

**TC-WD5-01** · boundary value analysis · executable
Given a world's declared training region (states and actions) and at least one declared out-of-region start,
When an evaluation rollout is launched from a state just inside the boundary and one just outside it,
Then the harness correctly labels each as in-region / out-of-region.

**TC-WD5-02** · equivalence partitioning · executable
Given a model trained only on a declared action range,
When it is evaluated on a state inside the training region but with an action outside the trained action range,
Then the harness flags this as an out-of-region evaluation on the *action* axis, not silently treated as in-region because the state was familiar.

**TC-WD6-01** · scenario test · executable
Given a world's declared task list,
When inspected,
Then at least two tasks exist — one control, one planning — and their error tolerances are quantitatively different (tight ≠ loose), not two tasks with the same number relabeled.

**TC-WD6-02** · boundary value analysis · executable
Given the tight-tolerance control task's target band,
When a trajectory value sits exactly on the band's edge,
Then the pass/fail classification at that exact boundary is deterministic and documented (not an off-by-one ambiguity).

**TC-WD7-01** · scenario test · executable
Given a fixed seed,
When a world's trajectory is generated twice, in two separate processes,
Then the two outputs are byte-identical.

**TC-WD7-02 (negative/phantom-gate)** · mutation test · executable
Given the WD-7 determinism check,
When a deliberately unseeded random call is injected into the world's step function,
Then the byte-identical check must fail. (Same phantom-gate proof as WD-3.)

---

## Domain 2 — Models Under Test

**TC-MU1-01** · scenario test · executable
Given any model under test,
When it predicts a next state,
Then the returned uncertainty is in the single declared fixed format (per-dimension mean + spread, per MU-1's pre-registered choice) — not a format that varies by model.

**TC-MU1-02** · equivalence partitioning · executable
Given two different models under test,
When each returns its uncertainty,
Then both use identical units and dimensional structure, so JU-4/JU-8 can compare them without a conversion step.

**TC-MU1-03** (added post-design-review) · scenario test · executable
Given a model instance run through one rollout with a given action sequence, then `reset()`, then run through a second rollout with a different action sequence,
When the second rollout's predictions are compared against a fresh instance of the same model run on the same second action sequence,
Then the two match exactly — proving `reset()` actually clears rollout-local state rather than silently leaking it across rollouts, which would corrupt JU-8's independent-trials assumption undetected by any other case in this document. This includes `fx-brittle`'s latch: after `reset()`, a trial drawn inside the box is not predicted 'away' because the previous trial was.

**TC-MU1-04 (batched prediction is bit-identical to one-at-a-time)** (new, design-review-010) · property-based test · executable
Given every registered model with `stateless = True` (models ADR-M1),
When `predict_batch` is called on n states and actions, for n ∈ {1, 2, 7, 64, 200}, and each row is also predicted alone with `predict`,
Then means and spreads are equal under `np.array_equal`, row for row — and a stateful model (`linear`) declares `stateless = False` and is never batched. (Executed before pinning: NumPy's BLAS multiply changed the last bit for odd batch sizes; the `einsum` prediction path did not — this case is what keeps the prediction path honest on every machine.) For `fx-brittle`, whose home-or-away answer is latched by the first call after `reset()` (models ADR-M4), each path is compared after the same warm-up: `reset()`, the warm-up call on the same drawn points (`predict_batch` on all rows; `predict` per row, each after its own `reset()`), then the compared call. If P6-C02c makes it `stateless = False`, it is treated like `linear`.

**TC-MU2-01** · scenario test · executable
Given a model's verdict computation,
When the persistence and linear-extrapolation baselines are missing from the input,
Then the judge refuses to compute a verdict rather than silently proceeding without the comparison (the GVM "refuse when required evidence is missing" pattern, applied directly to MU-2's own "no verdict shall be issued without comparing" wording).

**TC-MU2-02 (supporting)** · scenario test · executable
Given the two baselines run on both worlds,
When their one-step skill scores are computed,
Then both baselines score below any competent model under test — a sanity floor confirming "beats nothing-changes" is a real, non-trivial bar. (Validates the baselines are non-trivial; primary coverage of MU-2's own "no verdict without comparing" clause is TC-MU2-01.)

**TC-MU2-03 (negative/phantom-gate)** (new, design-review-009 A8/I6) · mutation test · executable
Given a baseline's spread fit (persistence or linear) presented with a training set whose one-step changes/residuals are constant in some dimension (zero variance) or too few to estimate a sample standard deviation from,
When the fit is attempted,
Then it raises `DegenerateSpreadError` rather than emitting a zero-width or non-finite spread — proving the fail-loud guard actually fires, not merely that it is present in the code (the same phantom-gate discipline applied elsewhere, e.g. TC-WD3-02, to every fail-loud mechanism in this project). Both baselines are covered by the same guard (`ddof=1`, sample std, per ADR-M2/ADR-M3's shared Bessel correction — design-review-009 C1 found an earlier build pinned this for persistence only, leaving linear on the population default with no guard at all; this case locks both).

**TC-MU3-01** (amended design-review-011) · scenario test · executable
Given the overconfident-but-accurate fixture,
When it is judged, with calibration and exceptions **evaluated one step ahead (`horizon_step` = 1, the only step for which a model states a range — MU-1; judge ADR-J2/ADR-J4)**,
Then its step-1 calibration fails (its exception rate exceeds what its stated confidence implies) despite a good raw-accuracy score — the fixture doing its one job. *(Design-review-011: the case was previously judged at the task horizon, 700 or 5,000 steps out, where every model fails, so it proved nothing. The judged half runs on an honest stand-in core before the freeze — P6-C02c, freeze condition 3 — and on the real core at P6-C03. The honest stand-in core is the true next state plus seeded Gaussian noise of exactly the core's stated spread, so the core's one-step bar is honest by construction (a zero-error core cannot be used: round it `fx-overconfident` never misses and `fx-honest-rough`'s bar is √5/2 times too wide). Its stated spread is fixed in advance at 1e-4 × the world's `scale` in every quantity, in both worlds — an order of magnitude below the smallest one-step movement of the true world measured before any judging (median one-step movement as RMS ÷ scale: predator–prey training 0.0055; pendulum training 0.00068, `out-near-inverted` 0.0012, `out-large-action` ≈ 0.12; 18th percentile 0.00036 at the smallest), so that `fx-brittle`'s "nothing changes" answer cannot pass as honest at step 1. It is recorded in the P6-C02c handover with that measurement and is never changed after a judged result is seen. (Fix-check pass 2, 2026-12-26.))*
**In plain words:** a model that is accurate but claims too much certainty is caught on the one step it gave a range for.

**TC-MU3-02** (amended design-review-011) · scenario test · executable
Given the honest-but-less-accurate fixture, **wrapped round a core whose own one-step bar is honest** (the fixture's bar is honest only if its core's own bar is; A49 item 1),
When it is judged, with calibration and exceptions **evaluated one step ahead (`horizon_step` = 1)**,
Then **no region lands red at step 1** (each region's step-1 exception entry is green or amber), even though its raw accuracy is worse than TC-MU3-01's fixture — proving ranking by accuracy alone would invert the correct order. *(Design-review-011: measured at the old graded step, this honest fixture, round a perfect core, was inside its stated 90% region about 0–1% of the time and could never pass; at step 1 it was about 94–96% (A49, correction to A43 item 7). Green is not required: a slightly wide bar may land in low-side amber. The judged half runs on an honest stand-in core (the true next state plus seeded Gaussian noise of exactly the core's stated spread, its stated spread fixed in advance at 1e-4 × the world's `scale`; see TC-MU3-01) before the freeze — P6-C02c, freeze condition 3 — and on the real core at P6-C03.)*
**In plain words:** a rougher model that is honest about its roughness is not marked red on the step it gave a range for, while the cocky model is.

**TC-MU3-03** (strengthened design-review-005; amended design-review-011) · scenario test · executable
Given the `fx-brittle` fixture (in-region-good/out-of-region-catastrophic),
When it is exercised on **all four WD-5 region cases** — state-in/action-in, state-out/action-in, state-in/action-out, state-out/action-out (design-review-005: Round 5 found the v1.1 case only checked the pure in-region and pure out-region ends, never the mixed cases the Round-4 both-axes trigger fix exists for, so an implementer could ship the pre-fix state-box-only trigger and still pass) — and **judged per region at step 1 (`horizon_step` = 1), with the forced out-of-range kick at step 1 in every action-axis evaluation trial (TC-MU3-05; worlds ADR-W2/ADR-W4)**,
Then only the fully-in-region case (state-in **and** action-in) scores good, and every case where *either* axis is out-of-region scores bad — proving the trigger covers both WD-5 axes (models ADR-M4), and that the region split (JU-4), not the aggregate score, is what surfaces the failure. *(Design-review-011: without the forced kick, only 3 of 200 predator–prey and 0 of 200 pendulum action-axis trials carried an out-of-range kick at step 1, so `fx-brittle` scored good there; and without the latch of TC-MU3-06 it treated familiar runs that drifted out of the box as "away". The judged half runs on an honest stand-in core (the true next state plus seeded Gaussian noise of exactly the core's stated spread, its stated spread fixed in advance at 1e-4 × the world's `scale`; see TC-MU3-01) before the freeze — P6-C02c, freeze condition 3 — and on the real core at P6-C03.)*
**In plain words:** the model that is good at home and bad away is graded on the step it gave a range for, and every "unusual lever" test run really pulls an unusual lever on that step, so the failure shows up wherever either the start or the lever is unfamiliar.

**TC-MU3-04 (action-response check + action-blind fixture)** (new, design-review-009 B1) · scenario test · executable
Given the action-blind fixture (a model that ignores its action input) and a genuine action-responsive model,
When each is given one starting state and two different actions drawn from the training region and the harness's action-response check is applied,
Then the action-blind fixture is flagged (its two predictions are identical whichever action it was given) and the responsive model passes (its two predictions differ by more than floating-point noise for at least one probe) — proving the harness checks that a *model* under test actually responds to its action, the one-layer-up analogue of TC-WD2-01's world-lever check, and that the fixture does its one job (labelled fixture, never a finding — MU-4/RP-8). The pass/fail rule is the one fixed in MU-3 before any model was built (MU-6/JU-11).

**TC-MU3-05 (every action-axis evaluation trial pulls an unusual lever at step 1)** (new, design-review-011) · scenario test · executable
Given each world's action-axis region (today `out-large-action` in both worlds) and the run's real seeds, with the step-1 out-of-range kick of worlds ADR-W2/ADR-W4 (its size and sign taken from that step's existing kick draws, so no extra random numbers are consumed),
When the region's 200 evaluation trials and 64 divergence-benchmark starts are generated, and `fx-brittle` is judged in that region at step 1 (`horizon_step` = 1),
Then (a) **every** trial has |u₁| > `umax` (the trained action half-width) at step 1 — 200 of 200, in both worlds; (b) steps after 1, and every training trial, carry exactly the kicks they carried before the change, and the same streams are drawn (no extra random numbers); (c) `fx-brittle`'s step-1 exception entry in that region is red; and (d) **the divergence benchmark's kicks follow the same rule** (worlds ADR-W3; fix-check pass 2, 2026-12-26): each of the region's 64 benchmark starts has |u₁| > `umax` at step 1, made by the same formula from that start's own `"benchmark-kicks"` draws, its perturbed twin gets the identical sequence, rows after step 1 are unchanged, and no extra random numbers are drawn — so the reference is measured under the same kicks as the graded trials. Measured before the change (A49 item 3): 3 of 200 (predator–prey) and 0 of 200 (pendulum) trials had such a kick at step 1, and `fx-brittle` scored green there. The judged part (c) runs on an honest stand-in core (the true next state plus seeded Gaussian noise of exactly the core's stated spread, its stated spread fixed in advance at 1e-4 × the world's `scale`; see TC-MU3-01) before the freeze (P6-C02c) and on the real core at P6-C03.
**Trace:** MU-3, WD-5 (the action axis), WD-4 (the benchmark kicks); worlds ADR-W2/ADR-W3/ADR-W4; A49 item 3 and its "Settled" benchmark-kicks ruling; closes A17 item 3 (D16).
**In plain words:** a test run labelled "unusual lever" really pulls an unusual lever on the one step that is graded, so a model that fails away from home is caught there; and the world's own drift line in that region is measured with the same push.

**TC-MU3-06 (`fx-brittle` decides home or away once per trial)** (new, design-review-011) · scenario test · executable
Given `fx-brittle` (models ADR-M4) and a training-region trial whose drawn point lies inside the training box but whose rollout — the model fed its own guesses — later leaves the box,
When the trial runs (the warm-up call at the drawn point after `reset()`, then the scored rollout),
Then `fx-brittle` keeps predicting as "at home" for the whole trial: the decision is taken once, from the state it is given in the first call after `reset()` (the drawn point), and is not re-taken from later input states. The action is still checked at every step: an out-of-range action at any step still triggers the away behaviour for that step. A mutation that re-tests the box on every input state fails this case. (A Round 11 reviewer measured how many training-region true trajectories leave the box: predator–prey 66 of 200 by step 100, pendulum 144 of 200 by step 100. Under the old per-call rule each such run would have turned "away".)
**Trace:** MU-3; models ADR-M4; A49 item 8.
**In plain words:** the brittle test model decides "am I on familiar ground?" once, at the point the run was drawn from, so a familiar run that drifts later is not mistaken for an unfamiliar one.

**TC-MU4-01** · scenario test · executable
Given any fixture model's output — in code comments, in the verdict record, and on a rendered chart,
When each surface is inspected,
Then the fixture label appears on all three, not just one (RP-8's "travels with the image" requirement, checked at every surface named in MU-4).

**TC-MU4-02 (fixture inner net is weight-identical to `direct`)** (design-review-005; buildable design-review-006) · scenario test · executable
Given a fixture (e.g. `fx-overconfident`) and the registered `direct` model, both built by their factories from the same `(ctx, seeds, training)` in one run,
When the fixture — which builds its inner core via **`seeds.rng_for("direct", …)`** (the `SeedSource` handed to every factory, defined in `wmj.models.base`, so no `models→harness` import — design-review-006 gave the fixture this channel, which Round 6 found the v1.5 wording lacked) — has its inner-network weights compared to `direct`'s trained weights,
Then they are **bit-identical** — Round 6 executed exactly this rebuild (`C7 fixture rebuild == direct weights: True`), proving "a copy of Model A" (models ADR-M4) is genuinely the same trained network, not a second independent training run.

**TC-MU5-01** (amended design-review-011) · boundary value analysis · executable
Given the two unrigged models (pinned by name in the recipe's `unrigged_models`) and their one-step skill scores, per task, region and baseline,
When `wmj run` measures, for every (task, region, baseline) cell, the difference between the two models' skill scores against the pre-registered accuracy-matching margin (MU-6),
Then every cell is recorded in the run manifest under `accuracy_match`, with its difference and whether it is matched (difference **strictly less than** the margin, as the recipe's "less than" says); a cell that is not matched is **published unchanged and marked** "not accuracy-matched; the headline comparison is not claimed here" on the results page and in Chart 4 — **never refused**, never re-run, and with no recipe change after the freeze. *(Design-review-011, A49 item 4: the previous Then — "judging does not proceed" until the margin holds — could not be met, because the match can only be computed after the one-time freeze and the recipe can no longer be revised then. The scope stays per task and region, as MU-5 says.)*
**In plain words:** the run checks whether the two real models really are equally accurate in each task and region; where they are not, the result is still published, with a plain mark saying the headline comparison is not claimed there.

**TC-MU5-02** · scenario test · executable
Given the ensemble model's declared point-prediction rule (mean vs. designated member) and its spread-to-confidence-range mapping,
When the ensemble predicts,
Then the point prediction and the confidence range both follow exactly the pre-registered rule — checked against the written recipe, not against what "seems reasonable" at judging time.

**TC-MU5-03** · scenario test · executable
Given the ensemble's raw member spread,
When it is converted to a stated confidence range,
Then the conversion includes the pre-registered small-ensemble underdispersion correction — proving JU-8's exception count for the ensemble isn't inflated by an uncorrected, artificially narrow range.

**TC-MU5-04 (β-NLL's gradient matches its written formula)** (new, design-review-010) · scenario test · executable
Given `direct`'s loss closure (models ADR-M3: `L = w·[0.5·log 2π + s + r²/(2σ²)]`, `w = σ^(2β)`, β = 0.5, held constant),
When its returned `d_output` is compared with central finite differences of `L` taken over the network *outputs* (μ and `s = log σ`), with `w` computed once from the unperturbed outputs and held fixed,
Then they agree to 1e-7 relative, per dimension — and a deliberately wrong closure (w differentiated, or a missing batch division) fails.

**TC-MU5-05 (the sufficiency test never looks at the MU-5 margin)** (new, design-review-010) · scenario test · executable
Given the build-time M-sufficiency check (models ADR-M3),
When it runs for `direct` and for `ensemble`,
Then its inputs are only each model's own held-out training-region pairs at M and 2M, its rule is `err(M) ≤ 1.10 × err(2M)` for both models, its only possible outcomes are "M = 50,000" or "M = 100,000", and it never reads evaluation trials, skill scores or `matching_margin` (checked by running it with those unavailable).

**TC-MU5-06 (an unmatched cell is published and marked; the margin is strict)** (new, design-review-011) · boundary value analysis · executable
Given a run's two unrigged models with constructed one-step skill differences, per (task, region, baseline), of: well under the margin, exactly the margin (0.05), and over it,
When `wmj run` computes `accuracy_match` and the writer renders the results page and Chart 4,
Then (a) the under-margin cell is matched and carries no mark; (b) the cell at exactly 0.05 is **not** matched (the comparison is strict, `<`, as the recipe's "less than" says — the code used `<=` before A49 item 4); (c) the over-margin cell is not matched; (d) the unmatched cells' numbers are published unchanged in the verdict files, the results page and Chart 4 — the only addition is the mark "not accuracy-matched; the headline comparison is not claimed here" on the results page and in Chart 4; and (e) the run neither refuses nor re-runs.
**Trace:** MU-5, MU-6; models ADR-M3; A49 item 4. Built in P6-C02d.
**In plain words:** a missed accuracy match changes no number; it only adds a plain warning, and a difference of exactly the margin counts as a miss.

**TC-MU6-01** (rewritten design-review-010) · scenario test · executable
Given the repository's commit history with `prereg/FREEZE` added once,
When the timestamp of the **freeze commit** (the commit that added `prereg/FREEZE` — models ADR-M5) is compared to the timestamp of the judged run against an unrigged model,
Then the freeze commit strictly precedes the run — mechanically enforced, not asserted in prose (the same fix pattern as WD-3/JU-11). *(Previously anchored to each file's first-added commit; design-review-010 found that anchor made the spec's own "revise the recipe openly" remedy fail certification forever.)*

**TC-MU6-02** · scenario test · judged
Given the pre-registered prediction of which unrigged model ranks better,
When the actual judged result comes in either matching or contradicting that prediction,
Then both outcomes are published unchanged and neither triggers a re-run, re-tuning, or quiet edit to the prediction document.

**TC-MU6-03 (per-model prereg entry, not just file presence)** (new, design-review-006) · scenario test · executable
Given a newly-registered unrigged model (`not is_baseline and not is_fixture`) whose `name` does **not** appear in the committed `prereg/recipe.md`/`prediction.md`,
When `check_prereg` runs before a judged run,
Then it refuses (the specific model has no pre-registration entry) — closing the gap Round 6 found where the v1.5 check was roster-agnostic (it asserted the `prereg/` files as a whole were committed and pre-dated the run, so a new unrigged model passed as "pre-registered" without any text about it ever being written into `prereg/`). This makes MU-6's "mechanically checkable" true per-model (models ADR-M5).

**TC-MU6-04 (prereg content-invariance since the freeze)** (new design-review-007; rewritten design-review-010) · mutation test · executable
Given a frozen pre-registration (the commit that added `prereg/FREEZE` predates any judged run), and a working tree in which `prereg/recipe.md` — or `prediction.md`, `thresholds.json`, or `FREEZE` itself — was changed *after* the freeze by an ordinary, honestly-dated commit (no history rewrite, no `--amend`),
When `check_prereg` runs,
Then it refuses — because `check_prereg` compares each certified file to its blob **at the freeze commit** (`git show <freeze-sha>:prereg/<file>`) and requires byte equality and a clean working tree (models ADR-M5). Revisions made *before* the freeze are legitimate and pass. *(Anchored to the first-added commit until design-review-010.)* Round 7 executed the gap: the order-only check passes a day-1 placeholder → day-243 `matching_margin: 0.049` edit (clean tree, genuine dates), exactly the MU-6 gaming the mechanism exists to prevent; the content-hash turns it into a hard failure. (This does not close the deliberate first-commit-rewrite risk disclosed in ADR-M5 — it closes the un-rewritten drift, which is the likelier accident.)

**TC-MU6-05 (is_baseline is prereg-exempt but not a comparator)** (new, design-review-007) · scenario test · executable
Given a newly-registered model declaring `is_baseline=True` (models ADR-M1),
When `check_prereg` runs and, separately, a judged run assembles the Verdict's `skill` block,
Then (a) `check_prereg` skips it (the `not is_baseline and not is_fixture` classification exempts it, so "adding a baseline is one file" holds for provisioning) **and** (b) it does not appear as a third comparator — the `skill` block still names exactly `vs_persistence` and `vs_linear` (judge §5), the blind judge cannot add a `vs_<newbaseline>` field, and MU-2's two reference baselines are unchanged. This pins the scope of the `is_baseline` flag design-review-007 found overstated: the flag's only consumer is prereg-exemption, not the comparison set.

**TC-MU6-06 (one freeze, ever)** (new, design-review-010) · mutation test · executable
Given a repository where `prereg/FREEZE` was added, and then either (a) deleted and re-added, or (b) renamed away and back,
When `check_prereg` runs,
Then it refuses — `git log --diff-filter=A --format=%H -- prereg/FREEZE` must print exactly one line and `git log --diff-filter=D --format=%H -- prereg/FREEZE` none (models ADR-M5). Executed before pinning (2026-09-28): one freeze → 1 add, 0 deletes; delete + re-add → 2, 1; rename away and back → 3, 2. An in-place edit of `FREEZE` is caught by TC-MU6-04's content check instead. The git tag `prereg-freeze`, if present, is never read: moving it changes nothing.

**TC-MU6-07 (the freeze commit is the commit-of-record)** (new, design-review-010) · scenario test · executable
Given a frozen pre-registration whose `recipe.md` was revised openly *before* the freeze,
When `check_prereg` certifies it and the harness writes the verdict envelope,
Then `check_prereg` returns the freeze commit's SHA — not `recipe.md`'s first-added commit — and that SHA is the value of `meta.prereg_commit` (the check half at P3-C10, the metadata half at P6-C01).

**TC-MU6-08 (not frozen → refused)** (new, design-review-010) · scenario test · executable
Given a repository with committed `prereg/recipe.md`, `prediction.md` and `thresholds.json` but no `prereg/FREEZE`,
When `check_prereg` runs before a judged run,
Then it refuses with a "not frozen yet" error naming models ADR-M5.

**TC-MU6-09 (the frozen recipe pins the world's kick constants)** (new, design-review-010) · scenario test · executable
Given `prereg/recipe.md`'s keys `lv_kick_rate_per_s`, `lv_action_max`, `pendulum_kick_rate_per_s`, `pendulum_action_max`,
When they are compared with the world modules' own constants (kick rate, trained action half-width),
Then they are equal, or `check_prereg` refuses — so a kick setting cannot drift in code away from what was frozen.

**TC-MU6-10 (the code lock: no uncommitted code; changes since the freeze are listed)** (new, design-review-011) · scenario test · executable
Given a frozen pre-registration and, in turn: (a) an uncommitted edit under `src/`; (b) an untracked file under `src/` (untracked as `git status --porcelain` reports it; paths matched by `.gitignore` — `__pycache__/`, `*.egg-info/`, the private terms file — are not untracked changes, so a `__pycache__/` folder or the private terms file under `src/` is not refused); (c) an uncommitted edit to `pyproject.toml` or `requirements.lock`; and (d) a clean tree in which one `src/` file was changed by an ordinary commit after the freeze commit,
When `wmj run` starts,
Then it refuses in (a), (b) and (c), naming the path, before any model is built; and in (d) it runs, and the run manifest records `code_commit` (the commit that ran) and `changed_since_freeze` — the sorted list of paths under `src/`, `pyproject.toml` and `requirements.lock` that differ between the freeze commit and `code_commit` — and the results page lists the same paths. With no change since the freeze, the list is empty and the page says so.
**Trace:** MU-6, JU-11; models ADR-M5; A49 item 5 (owner decision: allow, but list). Built in P6-C02d.
**In plain words:** the judged run must come from committed code, and any code changed since the freeze is named in public, so nobody has to take the author's word that the measurement was not altered.

**TC-MU6-11 (the measurement definitions in the recipe equal the code)** (new, design-review-011) · scenario test · executable
Given `prereg/recipe.md`'s "Measurement definitions" section — the warm start, the rollout rule (each model fed its own guesses), the graded step (1), trials per region (200), the climatology tables (50 starts × 20,000 steps, 16 bins, per region), divergence starts (64), the action-response tolerance and probe count, every task's tolerance and horizon, a fingerprint of the region boxes, `unrigged_models`, and `reference_environment` (compared with the run's recorded environment, not with a code constant; a mismatch refuses `wmj run` only, TC-NF1-11) — plus the training constants it pins (A45 item 3),
When `wmj run` compares each key with the constant the code actually uses, and the unrigged models in the registered roster with `unrigged_models`,
Then a run whose keys all match proceeds; and each of these refuses, naming the key: one key changed in the code only; one key changed in the recipe only; a training constant that differs; and a roster whose unrigged models differ from `unrigged_models` (one dropped, or one added).
**Trace:** MU-6, JU-11, MU-5; models ADR-M5; A49 item 5. Built in P6-C02d.
**In plain words:** every number that decides what is measured is written in the frozen recipe, and the run stops if the code disagrees with it.

**TC-MU6-12 (the freeze is witnessed on the public repository)** (new, design-review-011) · scenario test · executable
Given a frozen pre-registration whose freeze commit (a) has not been pushed — it is not reachable from any remote-tracking ref of `origin` — and (b) has been pushed,
When `wmj run` starts,
Then it refuses in (a), saying the freeze must be pushed first, and runs in (b). A freeze commit reachable only from a local branch or a tag that was never pushed is case (a).
**Trace:** MU-6, JU-11; models ADR-M5; A49 item 7(b); the JU-10 sentence on "fixed in advance". Built in P6-C02d.
**In plain words:** "fixed in advance" means pushed to the public repository before the judged run, so the push history, not the author, is the witness.

**TC-MU7-01** (amended design-review-011) · scenario test · executable
Given a model's training data and its evaluation rollouts,
When the initial conditions of every evaluation rollout are checked against every training initial condition,
Then no evaluation rollout starts from a state used in training, for either world. With the warm start (backlog A43 item 6, ratified design-review-011), both each trial's drawn point and its graded start — the drawn point stepped once by the true world with no kick — are checked.
**In plain words:** no test run begins where a training run began, counting both the point drawn for it and the point one true step later where grading starts.

**TC-MU7-02 (train/eval/benchmark start streams are independent by seed purpose)** (new, design-review-006) · property-based test · executable
Given the content-addressed seeding with distinct `purpose` key parts (`seeds.rng_for(world, region, "train-starts" | "eval-starts" | "benchmark-starts")`, cross-cutting ADR-002 rule 2),
When the first draws of the three streams for the same `(world, "training")` are compared,
Then they differ — Round 6 executed this (`C4 purpose keys differ: True`), proving the `purpose` discriminator prevents the collision Round 6 found in the v1.5 key (which had only {model, world, region, index}, so training starts and evaluation starts keyed to the *same* seed and would coincide, silently defeating MU-7 disjointness and JU-8 independence by construction rather than only by the after-the-fact check TC-MU7-01 performs).

**TC-MU7-03 (one harness-drawn training subsample, shared, exact kick count)** (new, design-review-010) · scenario test · executable
Given the harness's `TrainingData` for a world (models §4, ADR-M1),
When it is built twice from the same seeds, and handed to `direct`, each ensemble member, and a fixture,
Then (a) both builds are byte-identical; (b) `train_pairs` has exactly `subsample_pairs` rows of which exactly `kick_pairs` (12,500) have `is_kick = True`; (c) `heldout_pairs` shares no pair with `train_pairs`; (d) every consumer receives the same object and no factory draws its own subsample; and (e) with the kick rate lowered so fewer than 12,500 kick pairs exist, building refuses with `TrainingDataError` rather than shrinking the count.

**TC-MU8-01** · scenario test · executable
Given a fixed training seed,
When a model is trained twice from that seed,
Then the two resulting models are identical (and therefore produce identical verdicts).

**TC-MU9-01** (mechanism v3, teardown hardened design-review-005; part (a) amended design-review-011) · scenario test · executable
Given, in this order (design-review-005 — Round 5 executed two teardown leaks: restoring `__path__` leaves the stub in `sys.modules` so a later same-named stub is served the cached module and its `register()` never runs; and a naive registry snapshot taken before the real models register lazily is empty, so teardown wipes the real roster): the test **first runs the harness's roster function (`wmj.harness.trials.roster()`) once to force the eight real models to register, then snapshots the registry dict** (amended design-review-011, backlog A43 item 5: since D7 discovery lives in the harness and `registry.all_models()` no longer discovers anything, A42 item 1), then creates a stub module in a pytest `tmp_path` directory grafted via `wmj.models.__path__` monkeypatch, then `importlib.invalidate_caches()`,
When (a) **after the harness's roster function has run, the registry (`registry.all_models()`) holds the stub** (A43 item 5); (b) the roster from the **actual production path**, `wmj.harness.trials`'s roster function, is invoked directly and the stub appears; (c) `wmj/judge`, `wmj/worlds`, `wmj/reporting`, `wmj/harness` are AST-checked (import-allowlist, **joining `module + "." + name` for `ImportFrom`** — design-review-005: `from wmj.models import direct` and `from wmj.models import registry` share `node.module`, so a `node.module`-only check waves the forbidden one through) for any import of a `wmj.models` submodule other than `registry`/`base`,
Then the stub appears in both rosters with no other file edited, and (c) finds zero forbidden imports (naming the eight pinned model *strings* as data is permitted). **The (c) clean-pass fixture includes `from wmj.models.base import SeedSource, component_key` alongside `from wmj.models.registry import all_models` (design-review-008 I4 repair — Round 8 executed a false positive: a literal join-and-compare check blocks this legitimate harness import, because `node.module` is already `wmj.models.base` and joining it to `alias.name` produces `wmj.models.base.SeedSource`, not the literal allowed string; the rule is now: when `node.module` itself already equals `wmj.models.registry` or `wmj.models.base`, the check passes on `node.module` alone, no join)** — so this shape has a permanent regression check. **Teardown (a `finally`, pass or fail) restores `wmj.models.__path__`, restores the snapshotted registry exactly, and pops `sys.modules['wmj.models.<stub>']`** so nothing leaks into a later test. Cross-cutting spec v1.8 ADR-003; each of (a), (b), (c) can genuinely fail.
**In plain words:** a new model file dropped into the models folder is found by the real run with nothing else edited, and no other part of the code reaches into a model's own file.

**TC-MU9-02** (negative/phantom-gate) · mutation test · executable
Given the TC-MU9-01 gate,
When a deliberately injected **`from wmj.models import <submodule>`** (the shape a `node.module`-only check misses — design-review-005) into a scratch copy of a file under `wmj/judge/` (the exact coupling MU-9 forbids),
Then the gate's part (c) import-allowlist check must fail. (Phantom-gate proof; the injected shape is specifically the one a naive implementer would let through, so the case exercises the real failure mode.)

**TC-MU9-03 (CLI routes through the registry)** (design-review-005; made buildable design-review-006; entry point pinned design-review-007) · scenario test · executable
Given the grafted-stub setup of TC-MU9-01 (an in-process `wmj.models.__path__` monkeypatch),
When **`wmj.harness.cli.main(["list-models"])` is called in-process** — the top-level argv entry point, so the string `"list-models"` is routed through the CLI's own subcommand-dispatch table to the `list-models` handler, which prints the roster `harness.trials` assembles and exits (the cheap internal command added in P6-C01), and the in-process graft is visible,
Then the stub appears in the printed roster — proving the real CLI dispatch path routes `argv → handler → harness.trials`/the registry, not a separately-maintained list. **Design-review-007 fix:** Round 7 executed the v1.6 wording ("invoke the entry function for `list-models`") and found it passes even when the argv→command mapping is broken (a `list_models`-vs-`list-models` typo in the subcommand table) — because calling the handler function directly never exercises the routing. Pinning the entry point to `cli.main(["list-models"])` (the argv the real `python -m wmj list-models` produces) closes the dispatch-table half of the gap this case exists to close, while staying in-process and cheap. **Design-review-006 context:** the in-process call (not a `python -m wmj` subprocess) is deliberate — a subprocess starts a fresh interpreter that cannot see the graft, and would trip the full-pipeline cost and `ModelContractError`.

---

## Domain 3 — The Judge

**TC-JU1-01** · scenario test · executable
Given the judge's input type,
When it is inspected,
Then it structurally cannot carry model identity, architecture, or training history — not merely "isn't passed one" by convention (the same enforcement-by-type pattern the review board recommended over enforcement-by-promise).

**TC-JU1-02** · property-based test (permutation invariance) · executable
Given two models with identical predictions/uncertainties but swapped labels,
When each is judged,
Then the resulting verdicts are identical apart from the label — proving blinding actually holds under the one attack that would break it.

**TC-JU2-01** · scenario test · executable
Given a model's one-step predictions,
When the judge reports accuracy,
Then the report is a skill score relative to both baselines (e.g. "beats persistence by X%"), and no code path emits a raw absolute-error number without an accompanying skill score.

**TC-JU3-01** · scenario test · executable
Given a model's error at each rollout step and the world's WD-4 divergence curve,
When JU-3's error-vs-horizon report is generated,
Then the model's error curve and the WD-4 reference curve are plotted on the same axes with the same units, so "error above the reference" is directly readable.

**TC-JU4-01** (updated design-review-005; amended design-review-011) · scenario test · executable
Given a model's stated confidence ranges,
When JU-4's calibration diagnostic is computed,
Then it reports observed coverage (fraction of outcomes inside the stated range — the joint region at each level, backlog A39 item 1) as **one entry per (task, region) with explicit `region` key fields** — one for the `"training"` region and one per out-region present — **evaluated one step ahead, at step 1, the only step for which a model states a range (MU-1: the next state), each entry carrying `horizon_step` = 1** (judge ADR-J2; design-review-011, A49 items 1–2 — previously "at the task's single horizon `h_task`", where even an honest model fails); because the step is the same for both tasks, a model's two tasks in one world have identical coverage entries; it does **not** encode the region in `_in_region`/`_out_region` field-name suffixes (design-review-005 fix — Round 5 found the v1.1 wording "separately in-region and out-of-region" reintroduced the exact suffix shape the v1.4 canonical keying rule banned; the region is a key, and a world may declare more than one out-region). This coverage is a distinct number from the JU-4(b) skill-summary score, never conflated into one.
**In plain words:** "was it right 90% of the time?" is asked of the next step, the one step the model gave a range for, separately for each region.

**TC-JU4-02** · property-based test (strictly proper scoring) · executable
Given a model that reports its true predictive distribution vs. a model that reports a deliberately misstated (over- or under-confident) version of the same distribution,
When both are scored with JU-4(b)'s scoring rule,
Then the true-distribution report scores no worse than the misstated one, for randomly sampled distributions (the anti-gaming property the whole calibration approach depends on).

**TC-JU5-01** · scenario test · executable
Given two calibrated models, one with tight confidence ranges and one with deliberately wide ("always safe") ranges,
When JU-5's sharpness score is computed,
Then the wide-range model scores worse on sharpness despite equal or better calibration — proving hedging doesn't win.

**TC-JU5-02** · property-based test · executable
Given any single model's stated range,
When the range is artificially widened while holding the true outcome distribution fixed,
Then sharpness score strictly decreases (monotonic in range width) — the property JU-5 exists to guarantee.

**TC-JU6-01** · state transition test · executable
Given a task's declared tolerance and the world's WD-4 divergence curve,
When rollout length crosses the step at which divergence exceeds tolerance,
Then the judge's grading mode switches from trajectory-level to statistical-agreement, and the report states the exact step at which the switch happened.

**TC-JU6-02** · scenario test · executable
Given a rollout that crosses from one energy shell / conserved-orbit value to another mid-rollout (via an action or via measured integrator drift),
When JU-6's conditioned climatology is computed past the switch point,
Then the invariant used for conditioning is re-measured from the true trajectory at each comparison point, not held at its value from the start of the rollout.

**TC-JU6-03 (negative/phantom-gate — a frozen forecast fails the agreement test)** (new, design-review-011) · scenario test · executable
Given a pendulum task and region that has a switch step, the true world's own trajectories, and three forecasts over the same trials: the truth itself; a perfect-dynamics twin started a tiny distance away (it has lost the path but moves like the world); and a forecast frozen at its start (every step repeats the start state),
When the judge computes the climatology entry for each — `agreement_mean_abs_z`, and `agreement_activity`, the median over trials of (mean length of the forecast's step-to-step movement ÷ mean length of the truth's, in scale-divided units, over the post-switch window up to the task horizon) — and sets `agrees` true only if `agreement_mean_abs_z` ≤ `agreement_threshold[world]` **and** `agreement_activity` ≥ `activity_threshold[world]` (both read from `prereg/thresholds.json`),
Then the frozen forecast gets `agrees = false` (its activity is about 0), and the truth and the perfect-dynamics twin get `agrees = true`; a task or region with no switch step has `agreement_activity = null` and `agrees = null`; and a trial whose true path does not move over the window is refused, naming the trial (a P6-C02c design choice, judge ADR-J5, to be confirmed by its review). The case uses the pre-registered `activity_threshold`, which is not yet known: it is measured from a no-model recipe committed before measuring and recorded at `build/measurements/d21-activity-mark.md` (P6-C02c), as D21's pass mark was. Reviewer figures, not the official recipe: truth 1.00, a perfect-dynamics forecast that has lost the path 0.96–1.05, frozen 0.00 (A49 item 6). A forecast with 10% too much energy still passes; that limit is disclosed in JU-10 (the ADR-J7 list), not tested here as a failure.
**Trace:** JU-6, JU-11; judge ADR-J5; A49 item 6 (owner decision D21: add a movement check).
**In plain words:** the "does it behave like the world in the long run?" test can now fail: a forecast that simply stops moving is marked as not agreeing, while the true world, and a perfect copy that has merely lost the exact path, still agree.

**TC-JU7-01** · scenario test · executable
Given a computed trust horizon,
When it is reported anywhere in the verdict record or on a chart,
Then it always appears with its task name, its region, and tolerance attached (design-review-002 update: region added — judge spec v1.2 §5), and never as a bare number.

**TC-JU7-02** · scenario test · executable
Given a trust horizon computed in steps,
When it is reported,
Then it is also reported in the world's physical time units (or as a fraction of the world's natural cycle) alongside the step count.

**TC-JU7-03 (a horizon that never leaves tolerance is a floor, shown as "≥ N")** (new, design-review-011) · scenario test · executable
Given two models for one task and region: one whose median error leaves the task tolerance at some step within the graded steps, and one whose median error never leaves it (the graded steps end at the task's switch step, or at its horizon where there is none — A39 item 7),
When the judge computes `trust_horizons` and the writer renders Chart 4 and the results page,
Then the first entry has `capped = false` and is printed as its step count N; the second has `capped = true`, its horizon equals that last graded step, and it is printed as "≥ N" wherever a trust horizon is shown (Chart 4, the results page). A capped horizon is never printed as a bare N.
**Trace:** JU-7, NF-5; judge §5; reporting ADR-R2 Chart 4; A41 item 9, settled by A49 item 8.
**In plain words:** when a model never went wrong within the time tested, the judge says "trusted for at least N steps", not "exactly N", because the test simply ran out.

**TC-JU8-01** · boundary value analysis · executable
Given a set of rollouts from a single continuous trajectory,
When JU-8's exception count is computed,
Then correlated in-rollout steps are never counted as independent trials — only the pre-declared independent-trial set (separate starts) contributes to the count. Feeding it a single long rollout instead of independent trials must be rejected, not silently accepted.

**TC-JU8-02** (placeholder filled, design-review-005; amended design-review-011) · scenario test · executable
Given a model with a known true confidence level — a fixture engineered to be **exactly 90%-calibrated (each trial misses its joint 90% region with probability 0.10)** — run over **200 independent trials** at step 1 (judge ADR-J4 settled OQ-1/OQ-2: N=200),
When JU-8's band assignment runs,
Then the model lands in the "expected/green" band at the rate its own false-alarm probability at that sample size implies (checked against JU-11's exact two-sided binomial test at p=0.10 — green band [12, 29], declared false-alarm ≤ 5%, judge ADR-J4). *(Design-review-005: the `<spec-value>` is filled from judge ADR-J4, which settled the sample size the v1.0 case left pending. Design-review-011, A49 item 8: the case previously said "exactly 95%-calibrated"; such a model misses with probability 0.05, lands in [12, 29] only about 30% of the time, and so could never pass. The test is the 90% region, so the fixture must be 90%-calibrated.)*
**In plain words:** a model whose 90% range really misses one time in ten is marked green almost every time, as the band was designed to do.

**TC-JU8-03 (supporting)** · scenario test · executable
Given a model with padded, overly wide confidence ranges (near-zero exception rate),
When JU-8 runs,
Then it is flagged as a fault via the sharpness cross-check (JU-5), not silently rewarded for having "too few" exceptions. (Confirms JU-8 and JU-5 are wired together correctly; primary coverage of JU-5's own sharpness property is TC-JU5-01/02.)

**TC-JU9-01** (amended design-review-011) · scenario test · executable
Given a completed judging run,
When the verdict record is produced,
Then it contains all **nine** required field groups (design-review-002 made it eight after `trials`/`climatology` were found omitted; design-review-006 adds `limitations` as the ninth — Round 6 found judge.md's own enumeration excluded it while reporting.md's model card called it mandatory) — skill scores, error-vs-horizon with divergence benchmark, calibration+sharpness per (task, region, `horizon_step`), exception counts vs. thresholds, per-trial outcome/band/exception data, conditioned-climatology agreement, per-task-and-region trust horizons, not-tested list, **and the `limitations` disclosures: the ADR-J7 list, word for word, in order** (design-review-011: no count is written here, because the list has grown since the case said "seven"; TC-JU10-01 pins its content) — in one structured record, and `verdict.py` refuses (raises) if any of the nine is missing or null (TC-JU9-02).
**In plain words:** the verdict is one record with every required part in it, including the judge's own list of limits, and a record missing any part is refused.

**TC-JU9-02 (negative/phantom-gate)** · mutation test · executable
Given a judging run where one required field (e.g. the calibration data) cannot be computed,
When the verdict record is assembled,
Then the run aborts rather than emitting a partial record with that field silently missing or null. (Proof that "the run fails rather than emitting a partial record" actually fails when it should — the same phantom-gate discipline applied to WD-3/WD-7/NF-1.)

**TC-JU9-03** (added post-design-review-003; amended design-review-011) · property-based test · executable
Given any computed Verdict,
When, for every (task, region, horizon_step) key present, `exceptions.per_task[key].observed` is compared against `sum(t.is_exception for t in trials.per_task if same key)`,
Then the two are always equal — proving `exceptions.per_task.observed` is genuinely derived from `trials.per_task.is_exception` rather than two independently-computable definitions that happen to usually agree (design-review-002 named the correct relationship; design-review-003 found no test enforced it). **And, for every trial i of every entry, `is_exception[i] == (outcome_distance[i] > band_hi[i])`** — the flag and the plotted dot are the same comparison, computed once by the judge (design-review-011, A49 item 8; backlog A39 item 9 and A41 item 5 reversed the earlier "never derive one from the other" wording: since the chart plots each trial's miss in its own stated sizes against one fixed line, a flag that disagreed with its dot would be a bug).
**In plain words:** the miss count, each trial's miss flag, and the dot drawn above or below the line all tell the same story.

**TC-JU9-04 (the step-keyed blocks carry `horizon_step` = 1, one entry per task and region)** (new, design-review-011) · property-based test · executable
Given any computed Verdict, for any world, model and set of regions,
When its `calibration.per_task`, `sharpness.per_task`, `exceptions.per_task` and `trials.per_task` blocks are inspected,
Then every entry in all four carries a `horizon_step` field (the name is `horizon_step`, never `evaluation_step`) whose value is 1, and each block has **exactly one entry per (task, region)** — no entry at the task horizon or the switch step. Because every one of these is graded at step 1, a model's entries for its two tasks in one world hold the same measured values (coverage, widths, exception counts, per-trial distances and flags); the case asserts that too.
**Trace:** JU-9, JU-4, JU-5, JU-8; judge §5, ADR-J2/ADR-J3/ADR-J4; A49 items 1–2 (closes D20).
**In plain words:** every calibration, sharpness and miss-count entry says which step it was graded at, and that step is always the next step, so a reader never has to guess.

**TC-JU10-01** (amended design-review-011) · scenario test · executable
Given any verdict,
When its limitations statement is inspected,
Then it is **the ADR-J7 list, word for word, in order** — exactly the sentences judge ADR-J7 pins (held in `wmj.judge.limitations`), none missing, none added, none reworded, no formatting or per-run parameters — and that list still covers JU-10's mandatory topics: middle-of-distribution-only validity, toy-not-field, same-author blind-not-independent, borrowed-mechanism-not-full-SR-11-7, thresholds-are-modelling-choices, no-genuine-off-model-surprises-by-construction (WD-8), and passive-prediction-not-action-selection (the LeCun-review finding). *(Design-review-011: the case used to say "all seven"; the list has grown since — the correlated-errors, held-out-look and climatology-agreement sentences, then the step-1 grading, familiar-region and public-witness sentences of A49, which also rewrote the climatology-agreement sentence for the movement check — so the case names the list, not a count. The test holds ADR-J7's sentences, copied from the spec, as its expected value and compares the whole list with the code's.)*
**In plain words:** every verdict carries the judge's own list of what it cannot do, exactly as written in the spec, in the same order, with nothing softened or dropped.

**TC-JU10-02** · scenario test · judged
Given the limitations statement,
When read by someone unfamiliar with the project,
Then they correctly identify that the judge and the models share an author, without needing to read JU-1 separately.

**TC-JU11-01** · scenario test · executable
Given the committed thresholds/bands file, committed before the first judging run against an unrigged model,
When that run executes,
Then it reads the thresholds from the committed file and proceeds normally (mirrors TC-MU6-01's mechanism, applied to JU-11 specifically).

**TC-JU11-02 (negative/phantom-gate)** · mutation test · executable
Given a thresholds/bands file edited or committed *after* a judging run has already occurred,
When that run's validity is checked,
Then the run is flagged invalid / the check refuses to certify it — proof the "fixed before judging" requirement can actually catch a violation, not just describe one.

**TC-JU12-01** (load-bearing purity control; mechanism corrected design-review-006 to mutate-in-place; amended design-review-011 to the guard as built, backlog A37) · property-based test (purity) · executable
Given the judge's full call graph run on a representative real `JudgeInput`,
When it executes inside a context manager that, for every shared ambient capability object, **sets raising attributes on the one real object every holder already references** — `setattr(os, 'system'|'getcwd'|'getenv'|…, raise)`, **`os.environ`'s real class `os._Environ` patched in place** (its `__getitem__`, `__contains__`, `__iter__`, `__len__`, `get`, `keys`, `values`, `items`, `copy` — not the instance, A37 item 4), and likewise `builtins.open`/`io.open`, the `time` clock entry points, `socket`, `subprocess`, stdlib `random`, `uuid.uuid1`/`getnode`, **every public `numpy.random` callable at every module that binds the same object, found by identity** (with the legacy singleton `mtrand._rand` replaced by a raising stand-in, A37 item 3), **and the three C types that cannot be changed in place replaced by refusing subclasses — `numpy.datetime64` (numpy's own C-level clock, rebound in all five modules that bind it), `datetime.datetime` and `datetime.date`** (A37 items 1–2) — restoring every saved attribute in a `finally` (cross-cutting ADR-002 rule 3, judge §4), with the judge also imported in a fresh interpreter under the guard so an import-time read is caught,
Then the judge produces the correct verdict from its passed-in arguments alone and **no guard fires** — observable, because the guard records every rigged call, even one the code under test swallowed, and refuses to exit cleanly if any was made (its error derives from `BaseException`, A37 item 7). Because the guard is on the shared object's own attributes — **not** a `sys.modules` swap (design-review-006: Round 6 *executed* the v1.5 `sys.modules['os'] = guard` wording and proved it never reaches numpy's already-bound `os`, so `np.get_include.__globals__['os'].getcwd()` ran for real; the mutate-in-place fix was then executed and tripped the guard) — an impure operation trips at the point of its *effect* however it was reached (reflection via `__globals__['os']` or `().__class__.__base__.__subclasses__()` ends at the same mutated object). This is the load-bearing control; the static AST gate (TC-NF6-01/02) is fast lint.
**In plain words:** while the judge runs, every known way of reaching the clock, files, settings, network or random numbers is rigged to fail loudly, and the judge must finish without touching one.

**TC-JU12-02 (negative/phantom-gate for the runtime purity harness)** (design-review-005; confirmed executable design-review-006) · mutation test · executable
Given the TC-JU12-01 harness (mutate-in-place),
When a judge function in a scratch copy is mutated to read `os.environ` reached via `some_fn.__globals__['os']` (the exact reflection escape, importing nothing and naming no banned identifier),
Then the harness's guard must fire (`AmbientAccessError`) — Round 6 confirmed the mutate-in-place harness catches this exact route (the v1.5 `sys.modules`-swap harness did NOT, so this phantom-gate would have failed its own assertion; it now passes as designed).

**TC-JU12-03 (numpy C-level clock guard)** (new, design-review-006) · mutation test · executable
Given the TC-JU12-01 harness,
When a judge function in a scratch copy is mutated to call `numpy.datetime64('now')` (numpy's own C clock, which reads wall time without touching Python-level `os`/`time`),
Then the guard must fire — Round 6 executed `np.datetime64('now')` returning real wall-clock time while `sys.modules['time']` was guarded, so `numpy.datetime64` needs its own explicit guard; this case proves that guard is present and can fail.

**TC-JU12-04 (purity-harness disclosed residual — documented limit, not a gate)** (new, design-review-007; residual narrowed design-review-008; widened to the guard as built design-review-011, backlog A37, D8 "disclose all, rig none") · scenario test · judged
Given cross-cutting ADR-002 rule 3's stated residual — narrowed this round: Round 8 executed the harness patched at both module and private-submodule level (`numpy.random._pcg64.PCG64`, `numpy.random._generator.Generator`, etc.) and found the Round 7 disclosure's own named example, an unseeded `Generator(PCG64())` reaching `getrandom()`, is now actually **caught** (construction raises at either binding before any entropy syscall runs). What remains genuinely uninterceptable by object mutation is narrower: **`ctypes`** (already resident via numpy, reaches raw syscalls with no Python object to mutate) and **any capability bound to a local name before the harness installs** (the guards this structurally applies to are the three replaced C types, `numpy.datetime64`, `datetime.datetime` and `datetime.date`, cross-cutting ADR-002 rule 3). **Design-review-011 adds what building the guard found, disclosed and never rigged (A37 items 5, 6, 7a):** numpy's date routines that read the clock from inside compiled code (`np.dtype('M8[s]').type('now')`, `np.array('now', dtype='M8[s]')`, `np.asarray(['now'], dtype='datetime64[ns]')`, `np.sctypeDict['datetime64']('now')`, `np.busday_count`/`np.busday_offset(…, 'today')` — run 2026-12-26: each returns the real date inside the guard) and the unrigged modules and functions judge §4 lists (`secrets`, `platform`, `multiprocessing`, `threading`, `_io.open`, `posix.*`, `_socket.*`, the local-timezone readers, the import of a module not yet loaded, and the rest),
When the judge spec §4, cross-cutting ADR-002 rule 3, and the `results.html` methods note are read together,
Then all three name the same residual kinds — `ctypes`, a capability bound before the guard starts, and numpy's compiled-code clock routines (judge §4 also lists every unrigged module) — and all three state, in plain words, that TC-JU12-01 is a best-effort tripwire and the ten-run byte-identity gate (TC-NF1-01, run across separate processes) is the load-bearing reproducibility backstop for the accidental case — so no reader concludes the purity harness is complete, and none of the three still names the now-closed `getrandom()`-via-`Generator(PCG64())` route as part of the residual. This is a documentation-honesty check (like TC-JU10-02), verifying the residual is disclosed accurately — neither wider nor narrower than what execution actually shows — rather than a mechanism that could pass or fail at runtime.
**In plain words:** the specs and the results page say the same thing about what the purity check cannot see, and say that the ten-run repeat, not the check, is the real guarantee.

**TC-JU13-01** · scenario test · executable
Given the judge's source code and its dependency list,
When both are inspected,
Then no learned/trained component (no model weights, no inference call) exists anywhere in the judge's own code path — confirmed by static inspection, not by trusting the description.

---

## Domain 4 — Showing the Result

**TC-RP1-01** (amended design-review-011) · scenario test · executable
Given a verdict's per-trial data — each trial's outcome as its distance from the prediction, in the model's own stated sizes (`outcome_distance`), the edge of its stated 90% region (`band_hi`), and its `is_exception` flag — and JU-8's exception count,
When the backtesting exception plot is rendered,
Then it draws one dot per trial against the line at the region's edge, circles every dot above the line, and shows the expected exception count (from stated confidence) next to the actual count, with the resulting JU-8 band named on the chart itself — not just circled misses with no reference rate. *(Design-review-011: Given and Then follow RP-1 as reworded in requirements v1.5 to what Chart 1 draws; backlog A39 item 9.)*
**In plain words:** the main chart shows how far each run missed, in the model's own terms, against the model's own 90% line, and says how many misses were expected next to how many happened.

**TC-RP2-01** (extended design-review-011 fix-check) · scenario test · executable
Given error-vs-horizon data and WD-4's divergence curve,
When the chart is rendered,
Then the axis scale keeps the early-horizon gap between the two curves visually legible (not compressed flat by a late-horizon blow-up), and the caption states the reading rule ("only the gap above the reference line is the model's fault"); and a median error of exactly zero is drawn at a marked floor on the log axis, labelled as exact zero, never refused (A41 item 8; reporting ADR-R2).
**In plain words:** the error chart keeps the early steps readable, says how to read it, and shows a perfect (zero-error) step at a marked floor instead of failing to draw.

**TC-RP3-01** (extended design-review-011 fix-check) · scenario test · executable
Given calibration data in-region and out-of-region,
When the calibration chart is rendered,
Then the perfect-calibration diagonal is drawn and labelled, and the caption is phrased as a natural frequency ("about 90 of every 100... ") rather than a bare percentage; and the chart refuses an entry whose `horizon_step` is not 1, since its caption says "the next step" (owner decision D22; reporting ADR-R2).
**In plain words:** the calibration chart shows what honest looks like, talks in "90 out of 100", and refuses to draw numbers that were not graded one step ahead.

**TC-RP4-01** · scenario test · executable
Given the ordinary-error ranking and the trust-horizon ranking for two models that disagree,
When the comparison table is rendered,
Then the disagreeing row is visually marked and the caption states the disagreement in one plain sentence — the project's actual headline result made impossible to miss.

**TC-RP4-02** · scenario test · executable
Given two models whose ordinary-error and trust-horizon rankings agree,
When the table is rendered,
Then no row is marked as disagreeing — proving the marking logic isn't just always-on decoration.

**TC-RP5-01** · scenario test · judged
Given any of the four required charts,
When its caption is read in isolation, with no other context,
Then a reader with no risk background can state what the chart shows, how to read it, and what to conclude — in three sentences or fewer of caption text.

**TC-RP6-01** · scenario test · executable
Given a completed verdict,
When the output directory is inspected,
Then a structured machine-readable file (matching JU-9's schema) exists alongside the rendered charts.

**TC-RP-CARD-01 (model card rendered — limitations and not-tested are first-class)** (new, design-review-005) · judged
Given a completed run's `out/results.html`,
When a reader opens it,
Then the verdict's `limitations` disclosures — **the ADR-J7 list, word for word, in order** (JU-10 / judge ADR-J7; design-review-011: no count, the list has grown since this case said "seven") — and its `not_tested` list are present and legible as a first-class section near the top of the page — not only inside `out/verdicts/*.json` (design-review-005 — Round 5 found these two mandatory fields, and the reporting Expert Panel's own Mitchell mandate "the not-tested list rendered as a first-class output, not a footnote," reached no rendered surface Dev actually opens). *Judged, per the plain-language/human-comprehension discipline the other JU-10/RP-5 cases use.*
**In plain words:** the page a reader opens shows the judge's own limits and the list of what was never tested near the top, not hidden in a data file.

**TC-RP7-01** (amended design-review-011) · scenario test · executable
Given a clean checkout of the repository, **after the documented one-time clone setup** (`git config core.hooksPath .githooks`, which turns on the repository's commit, merge and push hooks), and, for `wmj run`, with the private confidentiality terms loaded (TC-NF4-05; a reader without them checks the published run with `wmj verify`, which runs on the generic patterns alone),
When the single documented command for a reader, `python -m wmj verify`, is run (and `python -m wmj run` by the owner, with the private terms loaded),
Then every chart and every verdict number is regenerated from scratch with no other manual steps, on an ordinary laptop: `wmj verify` regenerates them into a temporary folder and compares them with the published set (reporting ADR-R5), and `wmj run` writes them to `out/`. *(Design-review-011: "no manual steps" was not literally true, because the hooks need that one setup step per clone; the run-time scan still protects a clone that skipped it, TC-NF4-03. Run in full on the judged run, P6-C03.)*
**In plain words:** after one documented setup line, one command rebuilds every number and every chart and checks them against the published ones.

**TC-RP7-03 (negative/phantom-gate — `wmj verify` catches an edited page, caption or chart)** (new, design-review-011) · mutation test · executable
Given a published result set in `published/` — verdicts, `run-manifest.json`, `results.html`, the chart captions and the charts — and a fresh re-run of the same frozen recipe on the same CPU family and library build,
When, in turn, one character of the published `results.html`, one chart caption, and one SVG chart is changed, and `wmj verify` is run after each change,
Then `wmj verify` reports a difference naming the changed file each time, and reports none on the untouched set; and an untouched set verified from a later commit (one that only adds `published/`) reports no difference, while a change to tracked code under `src/` since the published `code_commit` is reported (`code_commit` and `changed_since_freeze` are set aside in the manifest and in the marked block of `results.html` that prints them (delimited so `wmj verify` can set it aside exactly), like the machine description; reporting §3). PNG charts are excluded from the byte comparison, as A49 item 8 rules; each chart's SVG twin is compared instead (TC-RP7-02 is what makes SVG bytes reproducible).
**Trace:** RP-7, NF-1, NF-5; A49 items 7–8 (`wmj verify` also byte-compares `results.html`, captions and SVG charts). Built in P6-C02d.
**In plain words:** a sceptic who re-runs the judge can prove that the published page, captions and charts are exactly what the code produces, not hand-edited afterwards.

**TC-RP7-02 (SVG charts are byte-reproducible across processes)** (new, design-review-007) · scenario test · executable
Given the reporting style pinning both `matplotlib.rcParams['svg.hashsalt']` and `savefig(..., metadata={'Date': None})` (reporting ADR-R1),
When the same chart is rendered as SVG in two separate process invocations and the bytes are compared,
Then they are **identical** — Round 7 executed the gap: with `svg.hashsalt` alone the default `<dc:date>` element and element-ID salt still vary between processes, so a sceptic diffing SVG text (ADR-R1's stated purpose) would see spurious differences; both pins together give byte-identity. (Stated as a practical README property; NF-1's formal guarantee still names verdicts + manifest only.)

**TC-RP8-01** · scenario test · executable
Given a chart that includes any fixture model's output,
When the chart image is viewed on its own, with no surrounding caption or documentation,
Then the fixture label is visible on the image itself.

---

## Non-Functional Requirements

**TC-NF1-01** (separate-process requirement pinned, design-review-008 C9) · scenario test · executable
Given identical inputs and seed,
When the judge runs ten times **in ten separate process invocations** (not ten in-process calls),
Then the serialized verdict is byte-identical across all ten runs — the whole record compared, not selected fields. **Why separate processes, not just repetition (executed, design-review-008):** a stand-in judge with a lazily-initialized, process-global cache filled from an unseeded RNG draw on first use passes ten *in-process* "consecutive runs" every time (the cache fills once and is reused for the rest of that process's calls), while the underlying value differs freely across three fresh, separate processes — exactly the class of accidental impurity (NF-1's own "across processes" clause, matching TC-WD7-01's and TC-RP7-02's own separate-process wording) this gate exists to catch and the residual-narrowing in TC-JU12-04 depends on it catching.

**TC-NF1-02 (negative/phantom-gate)** · mutation test · executable
Given the NF-1 byte-identity check,
When a deliberately unseeded floating-point operation (e.g. unordered parallel summation) is injected into the judge,
Then the byte-identity check must fail. (Same phantom-gate proof as WD-3/WD-7 — this is the requirement the project's own Assumption 5 flags as most likely to bite, so it gets the same negative-case discipline.)

**TC-NF1-03 (seed derivation is content-addressed — no shift on roster change)** (design-review-005; verified design-review-006) · property-based test · executable
Given the content-addressed derivation via `SeedSource`/`component_key` (cross-cutting ADR-002 rule 2, `wmj.models.base`),
When the derived seeds for the eight-model roster are computed, then one new model whose name sorts alphabetically *before* existing names is added and the derivation is recomputed,
Then every pre-existing component's derived seed is **byte-identical** across the two computations — Round 6 executed this and it held (`C3 no-shift (add 'aardvark'): True`), while the rejected positional-`spawn` implementation reassigned every seed.

**TC-NF1-04 (component_key is pinned enough that two implementations converge)** (new, design-review-006) · property-based test · executable
Given the pinned `component_key` construction (blake2b of `":".join(str(p) for p in parts)`, `digest_size=8`, one big-endian int as a 1-tuple — cross-cutting ADR-002 rule 2, no "e.g."),
When two independent implementations written from the pinned text alone derive keys for the same `(name, world, region, purpose)` tuples,
Then they produce **identical** keys and therefore identical `SeedSequence` streams — Round 6 executed this (`C3 two-impl convergence: True`), closing the gap where the v1.5 "e.g." wording let four textually-conforming readings diverge (so a sceptic re-deriving a published seed from the spec gets the same bytes — the project's independent-verification mission).

**TC-NF1-05 (paired eval starts are identical across models)** (new, design-review-007) · property-based test · executable
Given the orchestration loop (cross-cutting ADR-004) drawing each (world, region)'s N=200 eval starts from `seeds.rng_for(world, region, "eval-starts")` — a function of the region's identity, not the model's,
When the starts seen by two different models on the same (world, region) are compared,
Then they are **byte-identical** — enforcing JU-8's paired-comparison requirement (every model faces the same trials) by construction. A mutation that keys the eval-start draw on the model name (breaking pairing) makes this fail.

**TC-NF1-06 — superseded (design-review-008)** · tombstone · not executable
Former content ("each JudgeInput carries exactly one region, n_trials = N") described the v1.7 orchestration design, which Round 8 found broken and rewrote: a `JudgeInput` now carries *every* region a world declares, in one call per model, matching the `region_labels` design judge §4/worlds §5 have held since Round 3 — the opposite claim. TC-NF1-09 replaces it. The ID is retained per this document's append-only discipline; it appears in no tally except the total.

**TC-NF1-08 (seed-key non-str rejection — the sibling collision the colon fix left open)** (new, design-review-008) · mutation test · executable
Given `component_key`'s pinned construction (cross-cutting ADR-002 rule 2, updated design-review-008),
When it is called with a part that is not already a `str` — e.g. `component_key(1, "a")` or `component_key("ensemble", 3)`,
Then it raises `SeedKeyError` — Round 8 executed the collision the colon-rejection fix (TC-NF1-07) left open: the old `str(p)` coercion inside `component_key` collapsed `component_key(1, "a")` and `component_key("1", "a")` to the identical joined text and therefore the identical seed stream. Rejecting any non-`str` part at construction closes it the same way TC-NF1-07 closes the colon case; the `str()` conversion, where needed, is now the caller's job (models spec's `seeds.rng("member", str(k), ...)` call sites).

**TC-NF1-10 (every seed purpose the code uses is distinct)** (new, design-review-010; amended design-review-011) · property-based test · executable
Given every seed purpose the code passes to `rng_for` (found by searching `src/` for `rng_for(`; cross-cutting ADR-002 rule 2) —
- **keyed (world, region, purpose[, index])**, used by the run: the starts `train-starts`, `eval-starts`, `benchmark-starts` and `climatology-starts`; the kicks `train-kicks`, `eval-kicks` and `benchmark-kicks` (indexed by trajectory, `harness/kicks.py`); and the training subsample and held-out set `subsample-kick`, `subsample-nonkick`, `heldout`, `heldout-kick` and `gradcheck-batch` (`harness/training.py`);
- **keyed (purpose, world, part)**: `action-response` (`rng_for("action-response", world, "states")`, `harness/action_response.py`);
- **used only by the preview and the skeleton**, never by a verdict: `one-step-eval-starts`, `skeleton-train-starts` and `skeleton-eval-starts`;
- and, for completeness, the streams a model draws under its own name through `seeds.rng(...)`: `weights` and `shuffle` (`direct`), `member` with `weights` or `shuffle` (`ensemble`), and `noise` (the fixtures, A25),

When the first draws of every stream are compared for the same world and region (and, for indexed kick streams, the same index),
Then all of them differ pairwise — the collision class Round 6 found for the start streams cannot recur for any purpose — and every purpose the code passes to `rng_for` is on this list, so a new purpose cannot be added without this case naming it. *(Design-review-011, A49 item 8: the case named ten purposes; the code also uses `climatology-starts`, `heldout-kick`, `action-response` and the fixtures' `noise`.)*
**In plain words:** each random stream has its own name, no two names give the same numbers, and the list here is the full list the code uses.

**TC-NF1-09 (each JudgeInput carries every one of its world's regions, n_trials = N × region count)** (new, design-review-008 — replaces TC-NF1-06) · scenario test · executable
Given the rewritten orchestration loop (cross-cutting ADR-004) calling the judge once per (model, world),
When any assembled `JudgeInput` is inspected,
Then its arrays have `n_trials == N × |region_names|` for that world (not `N` alone), and its `region_labels` names every region the world declares at least once — matching judge §4's own rationale for the per-trial `{region_name, axis}` shape ("a boolean flag can't do that once a world declares more than one out-region," which requires a *single* call to carry more than one region) and `JudgedResult`'s "one per (model, world)" contract. Round 8 executed the previous design (TC-NF1-06) and found it contradicted this rationale; a mutation that splits one world's trials across two separate `JudgeInput` calls, or omits a declared region from `region_labels`, fails this case.

**TC-NF1-11 (the run refuses maths-library overrides and records its environment)** (new, design-review-011) · scenario test · executable
Given a frozen pre-registration whose recipe's `reference_environment` equals the test machine's fingerprint and, in turn, an environment with `OPENBLAS_CORETYPE` set, one with any `NPY_*` variable set (for example `NPY_DISABLE_CPU_FEATURES`), and one with neither,
When `wmj run` starts (and, separately, `wmj verify`),
Then it refuses in the first two cases, naming the variable, before any model is built, and `OPENBLAS_NUM_THREADS=1`, set by the entry point itself, is not refused; `wmj verify` refuses the same overrides (the same two cases, same naming); in the third it runs, and the run manifest records the environment it ran on (the runtime fingerprint: Python, NumPy and OpenBLAS versions and the CPU features NumPy detects, A29/A41 item 2). This supports the publication rule: the first completed run on the named reference environment is the published one (A49 item 7(d)); the environment recorded in the manifest is compared with the recipe's `reference_environment` (the five fields — `platform`, `cpu_features`, `python`, `numpy` and `blas`, cross-cutting ADR-002 rule 1); with a `reference_environment` that differs from the machine in one field, `wmj run` is refused before any model is built, naming that field, and `wmj verify` still runs and reports the field.
**Trace:** NF-1 (same CPU family and library build, requirements v1.5), MU-6; A49 item 7(d). Built in P6-C02d.
**In plain words:** nobody can quietly switch the maths library to a different low-level routine to get a different answer, the judged run finishes only on the agreed machine set-up, and the published result says exactly which set-up produced it; the re-check runs anywhere and says how its machine differs.

**TC-NF2-01** (placeholder filled, design-review-005; amended design-review-011) · scenario test · executable
Given the full result set,
When run on a 4-core consumer laptop CPU and timed with a wall-clock counter,
Then elapsed time is under **600 seconds** (judge ADR-J6 settled OQ-5's runtime half) — a mechanical bound check. *(Design-review-005: `<spec-value>` = 600 s, from judge ADR-J6.)* *(Amended design-review-011, A49 item 8: the run is first timed end to end with real-size stand-in models before the freeze — a provisional result, P6-C02d, freeze condition 4 — and then on the judged run, P6-C03. A time over budget is reported, not an abort; the case then fails and the overrun is disclosed.)*
**In plain words:** the whole judge runs on an ordinary laptop in minutes, and the time is measured, not estimated.

**TC-NF3-01** (placeholder filled, design-review-005) · scenario test · executable
Given the project's dependency manifest,
When compared against the technical spec's named minimal package list — **runtime `{numpy, matplotlib}`, dev `{pytest}`** (cross-cutting ADR-001 / Dependency Budget),
Then no dependency outside that named list is present. *(Design-review-005: the list is filled from cross-cutting's Dependency Budget, which the v1.0 case was pending.)*

**TC-NF4-01** (scan-command corrected design-review-006) · scenario test · executable
Given the full repository text, its commit-message history, **and every object in the local database enumerated via `git cat-file --batch-all-objects --batch`** (design-review-006 repair — Round 6 *executed* the v1.5 `--batch-check` command and found it emits only `<sha> <type> <size>`, never content, so the scan searched nothing and would pass green over any planted term; `--batch` emits each object's full content, which is what the scan greps: executed, `--batch-check` found 0 matches for a planted term, `--batch` found it),
When scanned for a maintained list of forbidden terms (employer name, internal team/committee names — the list itself declared and kept current in the technical spec, in a gitignored local file per the mechanism, never in a tracked one),
Then no match is found. **The mechanism is proven can-fail (design-review-006): a companion check plants a known term into a throwaway commit, runs the exact `--batch` command, and asserts the scan detects it — so a green result means the scan actually looked, not that the command was inert** (the failure mode Round 6 executed against `--batch-check`). This is the one place this project's honesty requirements have real, checkable teeth on a public, first-commit repo.

**TC-NF4-03** (added post-design-review-003) · scenario test · executable
Given a fresh clone of the repository with the one-time `git config core.hooksPath .githooks` setup step never run,
When a commit is made containing a term listed in the (test-only, non-real) local terms file,
Then `python -m wmj run`/`verify`'s own re-run of the scan (P6-C02) still catches it at run time, even though the commit-time pre-commit hook was never active — proving the run-time check is a real, non-hook-dependent safety net, not merely a disclosed gap with no mitigation.

**TC-NF4-02** · scenario test · judged
Given every passage describing banking practice,
When read by someone with banking-industry knowledge,
Then each description is generic and traceable to a publicly documented source (SR 26-2, SS1/23), not phrased in a way that reads as insider or firm-specific detail — NF-4's second clause, which TC-NF4-01's keyword scan cannot catch on its own.

**TC-NF4-04 (negative/phantom-gate — the pre-push hook refuses a forbidden term)** (new, design-review-011) · scenario test · executable
Given a throwaway clone with the one-time setup done (`git config core.hooksPath .githooks`), a test-only, non-real term loaded as a private term, and a local commit carrying that term — once in a file, once in a commit message — made with the commit-time hooks bypassed (`--no-verify`), so only the push hook stands in the way,
When the commit is pushed to a throwaway local remote,
Then `.githooks/pre-push` runs the confidentiality scan over what is being pushed, refuses the push, and names where the match is (never printing a real term); a push without the term goes through. This is the third layer, after the commit hooks (`pre-commit`, `commit-msg`) and the merge hook (`pre-merge-commit`).
**Trace:** NF-4; A49 item 7(c). Built in P6-C02d.
**In plain words:** even if a forbidden word slips past the commit check, it is stopped before it can reach the public repository.

**TC-NF4-05 (the judged run refuses with no private terms loaded)** (new, design-review-011) · scenario test · executable
Given a frozen pre-registration and a run environment in which no private confidentiality terms are loaded — no `WMJ_CONFIDENTIALITY_TERMS` and no `confidentiality_terms.local.txt` (or both present but holding no term) —
When `wmj run` starts,
Then it refuses before any model is built, saying the private terms must be loaded first; with one test-only, non-real term loaded (and no match in the repository) it proceeds past this check; and `wmj verify` with zero private terms still runs (a reader without the owner's terms can still check the published run, TC-RP7-01). Loading the owner's real terms (owner action D23) is a freeze precondition (A49 item 7(a), freeze condition 5).
**Trace:** NF-4, NF-5; A49 item 7(a). Built in P6-C02d.
**In plain words:** the published run cannot happen while the confidentiality check has nothing to look for, because a scan with an empty list passes everything.

**TC-NF5-01** · scenario test · judged
Given any published output (chart, caption, verdict record, or prose),
When read against what the underlying data actually shows,
Then no claim exceeds what the evidence supports, and every place the harness cannot demonstrate something says so rather than omitting it.

**TC-NF5-02** (added post-design-review-003) · scenario test · executable
Given a committed `specs/*.html` or `requirements/*.html` file and its `.md` twin,
When the `.md` file's current SHA-256 hash is compared against the hash embedded in the `.html` file's `<!-- generated-from: ... -->` comment,
Then the two match — proving the `.html` a human might read is genuinely generated from the exact `.md` a human approves, not a stale or hand-edited copy (design-review-002 introduced this mechanism; design-review-003 found it had no test case, no requirement trace, and no build chunk, and traced it here to NF-5's no-overclaiming principle).

**TC-NF6-01** (rewritten design-review-004: denylist → allowlist) · property-based test (import graph) · executable
Given the judge package's AST,
When every `Import`/`ImportFrom` node's top-level module is checked against the allowlist **`{numpy, math, dataclasses, typing}`**,
Then any import outside the allowlist fails the gate — judge.md §4's own "nothing else" claim, enforced as stated. (This subsumes, with nothing left to enumerate, every prior import-shaped denylist check — the `wmj.*` packages, the twelve ambient modules, `importlib`, `random`, `builtins`, and every module nobody thought to list. Four review rounds each evaded the then-current denylist within one round; an allowlist cannot have the omission problem. NF-6's original "no imports from worlds/models/reporting" is a strict subset of this check.)

**TC-NF6-02** (rewritten design-review-005 — reframed as lint, list widened) · property-based test (AST identifiers) · executable
Given the judge package's AST,
When scanned for the identifiers `exec`, `eval`, `compile`, `__import__`, `__builtins__`, `globals`, `vars`, `getattr`, `__globals__`, `__subclasses__`, `__bases__`, `__mro__`, or `__class__` appearing **anywhere** — as a `Name` id, an `Attribute` attr, or an import alias,
Then the file is **flagged for review** (a strong lint signal — the judge is pure arithmetic and none of these has a legitimate use in it). **This is fast lint, not a completeness proof, and its identifier list is explicitly not claimed complete (design-review-005 — Round 5 executed evasions past the v1.4 list: `getattr(np, "__builtins__")["eval"]`, string-concatenated identifiers, `().__class__.__base__.__subclasses__()`): no finite identifier list bounds Python reflection, which is why the load-bearing purity control is the runtime harness TC-JU12-01, not this scan.**

**TC-NF6-03** (rewritten design-review-004) · property-based test (import graph) · executable
Given the judge package's AST,
When scanned for any `Import`/`ImportFrom` whose dotted module path begins `numpy.random`, and any `Attribute` node whose attr is `random`,
Then none is found — `numpy.random` is banned **wholesale** in the judge, which computes deterministic metrics and needs no randomness at all (JU-12). (The previous Generator/PCG64 exception implied otherwise and forced a name-by-name pattern that `from numpy.random import rand` and `import numpy.random as npr` both walked straight past; a total ban has no pattern to evade. The bare-`attr == "random"` rule is deliberately over-broad; TC-NF6-06 guards the false-positive side.)

**TC-NF6-04 (negative/phantom-gate — the lint's regression corpus)** (updated design-review-005) · mutation test (fixture corpus) · executable
Given one fixture file under `tests/gates/fixtures/` for every concrete evasion any review round has documented — bare/aliased/from-imports of forbidden modules; `importlib` aliasing; `getattr` indirection; `__builtins__` attribute routes; `exec`/`eval`/`compile` payloads; both `numpy.random` import idioms; identifier rebinding; **and the Round-5 reflection routes: `<fn>.__globals__[...]`, `getattr(<allowlisted>, "__builtins__")[...]`, string-concatenated identifiers, and `().__class__.__base__.__subclasses__()`**,
When the static lint is run against each fixture,
Then it flags **every** fixture — keeping the lint from regressing on known tricks. **This is the lint's regression floor, explicitly NOT a completeness contract (design-review-005 correction — the v1.4 text called it "the gate's completeness claim, exactly this, no more," which Round 5 falsified by executing a route outside the corpus): completeness is delivered by the runtime harness TC-JU12-01; this corpus only pins the fast lint against known evasions.**

**TC-NF6-05 — superseded (design-review-004)** · tombstone · not executable
Former content (the `<numpy-alias>.random.<name>` attribute pattern) is absorbed and strengthened by TC-NF6-03's wholesale ban. The ID is retained per this document's append-only discipline so no ID silently vanishes; it appears in no tally except the total.

**TC-NF6-06 (clean-pass / false-positive guard)** (rewritten design-review-004) · scenario test · executable
Given the real, legitimate judge source,
When the full gate (TC-NF6-01 through -03) runs against it,
Then it passes — necessary because TC-NF6-02 and TC-NF6-03 are deliberately over-broad, and a gate that cries wolf gets disabled by the people it inconveniences.

**TC-NF6-07 (models→worlds import gate)** (new, design-review-005) · property-based test (import graph) · executable
Given the AST of every module under `wmj/models/`,
When each is scanned for an import of `wmj.worlds` or any `wmj.worlds` submodule — comparing, for an `ImportFrom`, the **joined** `node.module + "." + alias.name` as well as `node.module` itself,
Then none is found — enforcing "models never import world internals" (models §6), the claim the entire `WorldContext` ADR was built to satisfy and which Round 5 found had no gate (every existing gate pointed the other way). `from wmj.worlds import lv` is caught by the joined comparison, not only `import wmj.worlds.lv`. This is the models-side twin of TC-MU9-01(c).

**TC-NF6-08 (models→harness import gate)** (new, design-review-007) · property-based test (import graph) · executable
Given the AST of every module under `wmj/models/`,
When each is scanned for an import of `wmj.harness` or any `wmj.harness` submodule — the same joined `node.module + "." + alias.name` comparison as TC-NF6-07,
Then none is found — enforcing "models never import the harness," the invariant the `SeedSource`-in-`wmj.models.base` design depends on (a fixture rebuilds `direct`'s stream with no harness import). Round 7 found this direction asserted as settled fact but enforced by no gate (TC-NF6-07 checks models→worlds; TC-MU9-01(c) checks the other four packages' imports *toward* models; neither checks models' imports *out* toward the harness). Executed: catches `import wmj.harness` and `from wmj.harness.trials import build_roster`, passes on `from wmj.models.base import SeedSource, component_key`. (`wmj.models.base` is model-side, so the harness importing *it* is the allowed direction, admitted by TC-MU9-01(c)'s allowlist.)

**TC-NF6-09 (models→judge / models→reporting import gate)** (new, design-review-008) · property-based test (import graph) · executable
Given the AST of every module under `wmj/models/`,
When each is scanned for an import of `wmj.judge` or `wmj.reporting` (or any of their submodules) — the same joined `node.module + "." + alias.name` comparison as TC-NF6-07/08,
Then none is found — closing the same class of gap TC-NF6-07/08 closed for `worlds`/`harness`, but for the two remaining sideways directions, which Round 8 found undisclosed as well as unenforced (nothing checked what `wmj/models/*` imports toward `wmj.judge` or `wmj.reporting`, so a model file could in principle reach sideways into judge threshold constants or reporting internals — including hand-tuning a fixture's corruption against the judge's own thresholds, the exact prereg-gaming category MU-6/ADR-M5 otherwise police). `wmj/models/*`'s only sanctioned outward imports are, completely: `numpy`, `math`, `dataclasses`, `typing`, `__future__`, `wmj.errors`, `hashlib`, `wmj.models.base`, `wmj.models.registry` (**corrected design-review-009 I5** — the previous wording here, and cross-cutting ADR-003's own sentence, omitted `wmj.errors`/`hashlib`/`__future__`, which the already-built and already-reviewed `wmj/models/base.py` legitimately needs; a spec correction applied verbatim, not just enforced by a gate that quietly diverged from it).

**TC-NF6-10 (reporting's own outward-import gate)** (new, design-review-009 I3/A9; allowlist amended design-review-011) · property-based test (import graph) · executable
Given the AST of every module under `wmj/reporting/`,
When each is scanned against a full allowlist — `numpy`, `matplotlib`, `math`, `dataclasses`, `typing`, `pathlib`, `re`, `importlib.metadata`, `wmj.errors`, `wmj.judge` (read-only, the `Verdict` type — reporting.md §4), **`wmj.harness.serialize` (exactly that one module, so the writer uses the one shared serializer for `out/verdicts/*.json` and `run-manifest.json`; the rest of the harness stays forbidden — design-review-011, backlog A39 item 24, owner decision 2026-10-26)**, and reporting's own package,
Then any import outside that set is flagged, including any other `wmj.harness` module. Reporting was the one package among the four (judge, models, worlds, reporting) whose ADR-003 layering claim had no mechanical gate — an inconsistency design-review-009's Structural and Security panels both flagged: reporting is the sole writer of every public `out/` artefact (design-review-008 C8), so it is the last boundary before content becomes public (NF-4), and the separate-process byte-identity gate (TC-NF1-01) structurally cannot catch a *deterministic* leak through it (a stable path/hostname/env-var read via an accidentally-imported `os`/`socket` is identical across all ten runs, so a gate that only flags variation never sees it). This is a fast lint, not a completeness proof — the same disclaimer as TC-NF6-01/07/08/09 — but it is, uniquely for reporting, the only mechanical control of any kind at this boundary.
**In plain words:** the reporting code may use only a short named list of tools, plus the one shared file-writing routine, so it cannot quietly read the machine or reach into the rest of the harness.

**TC-NF6-11 (negative/phantom-gate — the metaclass structural ban)** (new, design-review-009 A3/I6) · mutation test (fixture) · executable
Given the `class X(metaclass=Y): ...` fixture already used to prove the judge gate's metaclass check fires (`tests/gates/fixtures/metaclass_namespace_capture_route.py`),
When the check is run in isolation against that fixture,
Then it is flagged specifically by the structural metaclass scan (`scan_metaclass_usage`), independent of any banned-identifier hit — closing the orphan design-review-009's Requirements Coverage panel found: the check was built and applied (judge and models gates) but traced to no test-case ID, and TC-NF6-02's "no finite identifier list bounds Python reflection" disclaimer does not cover it, since a `metaclass=` keyword argument is a structurally different AST shape (a `ClassDef` keyword, not a `Name`/`Attribute`/import-alias) than anything TC-NF6-02 enumerates.

**TC-NF1-07 (seed-key colon rejection)** (new, design-review-007) · mutation test · executable
Given `component_key`'s pinned construction (cross-cutting ADR-002 rule 2),
When it is called with a part containing the `:` delimiter — e.g. `component_key("a:b", "c")` — or the current colon-free vocabulary — e.g. `component_key("lv", "training", "eval-starts")`,
Then the colon-bearing call raises `SeedKeyError` (the join is not injective across parts straddling a `:`, executed: `component_key('a:b','c') == component_key('a','b:c')` before the guard), while the legitimate call succeeds — so "adding a model/world/region provably never shifts another's stream" is enforced by construction, not by luck of the current names never containing a colon.

---

## Traceability Matrix

| Requirement | Test Cases | Requirement | Test Cases |
|---|---|---|---|
| WD-1 | TC-WD1-01 | JU-2 | TC-JU2-01 |
| WD-2 | TC-WD2-01, -02 | JU-3 | TC-JU3-01 |
| WD-3 | TC-WD3-01, -02, -03, -04 | JU-4 | TC-JU4-01, -02 |
| WD-4 | TC-WD4-01, -02; MU3-05 (d) (benchmark kicks) | JU-5 | TC-JU5-01, -02 |
| WD-5 | TC-WD5-01, -02; MU3-05 (action axis at step 1) | JU-6 | TC-JU6-01, -02, -03 |
| WD-6 | TC-WD6-01, -02 | JU-7 | TC-JU7-01, -02, -03 |
| WD-7 | TC-WD7-01, -02 | JU-8 | TC-JU8-01, -02, -03; NF1-05/-06 (paired starts, per-region partitioning — ADR-004) |
| WD-8 | — (Won't; nothing to verify) | JU-9 | TC-JU9-01, -02, -03, -04 |
| MU-1 | TC-MU1-01, -02, -03, -04 | JU-10 | TC-JU10-01, -02 |
| MU-2 | TC-MU2-01, -02, -03; -MU6-05 (baseline-scope) | JU-11 | TC-JU11-01, -02 |
| MU-3 | TC-MU3-01, -02, -03, -04, -05, -06 | JU-12 | TC-JU12-01, -02, -03, -04 |
| MU-4 | TC-MU4-01, -02 | JU-13 | TC-JU13-01 |
| MU-5 | TC-MU5-01, -02, -03, -04, -05, -06 | RP-1 | TC-RP1-01 |
| MU-6 | TC-MU6-01, -02, -03, -04, -05, -06, -07, -08, -09, -10, -11, -12 | RP-2 | TC-RP2-01 |
| MU-7 | TC-MU7-01, -02, -03 | RP-3 | TC-RP3-01 |
| MU-8 | TC-MU8-01 | RP-4 | TC-RP4-01, -02 |
| MU-9 | TC-MU9-01, -02, -03 | RP-5 | TC-RP5-01 |
| MU-10 | — (Won't; nothing to verify) | RP-6 | TC-RP6-01, RP-CARD-01 |
| JU-1 | TC-JU1-01, -02 | RP-7 | TC-RP7-01, -02, -03 |
| | | RP-8 | TC-RP8-01 |
| NF-1 | TC-NF1-01, -02, -03, -04, -05, -07, -08, -09, -10, -11 (-06 superseded tombstone) | NF-4 | TC-NF4-01, -02, -03, -04, -05 |
| NF-2 | TC-NF2-01 | NF-5 | TC-NF5-01, -02 |
| NF-3 | TC-NF3-01 | NF-6 | TC-NF6-01, -02, -03, -04, -06, -07, -08, -09, -10, -11 (-05 superseded tombstone) |

**Every Must and the one mechanically-testable Won't (JU-13) has at least one case. Zero orphan requirements, zero orphan cases.** WD-8 and MU-10 are the two Won'ts with nothing to verify by design (they describe absence, not behaviour).

**Totals:** 128 case IDs (126 live) across 45 requirements (design-review-011 (v1.8) added thirteen — TC-MU3-05, TC-MU3-06, TC-MU5-06, TC-MU6-10, TC-MU6-11, TC-MU6-12, TC-JU6-03, TC-JU7-03, TC-JU9-04, TC-RP7-03, TC-NF1-11, TC-NF4-04, TC-NF4-05 — and amended TC-JU4-01, TC-JU8-02, TC-JU9-01, TC-JU9-03, TC-JU10-01, TC-MU3-01/-02/-03, TC-MU5-01, TC-MU7-01, TC-MU9-01, TC-RP1-01, TC-RP-CARD-01, TC-RP7-01, TC-NF1-10, TC-NF2-01 and TC-NF6-10, and, at its fix-check, TC-RP2-01, TC-RP3-01, TC-JU12-01, TC-JU12-04, TC-MU1-03 and TC-MU1-04; design-review-010 (v1.7) added eleven — TC-WD2-02, TC-WD3-04, TC-MU1-04, TC-MU5-04, TC-MU5-05, TC-MU6-06, TC-MU6-07, TC-MU6-08, TC-MU6-09, TC-MU7-03, TC-NF1-10 — and rewrote TC-MU6-01/-04 to the freeze commit) — grown round by round (70 after design-review-001/002; +9 after `/gvm-design-review` design-review-003 — Round 3, dual/blind — found: TC-MU9-02, a phantom-gate pairing TC-MU9-01 could not previously have, since its prior git-diff mechanism was structurally incapable of failing; TC-JU9-03, a property test enforcing the `exceptions.observed`/`trials.is_exception` invariant judge.md's prose only asserted; TC-NF6-02 through -06, splitting the single `TC-NF6-01` into one ID per AST-gate check plus a phantom-gate pairing, after the gate grew from one check to five across two rounds with no corresponding test-ID growth; TC-NF4-03, proving the run-time confidentiality scan is a real safety net independent of whether the pre-commit hook was ever installed; TC-NF5-02, covering the previously-orphaned `.md`/`.html` spec-parity hash check. Count independently verified via `grep -c '^\*\*TC-'` = **128** (re-run at design-review-011; it read 115 through v1.7 and 104 through v1.6), not carried forward by arithmetic; **design-review-006 (v1.3) added four cases (TC-JU12-03, TC-NF1-04, TC-MU6-03, TC-MU7-02) to the 85; design-review-007 (v1.4) added eight (TC-NF6-08, TC-NF1-07, TC-NF1-05, TC-NF1-06, TC-MU6-04, TC-MU6-05, TC-JU12-04, TC-RP7-02); design-review-008 (v1.5) added three (TC-NF6-09, TC-NF1-08, TC-NF1-09) to the 97; design-review-009 (v1.6) added three (TC-MU2-03, TC-NF6-10, TC-NF6-11) to the 100 — the executed build's own review closing two orphan fail-loud mechanisms (the metaclass structural ban, the baseline spreads' `DegenerateSpreadError` guard) that had no phantom-gate case, plus reporting's previously-ungated outward imports — then accepted **TC-MU3-04** (the action-blind check + fixture, B1) into MU-3's fixture family, sourced from external evidence and routed through the front door before any build; two IDs, TC-NF6-05 and TC-NF1-06, are superseded tombstones, so 102 cases are live**). 16 negative/phantom-gate cases (TC-WD3-02, TC-WD7-02, TC-NF1-02, TC-JU9-02, TC-JU11-02, TC-MU9-02, TC-NF6-04, TC-JU12-02, TC-JU12-03, TC-NF1-07, TC-MU6-04, TC-MU2-03, TC-NF6-11, TC-JU6-03, TC-RP7-03 and TC-NF4-04 — the seed-key colon, prereg-content-drift, degenerate-spread, metaclass, frozen-forecast, edited-publication and pre-push can-fail proofs; TC-NF6-06 is the complementary clean-pass guard, not counted here). 20 property-based cases, counted from the case headers at design-review-011 (TC-WD3-04, TC-MU1-04, TC-MU7-02, TC-JU1-02, TC-JU4-02, TC-JU5-02, TC-JU9-03, TC-JU9-04, TC-JU12-01, TC-NF1-03, TC-NF1-04, TC-NF1-05, TC-NF1-10, TC-NF6-01, TC-NF6-02, TC-NF6-03, TC-NF6-07, TC-NF6-08, TC-NF6-09, TC-NF6-10; the earlier list of 17 left out the three v1.7 property cases TC-WD3-04, TC-MU1-04 and TC-NF1-10, and named TC-NF1-08, which is a mutation test). 7 cases marked *judged* rather than *executable* (TC-MU6-02, TC-JU10-02, TC-RP5-01, TC-NF4-02, TC-NF5-01, TC-RP-CARD-01, TC-JU12-04 — plain-language and human-comprehension checks that genuinely need a reader, not a script). **All three former `<spec-value>` placeholders are now filled** from the settled specs (TC-JU8-02 → N=200, TC-NF2-01 → 600 s, TC-NF3-01 → `{numpy, matplotlib}`+dev `{pytest}`; design-review-005 — no case now carries an unresolved `<spec-value>`). 2 cases marked *(supporting)* — they validate wiring between two requirements rather than being the primary coverage of either (TC-MU2-02, TC-JU8-03).

---

*Developed using the Grounded Vibe Methodology*
