# Spec corrections backlog — input to the next design-review round

**In plain words:** while building, we found places where the written
specs turned out to be wrong, stale, or missing something the code
genuinely needed — and one idea from outside the project worth
considering. None of these were fixed in the spec documents
themselves during the build, on purpose: a build chunk that edits an
already-reviewed spec to match what it just built is moving the
goalposts after the fact, which is the exact habit this project exists
to police (MU-6, JU-11). Instead each was fixed in code where it had
to be, documented at the point of discovery, and collected here as the
single input list for Round 9 of design review (already owed under
BC-2 to independently check the v1.8 fixes).

Every item below is also recorded, with its executed evidence, in the
handover or prompt file named next to it.

---

## A. Spec text falsified by the build (corrections)

| # | Document | What the spec says | What the build found | Where recorded |
|---|---|---|---|---|
| A1 | `specs/worlds.md` §8 | Pins the LV TC-WD1-01 hand-verified reference state as `(4.0, 2.5)`. | That point is the LV world's own equilibrium (dx/dt = dy/dt = 0 there exactly). RK4 of an exactly-zero derivative returns the input unchanged whatever the integrator does, so a test at that state cannot catch an integrator bug — only a wrong-constant bug. The build hand-verified at `(4.5, 2.0)` instead. | `build/prompts/P1-C02.md`, `tests/unit/worlds/test_lv.py` docstring |
| A2 | `specs/worlds.md` §8 | Says the pendulum reference value "must be (re-)computed from the design-review-002-corrected EOM" — but records no recomputed value. | The build computed one via an independent plain-Python RK4 from `(0.1, 0.1, 0, 0)`, `dt=0.002`, `u=0`; a second independent re-derivation during review matched to all 16 printed significant digits. The spec should pin this value. | `build/prompts/P2-C02.md`, `tests/unit/worlds/test_pendulum.py` |
| A3 | `specs/cross-cutting.md` ADR-003, TC-NF6-02 | Pins the judge's banned-identifier list at 13 names. | Six independent review rounds on the gate found real, executed bypasses using names not on the list. The build's list is 23 plus a structural metaclass check: `__dict__`, `__getattribute__`, `locals`, `__traceback__`, `tb_frame`, `tb_next`, `f_globals`, `f_locals`, `f_builtins`, `f_back`, and `class X(metaclass=...)`. Each is a well-known reflection primitive of the same class as the already-banned `vars`/`getattr` — omissions from the pinned list, not new kinds of route. (The static lint remains, by design, lint and not a completeness proof; ADR-002 rule 3's `ctypes`/pre-capture residual stands.) | `build/prompts/P1-C03.md` (five addenda), `tests/gates/test_import_graph.py` module docstring |
| A4 | `specs/cross-cutting.md` ADR-003, TC-NF6-09 | Claims `wmj/models/*`'s "only sanctioned outward imports are now, completely: numpy, math, dataclasses, typing, wmj.models.base, wmj.models.registry — nothing else, in any direction." | Already-reviewed P1-C01 code falsifies it: `wmj/models/base.py` needs `wmj.errors` (the pinned "every wmj exception subclasses WmjError" convention) and `hashlib` (`component_key`'s blake2b digest, ADR-002 rule 2). The build's models allowlist includes both. | `build/prompts/P1-C03.md`, `tests/gates/test_import_graph.py` |
| A5 | `specs/cross-cutting.md` ADR-003, TC-NF6-01 | Judge allowlist `{numpy, math, dataclasses, typing}` with no mention of `__future__` or same-package imports. | Every file carries `from __future__ import annotations` (mandated by the Development Conventions), and `judge/skill.py` legitimately imports `judge/_normal.py`. A literal reading refuses both. The build allows `__future__` and `wmj.judge.*`. The spec should say so. | `tests/gates/test_import_graph.py` |
| A6 | `specs/worlds.md` ADR-W3; `test-cases.md` TC-WD4-01 | LV's divergence curve "grows sub-exponentially (log-separation vs step is concave/linear)" / "grows roughly linearly rather than exponentially". | Executed at full scale (64 starts, δ₀=1e-6, H=700): LV's median separation is **flat** over its declared horizon (1.0e-6 → 1.0e-6, oscillating) — orbits are neutrally stable, so a nearby orbit neither converges nor diverges. The linear "phase drift" the spec names is real but only visible over many cycles (3.7× at 7,000 steps ≈ 20 cycles). The honest, executable assertion is *bounded / sub-exponential over the declared horizon*, which the build asserts; "grows roughly linearly" is not observable at H=700 and should be reworded. | `build/prompts/P2-C03.md`, `tests/unit/worlds/test_divergence.py` |
| A7 | `specs/worlds.md` ADR-W1; `test-cases.md` TC-WD3-03; §5 artefact field `conserved_rel_drift_max` | Drift bound "1e-6 (relative)" with the normaliser unstated (implicitly relative to the initial value). | LV's invariant V(x,y) crosses zero inside the training box (min |V₀| over 64 starts = 8.2e-4), so drift/|V₀| reports **1.6e-6 — over the bound — for an absolute drift of 2.2e-9**. A normaliser that passes through zero is not a measurement. The bound's stated purpose (protect the climatology's *binning* of the invariant) implies the invariant's dynamic range over the region as the unit: 6.7e-9 for LV. The build defines `conserved_rel_drift_max = max|ΔV| / span(V₀ over all benchmark starts)` and reports the literal figure alongside as `conserved_rel_drift_max_vs_initial`. The spec should pin the normaliser. | `build/prompts/P2-C03.md`, `src/wmj/harness/benchmarks.py` docstring |
| A8 | `specs/models.md` ADR-M2; `test-cases.md` TC-MU2-01 | Persistence spread is "the per-dimension standard deviation of one-step state changes over the training dataset" — `ddof` (population vs sample) is left unpinned. | `ddof` **changes the emitted bytes** of every persistence forecast, hence every downstream CRPS, skill score and Verdict, so it cannot stay a renderer's-discretion detail under NF-1 byte-reproducibility. The build makes the fit an explicit public `fit_persistence_spread` with **`ddof=1`** (sample std — the training set is a sample of the world, and ADR-M3's ensemble spread also carries Bessel's correction), and refuses a zero/non-finite spread loudly (`DegenerateSpreadError`) rather than emitting a zero-width forecast the CRPS would reject. The spec should pin `ddof=1` (and the same for linear's residual spread, P3-C02). | `build/prompts/P2-C05.md`, `src/wmj/models/baselines.py` |
| A9 | `specs/cross-cutting.md` ADR-003; `specs/reporting.md` §4; `test-cases.md` TC-NF6-xx family | The import-graph gate (`tests/gates/test_import_graph.py`) mechanically pins the **judge**'s allowlist (TC-NF6-01..09) and the **models** outward-import rule, but there is no automated gate for **reporting**'s stated layering (matplotlib / numpy / stdlib / judge-types / own-package only, ADR-003). | P2-C05's independent review verified reporting's imports by grep this pass, but a future chunk could add `from wmj.worlds import lv` to `reporting/` with no test catching it — the same silent-drift risk the judge gate exists to close. Cheap to add a `REPORTING_ALLOWLIST` check mirroring the models one. Design review should decide whether reporting's layering warrants a mechanical gate. | independent review of P2-C05; `tests/gates/test_import_graph.py` |

## B. New-requirement candidate (from outside the project)

| # | Source | The idea | Why it fits | Why it is NOT added now |
|---|---|---|---|---|
| B1 | *What-If World: A Causal Benchmark for General World Models in Embodied Scenarios* (arXiv 2605.27589), surfaced while looking at World Labs' Atlas release (Sept 2026) | An **action-blind** check for models under test: same starting state, two different actions, the model's two predictions must differ. That paper's headline finding: across nine models, in 13.1% of cases every single-trajectory check passed yet the paired check failed — the model produced two convincing futures that were causally identical, i.e. it silently ignored the action. | This project already checks that the *world's* action lever is real (TC-WD2-01: a non-null action must change the outcome). It does not check that a *model* responds to the action. A model that ignores its action input scores fine on null-action trials and fails with no signal — the "disguised `(state) → next_state` forecaster" trap TC-WD2-01 guards against, one layer up. Fixture-shaped: it would sit beside the three MU-3 fixtures as a fourth engineered failure mode (labelled as a fixture, never a finding — MU-4, RP-8). Scope-neutral: one more check of the kind the judge already makes. | Adding a new failure-mode check mid-build, after reading a paper, is the goalpost-moving pattern MU-6/JU-11 police. It should enter the way everything else did: requirements → test case → design review → build. |

Context, for the record: World Labs' own taxonomy splits "world
models" into renderers (visual fidelity), simulators (physically
faithful state), and planners. Atlas is evaluated as a renderer /
reconstructor (camera-conditioned generation quality, 3D
reconstruction accuracy). Its "control" is camera pose, not an
intervention on world state. It is therefore not the kind of model
this judge grades — and its release reports no calibration, no trust
horizon, and no independent verdict, which restates the essay's thesis
rather than challenging it. Public sources only:
worldlabs.ai/blog/atlas, worldlabs.ai/blog/taxonomy-of-world-models,
arXiv 2605.27589, arXiv 2601.21282 (WorldBench: SOTA video world
models degrade sharply after 5–9 autoregressive frames — a trust
horizon in frames, reported as accuracy only).

---

## How to consume this list

Round 9 (`/gvm-design-review`) takes this file as its stated focus.
Section A items are corrections: the spec should be brought to match
the executed evidence, or the evidence challenged. Section B is a
decision: accept into requirements (then `/gvm-test-cases` and a build
chunk), or decline with a reason. Either way the outcome is recorded
in `reviews/calibration.md` like every other round.

---

## Disposition (Round 9, 2026-09-04)

Every Section A item resolved this round, per the user's explicit direction
after Round 9's verdict ("Build with caveats") and triage: fix everything
byte-affecting now, before pre-registration makes it a one-way door.

| # | Disposition |
|---|---|
| A1 | Spec corrected (`specs/worlds.md` §4.1/§8): LV reference moved to (4.5, 2.0), independently re-derived a second time this round (two independent plain-Python RK4 implementations, matching to every printed digit) per the blind panel's condition. |
| A2 | Spec corrected (`specs/worlds.md` §8): pendulum reference value pinned, matching the already-built test constant to all 16 digits. |
| A3 | Spec corrected (`specs/cross-cutting.md`): identifier list updated to the 23 actually enforced + metaclass ban; one sentence added naming the round-over-round growth pattern honestly (blind panel's condition). Traced to a test case (TC-NF6-11). |
| A4 | Spec corrected (`specs/cross-cutting.md`, `test-cases/test-cases.md` TC-NF6-09): models allowlist sentence now includes `__future__`, `wmj.errors`, `hashlib` — Contracts panel's finding that the originally-proposed fix text was itself still incomplete was applied. |
| A5 | Spec corrected alongside A4 (`__future__` + same-package `wmj.judge.*` already covered by A4's edit's neighbouring text). |
| A6 | Spec corrected (`specs/worlds.md` ADR-W3, `test-cases/test-cases.md` TC-WD4-01): "grows roughly linearly" replaced with "bounded / sub-exponential over the declared horizon," asserted two-sided in both the spec prose and the code (`tests/unit/worlds/test_divergence.py`). |
| A7 | **Code fixed, not just documented.** The interim per-run pooled normaliser (itself already a correction, but pooling every declared region's starts into one span) was replaced with a per-region deterministic grid (`wmj.worlds.divergence.conserved_quantity_range`) — no RNG, no `n_starts`, never pooled across regions. Executed at full scale for both worlds; the `1e-6` bound re-validated against the new figures (worst case 2.7× margin, not "orders of magnitude" — the spec now says so honestly). `specs/worlds.md` ADR-W1 and §5's worked example both corrected. |
| A8 | **Code fixed.** `_fit_linear_spread` (private, `ddof=0`, unguarded) replaced by public `fit_linear_spread`, sharing one implementation with `fit_persistence_spread` (`ddof=1`, `DegenerateSpreadError` guard) — the exact asymmetry four panels (C1) flagged. `specs/models.md` ADR-M2 now pins `ddof=1` for both baselines explicitly. |
| A9 | **Code added.** `REPORTING_ALLOWLIST` gate (`tests/gates/test_import_graph.py`, `TC-NF6-10`) mirroring the models gate, per three of four panels' recommendation. `specs/cross-cutting.md` records the rationale (reporting is the sole `out/` writer; byte-identity cannot catch a deterministic leak there). |

Two orphan fail-loud mechanisms Requirements Coverage flagged (the metaclass
structural check, `DegenerateSpreadError`) now have phantom-gate test cases
(`TC-NF6-11`, `TC-MU2-03`).

**Section B (B1, the action-blind model check):** not decided in this pass —
routed separately, per the panels' own recommendation, through
`requirements/requirements.md` (which the user must explicitly approve,
per this project's standing gate) before any test case or build chunk.

All fixes re-verified: full fast suite green (`pytest -m "not slow"`), the
full-scale slow gate green for both worlds, `tests/gates/` green including
the two new gate additions.

---

## Taxonomy notes — senses of "world model" this judge does not grade

Recorded for the essay's scope statement, not as scope changes. Each is a
public artefact that uses the phrase "world model" for something the judge
deliberately does not grade; together they are evidence for the thesis
that the term has no shared definition, let alone shared measurement.

| Source | What it calls a "world model" | Why the judge does not grade it |
|---|---|---|
| World Labs, *Atlas* (Sept 2026, worldlabs.ai/blog/atlas) | A camera-conditioned renderer / 3-D reconstructor. | Its "control" is camera pose, not an intervention on world state; it reports no calibration, no trust horizon, no independent verdict. See B1's context above. |
| DeepLethe, *Utopia* (github.com/deeplethe/utopia, tagline "World's first open-source enterprise world model") | A Rust enterprise knowledge-management system: a bitemporal knowledge graph with document ingestion, hybrid text/vector search, an editable ontology, and a RAG chat interface. | It simulates nothing, predicts no next state, and responds to no action — there is no dynamics, trajectory, or horizon to grade. Its "governs itself" claim is conflict detection over graph facts, with no calibration, trust horizon, pre-registration, or independent verdict: the "governance in name only" the essay argues against, on a different object. Its bitemporal "what was true / when we believed it" idea is a weaker cousin of this project's own pre-registration proof (a git blob hash at first commit, `check_prereg`, TC-MU6-04 — a content hash, not a database timestamp). Nothing to borrow. |

---

## Disposition (code-review-001, 2026-09-05)

The first code review's findings, closed on the user's "close them"
authorisation in one pass. Every fix was verified by the fast suite (223
tests, 18 new), the gates (including the ten-run separate-process
byte-identity gate), and the full-scale slow gate for both worlds.

| Finding | Disposition |
|---|---|
| I1 — this session's own reconciliation gaps | **Fixed.** `__future__` added to cross-cutting item 10's allowlist sentence; TC-NF6-10 wired into the four reporting-gate test names, TC-NF6-11 into the metaclass isolation test, TC-MU2-03 into all five degenerate-spread tests; the full-scale TC-WD4-01 gate now asserts the two-sided band its fast counterpart has. |
| I2 — stale `ddof` docstring in `baselines.py` | **Fixed.** Docstring now states `ddof=1` as ADR-M2's pinned decision and cites it; the "backlog candidate" framing is gone. |
| I3 — `assert_single_threaded()` dead code | **Fixed.** `cli.main()` asserts the guard on every entry; `tests/conftest.py` now sets it for the test process itself before NumPy loads (the test process was previously running at ambient thread count with nothing saying so); a phantom-gate test proves `main()` refuses when a variable is wrong. |
| I4 — tautological `within_bound` | **Fixed.** The field is now derived from the same comparison the gate makes, with the gate raising immediately after; a comment states plainly that in any *returned* artefact it is necessarily True and why the field is kept. |
| I5 — phantom-gate discipline gap | **Fixed.** Seven new `_validate` cases in `test_horizon_plot.py` (dt negative/NaN/wrong-type, per_region not a list, entry not a dict, block not a dict, single step), `SeedKeyError` on `my_name=None`, `CaptionLengthError` on a fourth sentence, and the CLI's `wmj run` fallthrough (exit 2) — every fail-loud guard the panel named now has a test proving it fires. |
| I6 — unguarded `ZeroDivisionError` from `--n-trials 0` | **Fixed.** `PreviewArgumentError` (a `WmjError`) names the argument and why; `n_starts`, `n_trials`, `horizon` are all validated `>= 1` at the producer, with tests. |
| I7 — frozen dataclasses handing back shared mutable arrays | **Fixed.** `Prediction`, `WorldContext`, `RegionSpec`, `OutRegion` mark their arrays read-only in `__post_init__`; `_fit_spread` returns a read-only vector. A stray in-place write now raises immediately. Tests prove it for all four types. |
| I8 — silent `span<=0` unit-change fallback | **Fixed.** `DegenerateInvariantRangeError` is raised for a region whose invariant has no finite positive range; a stub constant-invariant world proves it fires. |
| Panel F — five stub-detection findings | **Dismissed** as heuristic false positives: `PersistenceModel.reset()` (documented no-op), `within_tolerance`, `declared_region_names`, `lv.regions`, `pendulum.regions` are fully-implemented single-statement functions, not placeholders. No code change. |
| Minor — `skill_score` precondition | **Adopted.** `NonPositiveBaselineError` (judge-local `ValueError`, per the judge's no-`wmj.errors` rule) guards the division; tested. |
| Minor — `conserved_rel_drift_max_vs_initial` nullability | **Adopted.** worlds.md §5 now states the field is `float \| null` and why. |
| Minor — `DEFAULT_N_STARTS` duplicated | **Adopted.** `preview.py` imports it from `benchmarks.py`. The dev-seed literal in tests is left as-is on purpose — each test pins its own seed for readability. |
| Minor — `conserved_quantity_range` untested directly | **Adopted.** A fast direct test covers the 2-D and 4-D boxes, determinism, the convex minimum at the equilibrium, and the per-axis floor. |
| Minor — `null_action` hardcoded shape | **Adopted.** `build_divergence_artefact` passes `np.zeros(world.a)` explicitly. |
| Minor — stale `regions.py` docstring claim | **Adopted.** Names the test that covers the path. |
| Minor — comment/assertion band mismatch | **Adopted.** The comment now says the asserted band is deliberately wider than the observed one, and why. |
| Minor — "hand" → "handed" typo | **Adopted.** |
| Minor — global `rcParams` mutation | **Adopted (test-side).** An autouse `rc_context` fixture restores rcParams around every reporting test; `style.py` documents why the single global style is safe and what to do if a second style is ever needed (scope creation *and* save, because `svg.hashsalt` must be in force at save time). Production code unchanged on purpose. |
| Minor — non-atomic artefact writes | **Adopted.** Every writer (`skeleton`, `captions`, `style.save_figure`) writes to a sibling `.tmp` and `Path.replace()`s it. **The reporting gate (TC-NF6-10) caught the first draft of this fix** — it used `import os` for `os.replace`, precisely the ambient-capability import the gate exists to keep out of the package that writes public output; `Path.replace` is atomic and already sanctioned. Concurrent invocation against one `out/` is documented as unsupported in the CLI docstring. |

Two things the review changed beyond its own findings: the pytest process
is now single-threaded by construction (ADR-002 rule 1 applied to the
test runner, not only to `python -m wmj`), and a gate added one commit
earlier caught a defect in the fix pass that adopted it.

---

## Discovered during build — Phase 3 (input to the next design-review round)

**In plain words:** these were found while writing code, after Round 9
closed. They are *not* fixed in the spec documents (same reason as
Section A: a build chunk editing an already-reviewed spec to match its
own code is the goalpost-moving this project polices). Each is fixed in
code where it had to be, documented at the point of discovery, and
collected here for the next design-review round to ratify or challenge.

| # | Document | What the spec says | What the build found | Where recorded |
|---|---|---|---|---|
| A10 | `specs/models.md` §8 ("Model training") | "**Gradient check:** one full-batch pass, checked against finite differences to **1e-6 relative**." The metric (how relative error is computed) and how near-zero gradients are handled are unstated. | Two distinct problems, both surfaced only by executing the check against the **real** ADR-M3 net (2 hidden × 64), which no toy net exposes. **(1) The naive relative-error metric misreports correct backprop.** `\|a − num\| / (\|a\| + \|num\|)` (the CS231n formula this check was first written with) blows up for a parameter whose true gradient is near zero: on `[5,64,64,4]` seed 15 one weight's gradient is `2.6e-8`, analytic and numeric agree to four significant figures (absolute difference `~1e-11`), yet the formula reports `1.76e-4` relative — a defect in the *measurement*, not the backprop (proven: the epsilon U-curve, and every other parameter agreeing). **(2) `1e-6` is too tight even with the metric fixed.** A *correct* hand-rolled central-difference check on a 3-weight-layer net floors at a few `1e-7` on float64 rounding + truncation alone — a 240-net sweep across both worlds' real I/O shapes (`[3,64,64,4]`, `[3,64,64,2]`, `[5,64,64,8]`, `[5,64,64,4]`, batch 32, normalised O(1) inputs, 60 seeds each) reads worst `3.6e-7` under the fixed metric. `1e-6` leaves only ~3× margin — inadequate for a gate that must never flake, especially on trained nets downstream (P3-C03/C04) whose gradients drive closer to zero. | `build/prompts/P3-C01.md`, `build/handovers/P3-C01.md`, `src/wmj/models/mlp.py` (`gradient_check` docstring, `GRADIENT_SCALE_FLOOR`), `tests/unit/models/test_mlp.py::test_gradient_check_holds_on_the_real_adr_m3_architecture` |

**What the build did (both changes are in code, flagged here for ratification):**

1. **Metric floor.** The relative-error denominator is floored at
   `GRADIENT_SCALE_FLOOR = 1e-3` times the network's largest gradient
   magnitude: a parameter below 0.1% of the peak gradient is judged by
   absolute agreement at the peak scale, not by its own near-zero
   magnitude. The floor is **scale-invariant** (multiply the loss by
   1000 and every reading is unchanged to float64 noise — executed), so
   it carries to P3-C03/C04's NLL and mean losses unchanged. Under the
   floored metric the 240-net worst falls from `1.76e-4` to `3.6e-7`.
2. **Tolerance `1e-6 → 1e-5`.** `1e-5` gives ~30× margin over the
   correct-backprop noise floor while still sitting four orders of
   magnitude below any real bug — the phantom-gate ×1.5 first-layer
   corruption reads `0.2` under the same metric. The check therefore
   catches every backprop error it exists to catch and no longer trips
   on float64 finite-difference noise.

**The decision this asks of design review** (stated openly, because the
floor value is a free parameter and its sensitivity must not be hidden):
`GRADIENT_SCALE_FLOOR = 1e-3` passes `1e-6` on some nets but only `1e-5`
robustly across all 240; a laxer floor (`1e-4`) reads worst `1.6e-6` and
would itself need the `1e-5` tolerance. The build chose the pair
(`1e-3` floor, `1e-5` tolerance) for a never-flake gate with ~30×
margin. Round 10 should ratify **both** the metric floor and the
tolerance, or prefer an alternative (e.g. a numpy-`allclose`-style
combined absolute+relative criterion). Until then the spec text stands
at `1e-6` and the code carries the correction, exactly as A7/A8 did
between their discovery and Round 9.

The floor's **disclosed tradeoff** (flagged by the P3-C01 independent
review, and stated in the `gradient_check` docstring): holding a
sub-0.1%-of-peak parameter to absolute agreement gives up sensitivity to
a backprop bug *localised to such a near-dead unit* — a 5× error on a
`1e-9` gradient reads `~4e-6` and passes `1e-5`. This is judged
acceptable (such a parameter is negligible to the optimisation step, and
a structural formula bug corrupts the peak parameters too and is caught
there), but it is a genuine blind spot the `allclose`-style alternative
would not have, and Round 10 owns that choice. Separately, the same
review hardened the check against a **silent NaN**: a non-finite analytic
gradient, or a non-finite finite-difference loss, now raises
`GradientCheckError` explicitly rather than being dropped by a bare
`max()` (Python's `max()` discards a NaN that is not its first argument) —
regression-tested (`test_gradient_check_raises_on_a_nan_analytic_gradient`,
`..._when_the_finite_difference_loss_is_non_finite`).

---

### A11 — the registry's auto-discovery contradicts the models import-allowlist (both in cross-cutting ADR-003)

**What the spec says.** ADR-003 pins the registry's auto-discovery
mechanism (cross-cutting.md, discovery bullet): "`registry.all_models()`
calls `importlib.invalidate_caches()` and then
`pkgutil.iter_modules(wmj.models.__path__)` … importing each discovered
submodule via `importlib.import_module`." The **same** ADR-003 pins the
models import-allowlist (item 9, TC-NF6-09): "`wmj/models/*`'s only
sanctioned outward imports are, completely: numpy, math, dataclasses,
typing, `__future__`, `wmj.errors`, `hashlib`, `wmj.models.base`,
`wmj.models.registry` — nothing else, in any direction," enforced by the
gate's `MODELS_ALLOWLIST`.

**What the build found.** The two clauses contradict. `registry.py` lives
under `wmj/models/`, so the import gate scans it; yet the discovery clause
requires it to import `importlib` and `pkgutil`, neither of which is in
the allowlist. Building discovery as specified would trip the TC-NF6
models gate (executed: the gate flags any import outside the allowlist).
Nine design-review rounds did not catch it because the registry had not
been built — P3-C02 is the first chunk that needs it. This is the same
class as A4 (the allowlist text falsified by a legitimately-required
import — there, `wmj.errors`/`hashlib`; here, `importlib`/`pkgutil`).

**What the build did.** Split the registry across chunks along the seam
the wiring matrix already draws: the discovery half is consumed by
`harness.trials` and tested by TC-MU9-01, both at **P6-C01**. P3-C02
builds only the registration substrate (`register`, `all_models` in
sorted-name order, `DuplicateModelError`), which imports only `typing` +
`wmj.errors` and stays inside the allowlist — gate untouched. Nothing
enumerates the roster before P6-C01, so no behaviour reachable today
depends on discovery. `all_models()` returns the models registered so far
(a model registers when its module is imported); its docstring says so
plainly and does not claim to discover.

**The decision this asks of design review / P6-C01.** When discovery is
built at P6-C01, `registry.py` must import `importlib`/`pkgutil`, which
needs a gate change. The recommended form is a **narrow, registry-scoped
carve-out** — only `wmj/models/registry.py` may import `importlib` and
`pkgutil`; every other model file (the contestants and fixtures, which
are the files that could reach sideways to game the judge) stays on the
strict allowlist — with a phantom-gate test proving a non-registry model
file importing `importlib` still fails. The alternative (widening
`MODELS_ALLOWLIST` package-wide) is weaker and not recommended. Either
way it touches a load-bearing security gate, so P6-C01 should make the
change explicitly and a design-review round should ratify it; the spec
text (ADR-003's "nothing else" list) should then be corrected to name the
registry's two discovery imports as the sole exception. Recorded now so
the decision is not made silently inside a build chunk.

*Where recorded:* `build/prompts/P3-C02.md`, `build/handovers/P3-C02.md`,
`src/wmj/models/registry.py` (module docstring).

---

### A12 — two pre-registration values the spec left open, pinned at P3-C07

**What the spec says.** (1) models §4 pins `training_trajectories: 2000`
but records the epoch count only as `epochs: <pinned>` — no value. (2)
judge ADR-J4 pins the sharpness-hedge threshold as "a fixed value … set
per world from the world's own scale vector," but not the *formula*.

**What the build did (both are genuine pre-registration modelling choices,
fixed in advance — which is what pre-registration is, not a defect).**
1. **`epochs: 100`** — a round figure, no early stopping. Pinned in
   `prereg/recipe.md`.
2. **`sharpness_hedge_threshold = scale`** (per dimension) — a 90% interval
   as wide as the state's own characteristic magnitude has said nothing, so
   anything wider is hedging. Computed per world by `derive_thresholds.py`,
   committed in `prereg/thresholds.json`.

**The real tension this asks design review to weigh (the one worth naming).**
The implementation guide orders P3-C07 **before** P3-C03/C04/C06 because
those chunks read the epoch count and trajectory count from the recipe. But
the *right* epoch count (and the training-trajectory horizon, itself
unpinned) depends on what those later chunks measure — convergence, and
runtime against the NF-2 600 s budget. So these counts are pinned before
their feasibility is observable: a genuine ordering chicken-and-egg. Two
honest resolutions: (a) a quick feasibility spike on real training before
the recipe is frozen; or (b) accept an open recipe revision before any
judged run if `100` proves wrong — which is the spec's own sanctioned
remedy ("revise the recipe openly and re-run, never nudge a trained
model"), **but** note that revising `recipe.md` after its first commit will
make `check_prereg`'s content-hash (TC-MU6-04) fail at P6-C03 against the
original first-add blob, so an open revision is not free: the
pre-registration's "commit-of-record" has to be re-established and the
revision's own honesty rests on it predating the judged run (which, since
judging is P6-C03, it still does). P3-C03/C06 should report measured
convergence + runtime at `epochs: 100` and, if a change is needed, make it
openly there — before P6-C03 — not silently. Design review should also
ratify the `sharpness_hedge_threshold = scale` formula.

*Where recorded:* `build/prompts/P3-C07.md`, `build/handovers/P3-C07.md`,
`prereg/recipe.md` (the `epochs` note), `src/wmj/harness/derive_thresholds.py`
(`sharpness_hedge_threshold` docstring).

---

### A13 — a new disclosed residual for `check_prereg`: entry substance is not verifiable

**What the build found (P3-C07 independent review).** `check_prereg`'s
per-model entry check (TC-MU6-03) confirms the model's *name* appears as a
token in the committed, pre-dated recipe and prediction. It cannot verify
that the surrounding text is a *genuine* recipe/prediction for that model:
a hollow incidental mention ("possible future model: newmodel") in both
files passes. Verifying substance would require semantic understanding of
prose, which is not mechanizable.

**Disposition — disclose, do not "fix" (the project's own residual-risk
discipline).** This is the same family as models ADR-M5's three named
residual risks (git-history rewritability, non-publication, and — the
closest sibling — timestamp forgeability), all of which are "named, not
solved" because no technical control in a single-author, offline,
no-server-side-witness project closes them. A fake "substance" check would
give false assurance, which is worse than an honest disclosure. Recorded
in `src/wmj/harness/prereg.py`'s module docstring as disclosed residual #2.
**Design review should formally add it to ADR-M5's disclosed-residuals
list** so the spec and the code agree on what pre-registration does and
does not guarantee.

**Also confirmed (not a new finding): ADR-M5 residual #3 is now real in
code.** The same review noted the ordering check reads a locally-forgeable
committer timestamp — exactly ADR-M5's already-disclosed residual #3. The
code correctly implements the specified timestamp check; the forgeability
is the accepted, spec-disclosed limitation (the spec even *removed* the
GitHub-API push-time mitigation for introducing a network dependency). No
action beyond noting it in prereg.py's disclosed residual #1.

*Where recorded:* `build/handovers/P3-C07.md`, `src/wmj/harness/prereg.py`
(module docstring, "Disclosed residuals").

---

## Horizon scan (2026-09-19) — external research, for positioning not build

**In plain words:** a scan of public research on world-model evaluation, to
see if anything should change the build. **Conclusion: nothing changes now.**
We are mid-Phase-3, and adding a check or metric after reading a paper is the
exact goalpost-moving MU-6/JU-11 police — the same reason B1 (action-blind)
went through the front door (requirements → test-cases → design review →
build) rather than a mid-build patch. Everything below is either evidence for
the essay's thesis (taxonomy/positioning) or a **future-version candidate**
for a later design review. Recorded in the same spirit as the Atlas/Utopia
taxonomy notes.

**Verification honesty:** this environment's egress proxy blocks `arxiv.org`
and `huggingface.co`, so the arXiv items below are **surfaced by web search
only, not verified against the primary source** — confirm each (title,
authors, claims, that the ID resolves) before citing it in any published
artefact. The two GitHub/vendor items were fetched and are verified.

### Verified (primary source fetched)

| Source | What it is | Bearing on this project |
|---|---|---|
| **`github.com/megazron/trusthorizon-worldmodel`** (MIT, NumPy-only) — verified via README | A near-twin: a harness that decides "whether a learned world model's rollout can be trusted, and for how many steps" — trust horizon vs a task tolerance, linear-vs-exponential drift classification, calibration of uncertainty bands, divergence onset, physics-plausibility, toy 1-D worlds, three example models (well-calibrated / biased-drift / unstable). | **The strongest thesis exhibit found — "measurement without institution."** Its own README confirms it does **not** report sharpness alongside calibration, does **not** pre-register thresholds, and has **no independent-verdict mechanism**. It is the measurement fragment built without the governance discipline — precisely the essay's claim. Sharpens differentiation; belongs in the essay's scope statement. Nothing to borrow into the build. |
| **Jev / TypeSafe AI** (typesafe.ai; covered by Arize, LangChain, DataCamp, litellm docs) — verified via multiple vendor/independent pages | A "System One" model returning **typed structured decisions + probabilities** instead of generated text ("can't hallucinate"; ~40–400× cheaper than an LLM on classification); invoked with a state + questions. Not a world model. | Tangential to the build. Quiet validation of the design instinct: serious evaluation is moving toward structured, calibrated, **typed** outputs — which is what this project's pure-function `Verdict` already is (vs. a chatty LLM judge). A landscape note, not an input. |

### Search-surfaced, NOT primary-verified (arXiv blocked this session)

| Source (arXiv ID, unverified) | What search reports it says | Bearing |
|---|---|---|
| *A Definition and Roadmap for World Models* (2607.06401) | A 2026 paper attempting to **define** "world model" and chart evaluation. | Thesis evidence: the term is contested enough that defining it is itself a 2026 research contribution. Positioning only. |
| *How Should World Models Be Evaluated? A Decision-Making-Centric Position* (2606.15032) | Argues world-model eval is fragmented; proposes dimensions incl. counterfactual branches, policy-ranking agreement, optimization lift, exploitability, **uncertainty calibration**. | Thesis evidence (fragmentation) **and** a possible source of future eval dimensions (esp. policy-ranking agreement) — a **future-version** design-review candidate, not now. |
| *Conformal Orbit-Valid Trust Horizons for Equivariant World Models* (2606.24946); *Certified World Models* (2606.13092) | The field now uses the phrase **"trust horizon"** and applies **conformal prediction** to certify it with distribution-free finite-sample coverage (reported median certified-to-measured ratio ~0.67). | Both validation (shared framing/vocabulary — we are not alone) **and** a genuine methodological alternative to JU-11's fixed binomial bands: conformal calibration gives coverage guarantees our binomial-band approach does not. **Strongest future-version candidate.** Adopting it now would be goalpost-moving + scope creep; note for a future design review. |
| *RoboTrustBench* (2606.01600); *WorldPrediction* (2506.04363); DreamX-World, 4DWorldBench, WBench, WorldMark, WorldScore, VBench-2.0 | Video / 3-D-4-D / interactive world-model benchmarks (visual quality, controllability, physical plausibility). | Mostly the renderer/generator sense of "world model" this judge deliberately does not grade (cf. the Atlas note) — taxonomy evidence, not build input. |

**Net disposition:** no change to Phase 3 or any spec. One future-version
design-review candidate worth remembering — **conformal trust horizons** as a
possible complement/alternative to JU-11's binomial bands. Verify the arXiv
IDs before any of this reaches a published artefact.

### Addendum (2026-09-27) — abstracts read, twin's code read

**Papers — abstract level.** arXiv and every mirror (alphaXiv, Semantic
Scholar, OpenAlex, HuggingFace, Bytez) are still refused by this
environment's network policy. Abstracts below were read through the search
engine's arXiv index, so titles, authors and abstract claims are now
confirmed; **full text is not**. Nothing here changes the build.

| Paper | What its abstract says | Where it bears |
|---|---|---|
| MiraBench (2605.29360) | Action-conditioned reliability as a benchmark target: physics adherence, **action-following fidelity**, **optimism bias**. Findings: visual fidelity is a poor proxy for action fidelity; scale does not reliably fix action following; optimism bias is pervasive. | Second independent source (after What-If World) for **P3-C08 / TC-MU3-04**, the action-blind check. |
| *Overcoming Statistical Bias in Action-Controllable World Models* (2608.04653, Shi et al.) | Models can fit data "without making their dynamics meaningfully depend on the action… different actions may produce similar futures, while motion may persist even under zero action"; proposes Action Response Consistency. | Names P3-C08's exact failure mode. Its "motion persists under zero action" is a possible **second** action check — a future front-door candidate, not now. |
| *How Should World Models Be Evaluated for Embodied Decision-Making?* (2606.15032, Yu et al.) | "Metric diversity and a recurring problem of **claim/evidence mismatch**" — papers claim more than their evaluation can show; proposes a decision-centric protocol including uncertainty calibration. | The essay's thesis, stated independently. Thesis evidence. |
| *A Definition and Roadmap for World Models* (2607.06401) | "There is no consensus on what a world model fundamentally is, what it should predict, or how it should be built." | Quotable thesis evidence for the essay's scope statement. |
| *Conformal Orbit-Valid Trust Horizons* (2606.24946) and *Certified World Models* (2606.13092), both H. Wang | A computable trust-horizon certificate, calibrated by split-conformal, audited with an **exact-binomial** 95% bound (the same test JU-11 uses). Theorem B: under the finite-time Lyapunov spectrum, expanding directions give a **logarithmic** horizon and neutral directions accumulate error **linearly**. | Future-version candidate for JU-11 (conformal calibration). Theorem B's log-vs-linear picture is consistent with ADR-W3 and backlog A6 (pendulum chaotic, LV orbits neutral with linear phase drift) — supporting context for design review ratifying A6, not proof. Equivariance-specific, single author. |
| Seitzer et al., *On the Pitfalls of Heteroscedastic Uncertainty Estimation* (2203.09168, ICLR 2022) | Training a variance head with Gaussian NLL down-weights the squared error where predicted variance is high, so fit quality can suffer. | **Known risk for P3-C03 (Model A).** The recipe's Model A is exactly this setup. If it under-fits, MU-5's accuracy match can fail for reasons unrelated to calibration. The recipe is committed and must not be tuned; P3-C03 should measure and report fit honestly, and any change goes through an open recipe revision (A12). |

Snippet-level only (not a full abstract; lower confidence): *Do Robotic
World Models Really Follow Actions?* (2608.24885), *AD-WM* (2609.30264 —
factual accuracy vs counterfactual action comparison mismatch), JEPA
action-consistency (2608.12939), ActSWM (2607.26712). Renderer/video sense,
taxonomy only: RoboTrustBench (2606.01600), WorldExam, H2R-Bench,
DreamX-World, WorldScore, VBench-2.0, 4DWorldBench, WBench, WorldMark.

**The twin — code read in full** (`megazron/trusthorizon-worldmodel`,
HEAD `ed92eed`, 6 commits, all 16–17 Sep 2026, ~1,260 lines, MIT). Its
second commit reads "remove project-specific origin references" — it was
extracted from another project. It shares **no** identifiers, files or
distinctive terms with this repo (grep for wmj, CRPS, sharpness,
pre-registration, persistence, pendulum, SR 11-7: none). The "trust
horizon" wording also appears in independent June 2026 papers. No evidence
of derivation either way.

Where it lands on this project's own requirements:

| This project's rule | The twin |
|---|---|
| Strictly proper scoring rule (JU-4) + sharpness beside it (JU-5) | Coverage gap at ±1/2/3σ vs Gaussian targets — a calibration check, not a proper score; no sharpness. |
| Thresholds fixed before judging (JU-11, MU-6) | Tolerance is a CLI flag / default argument (`tol=0.05`) chosen at run time. |
| Separate "model is wrong" from "world is unpredictable" | One non-chaotic 1-D world; its "divergence onset" is model-vs-truth, not the world's own divergence floor. |
| Truth and model share one integrator/step, enforced by test (WD-3) | `check_aligned` checks horizon, start state and actions — not the timestep. |
| Trials and statistics (N=200, binomial bands) | Trust horizon is a first-crossing on one rollout per scenario, then a median; RMSE mixes state units with no scale normalisation. |
| Baselines and skill (MU-2) | None. |
| Fixtures labelled as fixtures (MU-4, RP-8) | `models.py` says plainly the models are injected-error mocks, but the README chart caption calls them "three learned models". |
| Action lever graded (state + action → next state) | Yes, and it refuses to compare rollouts driven by different actions. No action-response check. |

One idea worth remembering: its **physics-plausibility checks on the
model's rollout** (no NaN, passive energy must not rise). This project
checks the *world's* conserved quantity (the drift bound) but not whether
a *model's* predictions break it. Both worlds have a conserved quantity, so
"model violates the invariant" is a natural future check — front door
only, not now.

---

### A14 — the pre-registered training recipe is ~140× over the runtime budget (measured, 2026-09-27)

**What the spec says.** models §4: `training_trajectories: 2000` per world,
"of full horizon", "well inside the NF-2 budget". judge ADR-J6: the whole
run completes in under 600 s, with training "two small MLPs … budgeted at
≤ 6 minutes combined". `prereg/recipe.md`: `epochs: 100`, `batch_size: 32`.

**What the build measured (before any model was trained or judged).** One
world transition ≈ 26–30 µs; one Adam step on the real ADR-M3 net at batch
32 ≈ 230–250 µs (this machine, single-threaded). Full-horizon training sets
are 2,000 × 700 = 1.4 M examples (LV) and 2,000 × 5,000 = 10 M (pendulum).
At 100 epochs, batch 32, and **six** networks per world (direct + five
ensemble members — ADR-J6's "two small MLPs" undercounts), training costs
≈ 1.8 h (LV) + 11.9 h (pendulum) ≈ **13.7 h**, against a 6-minute training
allowance. Generating the pendulum data one trajectory at a time adds
≈ 263 s. "Well inside the NF-2 budget" is falsified by execution.

**Why it matters now.** P3-C06 reads these counts from the recipe; P3-C03/04
train with them. No faithful build of P3-C06 is possible until the numbers
are chosen. Any fix changes `prereg/recipe.md`, which runs into the
freeze-point contradiction (REMEMBER.md D2). No results exist yet, so a
revision is legitimate — through design review and an open, dated recipe
revision.

**Options for design review:** (a) keep the numbers, train once offline and
cache weights, and restate NF-2 to exclude training; (b) keep 2,000
training starts but use short training segments (the models are one-step
predictors — a full 5,000-step pendulum trajectory adds correlated examples,
not new information) and set epochs from a measured budget; (c) a larger
batch and vectorised data generation to cut cost per example. (b) + (c)
together is the recommendation. ADR-J6's "× 7 models" and "two small MLPs"
also need correcting (roster is 8; networks trained are 12).

### A15 — the form of the action sequences is not specified

**What the spec says.** models §4: training uses "seeded trained-range
action sequences"; judge ADR-J4: each evaluation trial has "its own seeded
action sequence". Nowhere says how an action sequence is drawn.

**Why it is a design decision, not a detail.** A fresh random push every
step (i.i.d.) at the pendulum's 0.002 s step averages out to noise, so a
model could ignore the action and lose almost nothing — which would make the
action lever, and P3-C08's action-blind check, close to meaningless. A push
held for a stretch of world time (piecewise-constant, resampled every k
steps from the training action interval) has a visible effect. The same
generator should serve training and evaluation so train and test actions
are alike. **Recommendation:** piecewise-constant, resampled from the
training interval every fixed span of world time, pinned per world in the
recipe; ratify at design review.

**A15 correction and measurement (same day).** The first version of A15
guessed that a fresh random push every step would "average out to noise".
Measured on 20 random training-region starts per world, that guess was
**wrong** — the truth is the opposite. Each action is an impulse applied
at every step (worlds ADR-W2), and at the declared training magnitude
(±0.5 prey units; ±0.5 rad/s on the first joint) a kick every step
overwhelms the worlds:

| Style | LV (10 s) | Pendulum (5 s) |
|---|---|---|
| Kick every step (i.i.d.) | 16/20 runs crash through the prey floor | state driven ~13× the world's scale |
| Kick every step, held 0.2 s | 20/20 crash | ~118× scale |
| Occasional kick (~1 per second of world time) | 0 crash; ~0.19× scale effect by 10 s | 0 crash; ~0.16× scale by 5 s |

Only occasional discrete kicks are safe and meaningful — and that is what
worlds ADR-W2 already intends ("a discrete intervention: 'remove rabbits
now', 'kick the pivot now'"); the spec just never said how often. The
recommendation is therefore **sparse discrete kicks** at a pinned rate,
drawn from the training action interval, one generator for training and
evaluation. Consequence to design for: kicks are rare, so the training
sample must deliberately include enough kick transitions for the models to
learn the lever. Also found: `lv.transition` given a batch of states
silently returns a wrong-shaped array instead of refusing (a fail-loud gap;
it is only ever called one state at a time today).

---

## Disposition (Round 10, 2026-09-28) — the recipe revision, pinned

**In plain words:** Round 10 (`design-review/design-review-010.html`) found
twenty holes in the plan for training the two practice models. The owner
decided every one on 2026-09-28: fix nineteen, defer one. This section is
the single authoritative statement of *what was decided*, with every
number, name and formula pinned, so that the spec edits below, the one
open revision of `prereg/recipe.md`, and the independent fix-check all
read from one place. Where a spec says "per design-review-010", this is
what it means. Every measured figure here was run on 2026-09-28 in this
environment (single-threaded; not the 4-core reference laptop).

**Owner decisions:** NF-2 keeps "whole run in minutes" and states its
purpose (re-runnability), 600 s a revisable measured target, evaluation
batched; kicks made smaller/rarer so nothing crashes (no redraw
filtering); the prediction kept, its reasoning rewritten; all other
recommendations accepted. 19 fix, 1 defer (R10-F19), 0 dismiss.

### R10-P1 — NF-2 (F01 context) — requirements v1.4
NF-2 now names its purpose: anyone can re-run the whole judge on a laptop
and check the verdict. The number lives in judge ADR-J6 as a revisable
target backed by measurement.

### R10-P2 — Batched evaluation (F01) — models ADR-M1, judge ADR-J6, cross-cutting ADR-004
- The `Model` protocol gains `stateless: bool` (True iff `predict` depends
  only on `(state, action)` — no rollout-local memory) and, for stateless
  models, `predict_batch(states: float64[n,d], actions: float64[n,a]) ->
  (means float64[n,d], spreads float64[n,d])`. **Row `i` must be
  bit-identical to `predict(states[i], actions[i])`** (new TC-MU1-04, every
  registered stateless model, batch sizes {1, 2, 7, 64, 200}).
- Stateless: `persistence`, `direct`, `ensemble`, all four fixtures.
  Stateful: `linear` (keeps the previous state) — rolled out per trial with
  `reset()` as before. The harness rolls all N trials of a region forward
  together, one `predict_batch` per step, for stateless models.
- **Why the prediction path needs its own forward (measured):** NumPy's
  BLAS matrix multiply is *not* batch-size invariant on this platform —
  odd batch sizes differ from one-at-a-time in the last bit (~2e-16;
  even sizes matched). `np.einsum('bi,io->bo', A, W, optimize=False)` was
  row-invariant at every size tested and ~1.7× slower than BLAS. So the
  MLP gains a prediction forward (`forward_invariant`: per-layer einsum +
  bias, tanh hidden, linear output) used by every `predict` and
  `predict_batch`; training keeps the BLAS `forward`. TC-MU1-04 is the
  guard — the invariance is tested, not assumed.

### R10-P3 — Runtime envelope (F01, F02, F20) — judge ADR-J6
Measured components (this environment): training 12 networks at M = 50,000,
batch 256, 100 epochs ≈ 196 s (LV ≈ 13.8 s, pendulum ≈ 18.9 s per network);
batched evaluation ≈ 1–1.5 min (3 regions × 200 trials × (700 + 5000) steps,
~10 network forwards per step via `forward_invariant`, plus `linear`'s
per-trial loop); batched true-world rollouts ≈ 4 s; gradient checks ≈ 11 s (12 networks).
Whole run ≈ 5–6 min here. Unbatched it would be ≈ 12–14 min (≈ 34M one-at-a-time network calls ≈ 6–8 min, plus unbatched truth and benchmark rollouts — corrected by the fix-check; the first figure, 10–11 min, reused the proposal's two-region count). **These
evaluation and whole-run figures are estimates built from measured
per-call costs, not an end-to-end measurement** (the gradient checks are ≈ 11 s for 12 networks — corrected by fix-check pass 2) — the pipeline does not
exist yet; TC-NF2-01 is the first end-to-end measurement (P6-C02). The target
stays 600 s **on the reference 4-core laptop** (TC-NF2-01 measures it there;
this environment is not that machine). Revisable; any revision is recorded
with a measurement.

### R10-P4 — Gradient check (F02, A10 ratified) — models ADR-M3 / §8
Runs once per training run on a fixed **64-pair** batch (`gradcheck_pairs:
64`), the first 64 of a permutation of the M training pairs drawn with
`seeds.rng_for(world, "training", "gradcheck-batch")`. It validates
**backprop**, not the loss: `direct`'s net is checked under the plain
Gaussian NLL, each ensemble member under the MSE loss. **A10 ratified:**
relative-error denominator floored at `GRADIENT_SCALE_FLOOR = 1e-3` × the
largest gradient magnitude; tolerance **1e-5** (spec's 1e-6 superseded); the
near-dead-unit blind spot is disclosed. Measured: ≈ 0.8–0.9 s per network at 64 pairs (≈ 11 s for all 12) vs
≈ 400–700 s at 50,000 — the "full-batch" wording is retired.

### R10-P5 — Training data (F03, F04, F08, F10, F14) — models ADR-M1 `TrainingData`, cross-cutting ADR-002
Built **once per world by the harness** (P3-C06) and handed identically to
every factory (ensemble members, fixtures rebuilding `direct` — TC-MU4-02).
- 2,000 full-horizon trajectories from training-region starts
  (`"train-starts"`), actions from the kick generator (R10-P6), trajectory
  `i` drawing kicks from `seeds.rng_for(world, "training", "train-kicks",
  str(i))`, generated with the batched world step (R10-P7).
- A **pair** is `(state_t, action_t, state_{t+1})`; a **kick pair** has
  `action_t ≠ 0`.
- **Kick pairs:** a fixed count **`kick_pairs: 12500`**, the first 12,500
  of a permutation of all kick-pair indices drawn with
  `seeds.rng_for(world, "training", "subsample-kick")`. If fewer than 12,500
  kick pairs exist, refuse loudly (`TrainingDataError`) — never shrink the
  count silently. (Expected available: LV ≈ 14,000, pendulum ≈ 20,000.)
- **Non-kick pairs:** `subsample_pairs − kick_pairs` = 37,500, the first of
  a permutation drawn with `"subsample-nonkick"`. Training set = kick pairs
  then non-kick pairs, each in permutation order (epochs shuffle it anyway).
- **Held-out pairs:** 10,000 (`heldout_pairs: 10000`) from the pairs *not*
  selected, first of a permutation drawn with `"heldout"` — a natural mix.
  Used only by the sufficiency check and the kick/non-kick report; never
  for early stopping or tuning.
- `TrainingData` gains: `train_pairs` (state[M,d], action[M,a],
  next[M,d], is_kick[M]), `heldout_pairs` (same shape, 10,000),
  `gradcheck_index` int[64]; the raw `states`/`actions` trajectories stay
  (the baselines fit from them).
- **Disclosed (F10):** training pairs are 25% kicks; evaluation steps are
  ~1% (LV) / ~0.2% (pendulum) kicks. Identical for both unrigged models.
  P3-C03/C04 report each model's held-out one-step error split by
  kick/non-kick pairs.

### R10-P6 — Kicks (F06, F07, F09) — worlds ADR-W2/W3/W4, §4, §7
- **One generator,** `wmj.worlds.actions.kick_sequence(rng, horizon,
  p_step, band, umax)` (pure; the harness passes a seeded `Generator`).
  Draw: `r = rng.random((horizon, 3))`; a kick at step t iff `r[t,0] <
  p_step`; `band="in"`: `u = umax·(2·r[t,1] − 1)`; `band="out"`: `u =
  s·umax·(2 − r[t,1])`, `s = +1` if `r[t,2] < 0.5` else `−1` (so
  `|u| ∈ (umax, 2·umax]`); non-kick steps `u = 0.0`. Returns
  `float64[horizon, 1]`. Draws are unconditional (three per step) so the
  stream is layout-stable.
- `p_step = kick_rate_per_s × dt`: **LV 0.5 /s × 0.02 = 0.01; pendulum
  1.0 /s × 0.002 = 0.002.**
- **LV action intervals shrink (owner: smaller/rarer kicks, measured):**
  trained `[−0.1, 0.1]` (was `[−0.5, 0.5]`), out-of-range `|u| ∈ (0.1, 0.2]`
  (was `(0.5, 1.0]`); declared full range `ACTION_RANGE` stays `(−1, 1)`.
  Pendulum unchanged: trained `[−1, 1]`, out-of-range `(1, 2]`.
  Measured over the full 700-step horizon, 2,000 runs each: LV
  training/in-range, LV out-high-amplitude/in-range, LV training/out-of-range
  — **0 floor crashes in all three** at 0.1 max, 0.5 /s (the proposal's 0.5
  max at 1 /s crashed 7, 477 and 337 respectively). The cost: the LV lever is
  smaller — mean horizon effect 0.12 state units (training region) vs 0.93.
- **New action-axis out-region per world, `"out-large-action"`:** state box
  = the training box, action band = the out-of-range band, `axis="action"`.
  This is what makes WD-5/TC-WD5-02's action axis producible (no world
  declared one before). Each world now has 3 regions.
- **Evaluation trials:** 200 per region; trial `i` of region `r` draws kicks
  from `seeds.rng_for(world, r, "eval-kicks", str(i))` with that region's
  band (`"in"` for training and state-axis regions, `"out"` for
  `out-large-action`).
- **Benchmarks (F09):** 64 starts per region; start `i` draws kicks from
  `seeds.rng_for(world, r, "benchmark-kicks", str(i))` with the region's
  band, applied **identically to the trajectory and its perturbed twin** —
  so the reference line is the world's own drift under the same kind of
  kicks. The TC-WD3-03 conserved-quantity drift check stays **null-action**
  (the quantity is only conserved without kicks). Measured with kicks: LV
  final/initial ratio 0.92 (gate 0.1–10), pendulum inverted/training at
  half-horizon 3,466× (gate ≥ 5×) — both sanity gates still hold.
- **§7 unchanged:** any floor breach aborts the run loudly. Because every
  kick sequence is seeded, the real job either always passes or always fails
  at build time; new **TC-WD2-02** runs the pinned generator at full scale
  in every region and asserts no clamp.

### R10-P7 — Batched world step (F11) — worlds ADR-W1, §4.3
One batch-aware `_deriv` per world (indexes `S[..., i]`, uses `np.sin`/
`np.cos`), used by both `transition` (1-D) and new
`transition_batch(states[n,d], actions[n,a])`; both call the **same
`rk4_step` function object** (TC-WD3-01's identity check is unchanged).
`transition` refuses non-1-D input (`WorldInputShapeError`) — closing the
silent wrong-shape bug. New **TC-WD3-04**: `np.array_equal` of every row of
`transition_batch` against `transition`, n ∈ {1, 2, 7, 64, 200}, both
worlds, including kicked actions. Measured: bit-identical here; `np.sin`/
`np.cos` equalled `math.sin`/`math.cos` on 2,000,000 values (so TC-WD1-01's
pinned reference values should be unaffected — the test re-confirms).

### R10-P8 — Model A's loss: β-NLL (F12) — models ADR-M3
β = 0.5 (`beta_nll: 0.5`). Per dimension, per example, with `r = y − μ`,
`s = log σ` and weight `w = σ^(2β)` **computed from the current forward
pass and treated as a constant** (stop-gradient):
`L = w · [0.5·log(2π) + s + r²/(2σ²)]`, summed over dimensions, averaged
over the batch. Gradients handed to backprop (`d_output`):
`∂L/∂μ = −w·r/σ²`, `∂L/∂s = w·(1 − r²/σ²)`, each divided by the batch
size. New **TC-MU5-04**: the `d_output` closure matches central finite
differences taken over the network *outputs* with `w` held fixed. The
backprop gradient check (R10-P4) uses plain NLL, because finite differences
of β-NLL through the weights would also differentiate `w`.

### R10-P9 — The prediction's reasoning (F13) — `prereg/prediction.md`
Prediction kept (ensemble better calibrated, longer trust horizon); its
"why" rewritten to not rely on plain NLL's overconfidence: a single
network's self-predicted error bar learns the noise it saw in training and
has no signal for its own ignorance away from the data, while disagreement
among independently initialised members grows where data is thin — most
visibly out of region and at longer horizons, where errors compound.
Changed before any training, so it is still a prediction.

### R10-P10 — Is M enough? (F14) — models ADR-M3, recipe
Outcome-independent, pre-registered, checked once at build time (P3-C03
for `direct`, P3-C04 for `ensemble`), before the freeze, and never against
the MU-5 margin. Train at M = 50,000 and at 2M = 100,000 (the 2M set = the
same 12,500 kick pairs plus the first 87,500 non-kick pairs of the same
permutation; everything else identical). Held-out error = mean over
held-out pairs of mean over dimensions of `((mean − y)/scale)²`. **M is
sufficient iff `err(M) ≤ 1.10 × err(2M)`** (`sufficiency_tolerance: 0.10`)
for **both** models. If either fails, `subsample_pairs` becomes **100,000**
(`subsample_pairs_fallback: 100000`, the only pre-registered fallback), for
both models, recorded in the recipe's revision log; no further iteration.
Runtime at 100,000: ≈ 8.5 min here — still inside the target.

### R10-P11 — The freeze (F15–F18) — models ADR-M5, TC-MU6-*
- `prereg/FREEZE` is a short human-readable declaration (date, statement);
  it contains no commit id.
- **The freeze commit is the commit that added `prereg/FREEZE`** — resolved
  from git history, never chosen. `check_prereg` refuses if `prereg/FREEZE`
  has ever been added more than once or ever deleted
  (`git log --diff-filter=A --format=%H -- prereg/FREEZE` must print exactly
  one line and `git log --diff-filter=D --format=%H -- prereg/FREEZE` none) — **one freeze, ever** — or if it is absent ("not frozen
  yet").
- Every certified file (`recipe.md`, `prediction.md`, `thresholds.json`,
  `FREEZE`) must equal its blob **at the freeze commit** and be clean in the
  working tree; the freeze commit's timestamp must precede the run.
- `check_prereg` returns the **freeze commit SHA**, recorded as
  `meta.prereg_commit` (P6-C01). The freeze mechanism (P3-C10) is built
  **before** P6-C01.
- The git tag `prereg-freeze` is an optional human label; `check_prereg`
  never reads it.
- Before the freeze, `recipe.md`/`prediction.md` may be revised openly (each
  revision dated in the recipe's revision log); their earlier versions stay
  in history.
- **Procedural rule + disclosed residual (F16):** no evaluation-trial metric
  of either unrigged model may be computed before the freeze. That cannot be
  enforced mechanically (an unrecorded informal run leaves no trace — the
  same family as ADR-M5's non-publication residual); it is disclosed, not
  claimed. The build-time sufficiency check (R10-P10) uses held-out
  *training-region* pairs only, never evaluation trials or the margin.
- Tests: TC-MU6-01 and TC-MU6-04 rewritten to the freeze commit; new
  TC-MU6-06 (second add or a delete refused), TC-MU6-07 (the returned SHA is
  the freeze commit and reaches `meta.prereg_commit`), TC-MU6-08 (no FREEZE
  → refused), TC-MU6-09 (the recipe's kick/interval keys equal the world
  modules' constants — the frozen recipe pins them and the code cannot drift
  silently).

### R10-P12 — Recipe keys (F05) — `prereg/recipe.md`
```
training_trajectories: 2000
epochs: 100
batch_size: 256
subsample_pairs: 50000
subsample_pairs_fallback: 100000
kick_pairs: 12500
heldout_pairs: 10000
gradcheck_pairs: 64
sufficiency_tolerance: 0.10
beta_nll: 0.5
matching_margin: 0.05
ensemble_members: 5
lv_kick_rate_per_s: 0.5
lv_action_max: 0.1
pendulum_kick_rate_per_s: 1.0
pendulum_action_max: 1.0
```
`p_step = kick_rate_per_s × dt` (stated beside the keys). `batch_size`
moves 32 → 256 (measured 2.5× cheaper per example); models ADR-M3's "batch
size 32" is superseded.

### R10-P13 — Seed purpose keys (F04) — cross-cutting ADR-002 rule 2
New purposes, all distinct from `"train-starts"`/`"eval-starts"`/
`"benchmark-starts"`: world-scoped `("training", "train-kicks", i)`,
`("training", "subsample-kick")`, `("training", "subsample-nonkick")`,
`("training", "heldout")`, `("training", "gradcheck-batch")`;
region-scoped `(region, "eval-kicks", i)`, `(region, "benchmark-kicks", i)`.
New **TC-NF1-10**: all are pairwise distinct and none collides with an
existing purpose.

### R10-P14 — Chunks (wiring) — implementation guide v2.0
- **New P3-C09 · Batched world step + kick generator + action-axis region +
  kicked benchmark.** Needs P2-C01..C04. Enables P3-C06. Updates `lv.py`,
  `pendulum.py`, `regions.py` as needed, `benchmarks.py`; adds
  `wmj/worlds/actions.py`. Tests: TC-WD2-02, TC-WD3-04, TC-WD5-02 (action
  axis now producible), TC-WD4-01/02 (re-run with kicks), TC-WD1-01
  (re-confirmed after the `_deriv` rewrite).
- **New P3-C10 · The freeze mechanism.** `check_prereg` rewrite per R10-P11.
  Needs P3-C07. Enables P6-C01 and P6-C03. Tests: TC-MU6-01, -04, -06, -07
  (return value half), -08, -09.
- **P3-C01 amendment (inside P3-C03):** `forward_invariant`.
- P3-C06: R10-P5. P3-C03: β-NLL, gradient check, sufficiency, kick report,
  `predict_batch`. P3-C04: batch 256, sufficiency, kick report,
  `predict_batch`. P3-C05/C08: `predict_batch` on fixtures. P3-C02:
  `persistence.predict_batch`, `stateless` flags on both baselines.
- **Wiring gaps closed:** TC-MU6-05(b) → **P4-C02**; recording the freeze SHA
  in `meta.prereg_commit` → **P6-C01** (TC-MU6-07 metadata half); the
  Round-9 climatology/drift note → P4-C05's text; batched rollouts → P6-C01.
- Roster, chunk total: 8 contestants; 31 chunks.

### R10-P15 — Ratifications (R10-6)
- **A10** ratified (R10-P4).
- **A12** ratified: `epochs: 100`; `sharpness_hedge_threshold = scale` per
  world (not per region).
- **A13** ratified: ADR-M5 gains the fourth disclosed residual — entry
  substance is not verifiable (a hollow mention of a model's name passes).
- **B1** text (MU-3's fourth fixture, TC-MU3-04, P3-C08) reviewed in this
  round with no finding against it.

### Deferred
- **R10-F19** (hashing cached weights): only needed if the judge ever ships
  pre-trained weights instead of training from scratch. The owner chose
  from-scratch runs, so it is moot; recorded in REMEMBER.md §6.

### A16 — found while applying Round 10: the climatology reference is still null-action (open, for the next review)

**In plain words:** after the model's forecast stops being trustworthy, the
judge compares it with "what the world usually looks like" — the
climatology. That reference comes from one long *unkicked* run. The test
runs now carry kicks, which nudge a trajectory between the reference's
bins. With kicks this small and rare the effect should be modest, but
nobody has measured it.

**What the spec says.** Worlds §5: the conditioned climatology is built from
"one continuous 200,000-step null-action reference trajectory per world",
binned by the conserved quantity into 16 equal-population bins; judge
ADR-J5/JU-6 grade post-switch predictions against it.

**What changed.** Round 10 put seeded kicks into every evaluation trial
(worlds ADR-W2) and into the divergence benchmark (ADR-W3), but did not
touch the climatology — no panel raised it, and it was noticed only while
writing the worlds edits. Recorded here rather than silently decided
(owner decision D15 in `REMEMBER.md`).

**Proposal.** Measure at P4-C05 how far kicked trials move across bins after
the switch step, and disclose the figure; if it matters, route a design
change (e.g. a kicked reference trajectory) through the next review.

### A17 — found building P3-C09: three small additions the specs do not yet name (for the next review)

**In plain words:** building the batched worlds and the kick generator
needed three things the specs don't mention by name. They are small and
follow the pinned decisions, but a later builder reading only the specs
would not know about them.

1. **The World interface gained `kick_rate_per_s`** (worlds §4.3 lists
   `transition_batch` but not this). Each world declares its own kick
   rate (LV 0.5, pendulum 1.0 per second), and the harness reads it to
   compute `p_step = kick_rate_per_s × dt`. Every future world must
   declare it.
2. **Two helper modules:** `wmj/worlds/regionspec.py`
   (`validate_out_regions`, the one region check both worlds call — it
   now also ties each region's declared action box to the kicks its
   trials really get: the trained interval for state-axis regions,
   exactly twice it for action-axis regions, and the training box as the
   state box of an action-only region) and `wmj/harness/kicks.py`
   (`seeded_kick_sequences`, the one place a seeded kick sequence is
   drawn for a world, region and purpose). Neither is in the
   implementation guide's wiring matrix; the next guide revision should
   list them (consumers: both worlds; `harness.benchmarks`,
   `harness.preview`, P3-C06's training data, P6-C01's trials).
3. **An `out-large-action` trial could, in principle, carry no kick.**
   Its kicks come only from the out band, so a trial with zero kicks
   would be labelled fully in-region (`axis` null) despite its region
   name. At the pinned rates this is rare (LV ≈ 0.09% of trials, the
   pendulum far less), and with the pinned seed it does not happen —
   `tests/gates/test_kick_safety_full_scale.py` now asserts every such
   trial is kicked at least once, so a seed that broke it would fail
   loudly. The next review should decide whether to guarantee it by
   construction (e.g. force at least one kick per action-axis trial).
   *Settled by design-review-011 (A49 item 3, 2026-12-26): guaranteed by construction — every evaluation trial in an action-axis region gets an out-of-range kick at step 1 (worlds ADR-W2/W4); closes D16.*

*Where recorded:* `build/handovers/P3-C09.md`; independent review of
P3-C09, pass 1 (findings 2, 7, 8).

### A18 — found building P3-C10: the lock is stricter than ADR-M5's wording (for the next review)

**In plain words:** ADR-M5 says how the one-time freeze is checked using one
particular git command. Building it showed that command misses real ways to
cheat, so the code checks more. The spec text was *not* edited (it is
reviewed); this note is what the next design review should fold in.

1. **Counting adds and deletes.** ADR-M5 says to count with
   `git log --diff-filter=A|D`. That cannot see a freeze added or lifted
   *inside a merge commit* (git shows no diff for a merge). The code instead
   asks every commit whether `prereg/FREEZE` exists in its tree: an *add* is
   a commit that has it while none of its parents do; a *delete* is a commit
   without it while some parent has it.
2. **Every local ref, not only HEAD.** A branch forked from before the freeze
   can freeze again without touching the checked-out history. Adds and deletes
   are counted over all refs (branches, tags, remote-tracking refs; not
   `refs/replace/*` or `refs/stash`). The single freeze must also be in the
   checked-out history, else "not frozen on the branch being judged".
3. **History must be trustworthy first.** The code refuses: a repo that is not
   at its top level; a shallow clone; a `.git/info/grafts` file; a partial
   clone (git would run the repo's own fetch program to fill a gap); and
   anything `git fsck` rejects (forged objects). Git is run with ambient
   `GIT_*` dropped, replace refs and the commit-graph off, no lazy fetch, and
   no repo-supplied program (fsmonitor, hooks, clean filters — `git status` is
   never used; bytes are compared directly).
4. **The certified set is fixed** (`recipe.md`, `prediction.md`,
   `thresholds.json`, `FREEZE`); the caller's list can only add to it.
5. **Line endings.** `.gitattributes` pins `prereg/* -text`; a CRLF-only
   difference is reported as such (`PreregLineEndingError`).
6. **Residual #6 (new, disclosed in the module docstring).** The certificate
   is a commit id, not the bytes the judge later reads. P6-C01 should read
   and hold the verified bytes (or re-check immediately before use).
   Residual #7: only the repository on this disk is examined.

*Where recorded:* `build/handovers/P3-C10.md`;
independent review of P3-C10, passes 1–3.

### A19 — found building P3-C06: two things the training-data spec leaves open (for the next review)

**In plain words:** the spec says how to pick the training examples; building
it showed one choice the spec made silently and one consequence nobody
measured.

1. **`TrainingData`'s three new fields are optional in the code.** The spec
   shows `train_pairs`, `heldout_pairs` and `gradcheck_index` as plain
   required fields. The two earlier builders (the skeleton and the
   chart-preview) fit the baselines on a handful of trajectories and have no
   such pick, so the fields default to `None` there. The MLP factories
   (P3-C03/C04) must refuse `None` when they build. Next review: either make
   the fields required and give those two callers a small pick, or write the
   optional-with-refusal rule into ADR-M1.
   *Settled by design-review-011 (A49 item 8, 2026-12-26): optional with refusal — the three fields default to `None` and every MLP-training factory refuses `None` (cross-cutting `TrainingData`).*
2. **The held-out set contains almost no kicked examples** (measured at full
   scale, seed 20260825). The spec draws the held-out set from the pairs *not*
   chosen for training. The training set takes 12,500 of the kick pairs the
   world supplies — LV has 13,874, the pendulum 19,900 — so what is left is
   about 1,374 kick pairs in 1.35 million (LV) and 7,400 in 9.9 million
   (pendulum). A 10,000-pair held-out draw therefore has **6 kick pairs (LV)
   and 10 (pendulum)**. The build-time report "held-out error split by kick
   and non-kick pairs" (ADR-M3) will rest on those few examples for the kick
   half, so it cannot support any conclusion about the models' behaviour on
   kicks. Not a build error; a design question for the owner (**D17** in
   `REMEMBER.md`): e.g. give the held-out set its own kick quota, or report
   the kick split on a separately generated kicked held-out set. Any change
   is a pre-freeze recipe revision, logged openly. Also noted: LV's margin
   over the 12,500 quota is small (13,874 available, 11% spare), so a lower
   kick rate or a shorter horizon refuses the build (as designed).

*Where recorded:* `build/handovers/P3-C06.md`; `REMEMBER.md` D17.

### A20 — found building P3-C03: two things Model A's spec leaves open (for the next review)

**In plain words:** the spec says what Model A predicts, but not in what units,
and it asks the model's code to read the recipe, which the project's own
import rules forbid. Both were resolved the simplest consistent way; the next
review should write the choice into the spec.

1. **Output units.** ADR-M3 says the network outputs "per-dimension
   `(Δmean, log σ)`" and `mean = state + Δmean`, `spread = exp(log σ)`, but not
   whether the outputs are in the state's own units or divided by the world's
   scale (the *inputs* are explicitly divided by scale). Implemented
   literally: raw state units. The held-out error used by the sufficiency test
   is scale-normalised either way. A scale-normalised output would make the
   loss weights `σ^(2β)` mean something different per dimension; whichever is
   chosen changes trained bytes, so it belongs in the spec.
2. **Recipe numbers inside the model.** The implementation guide says P3-C03/
   C04 "read every count from `prereg/recipe.md`". The models import allowlist
   (cross-cutting ADR-003, gate TC-NF6-09) allows no file access in
   `wmj/models/*`. Resolved the way the worlds' kick settings already are:
   `EPOCHS`, `BATCH_SIZE`, `BETA_NLL` are mirrored constants in
   `models/direct.py`, and a test compares them with `prereg/recipe.md` on every
   run (a drift fails). The harness-side counts (pairs, heldout, gradcheck) are
   read from the recipe by `harness/training.py`.

### A21 — found building P3-C03: which held-out set the sufficiency test uses

ADR-M3 / TC-MU5-05 say the test uses "each model's own held-out training-region
pairs at M and 2M". Taken literally that scores the 2M model on the M build's
held-out set, 3.6% (LV) / 0.6% (pendulum) of which the 2M model trained on —
tilting the test toward "M is not enough" (measured in the P3-C06 review).
Implemented: both versions are scored on the **2M build's** held-out set,
which is disjoint from both training sets. Next review: write this into
ADR-M3 and TC-MU5-05.

*Where recorded (A20 and A21):* `build/handovers/P3-C03.md`; independent review of P3-C03, pass 1.

### A22 — found running P3-C03 for real: the sufficiency test is dominated by optimisation noise (owner decision D18)

**In plain words:** the spec's "is 50,000 enough?" test compares one trained
network on 50,000 examples with one on 100,000. Run for real, the answer
depends mostly on the random seed, not on the data. Full numbers:
`build/measurements/p3-c03-model-a-real-run.md`. No recipe value was changed.
Options for the owner (all before the freeze, openly logged): judge on the
median of several seeds (e.g. 5); lengthen and/or decay the training schedule
(held-out error is still falling at 200 epochs); or accept the single run.
Recommended: median-of-5-seeds plus a longer/decayed schedule, then re-measure.
`REMEMBER.md` D18.

*Where recorded:* `build/measurements/p3-c03-model-a-real-run.md`; A20/A21 above for the other two P3-C03 findings.

### A23 — owner decisions D17 and D18 implemented (2026-10-04): what changed relative to the reviewed specs

**In plain words:** the owner said "go ahead with your recommendations" on the
two open decisions. This records exactly what was changed in the code and the
pre-registered recipe (both still unfrozen), and where it departs from the
text of the reviewed specs, which were not edited.

1. **D17 — a held-out kick quota.** New recipe key `heldout_kick_pairs: 1000`.
   The held-out set is now 1,000 kick pairs (drawn first, from the kick pairs
   the training set did not take, stream `heldout-kick`) plus 9,000 non-kick
   pairs (stream `heldout`), kicks first. Spec departures: models §4's "held-out
   = 10,000 from those not selected" now carries a quota; a **new seed purpose
   `heldout-kick`** (the spec counts ten purposes in TC-NF1-10; there are now
   eleven); the held-out kick share is 10% against ~1% / 0.2% in evaluation
   (disclosed in the recipe). Training data and the gradient-check batch are
   byte-identical to before.
2. **D18 — a cosine learning-rate decay and a median-of-5-seeds sufficiency
   test.** New recipe keys `lr_initial: 0.001`, `lr_final: 0.00001`,
   `lr_schedule: cosine`, `sufficiency_seeds: 5`. Spec departures: ADR-M3 pins
   Adam at a constant lr 1e-3 (now decayed per epoch); the sufficiency test
   compares medians over five seeds (seed `k` = run seed + `k`; `k = 0` is the
   old single run) instead of single runs. Epochs stay 100.
3. **Evidence:** `build/measurements/p3-c03-model-a-real-run.md` (sections 3, 5,
   6). Before: seed-to-seed spread of the held-out error up to 20×; after: ~1.1–1.4× at 50,000 pairs (up to ~2.3× for the pendulum at 100,000; corrected 2026-10-07).
4. **The pre-registered fallback was enacted the same day** (recipe revision
   log): the official Model A check at the final settings failed on both worlds
   (median ratios 1.29 and 2.75 against 1.10), and the rule says one failing
   model switches both worlds and both models to `subsample_pairs: 100000`. No
   owner choice was involved; the ensemble's later check (P3-C04) is still run
   and reported but cannot change the outcome. Consequence: ~35 s per Model A
   training (was ~17 s); LV's held-out + training kick quotas use 13,500 of its
   ~13,870 kick pairs (a lower kick rate or shorter horizon would now refuse the
   build, as designed).

*Where recorded:* this entry; `prereg/recipe.md` (keys and revision log);
`REMEMBER.md` D17, D18 (closed).

### A24 — found building P3-C04: the ensemble's loss units are unstated (for the next review)

**In plain words:** the spec says the five members train on "mean-squared error of
the state change", without saying in what units. Implemented so that the loss is
the same number the project judges by.

ADR-M3 does not say whether the members' mean-squared error is taken in raw state
units or after dividing by the world's scale. Raw units would let the quantity with
the biggest numbers (the pendulum's angular speeds) dominate and starve the others;
the held-out error metric of ADR-M3 divides by the scale. Implemented: the network
outputs the change in raw state units (as Model A does) and the loss is the mean
over examples and quantities of `((prediction − truth)/scale)²` — the held-out
metric itself (`models/ensemble.py`, `mse_loss_and_grad`). Whichever the next review
picks changes trained bytes, so it belongs in the spec. Also: the members share
Model A's cosine learning-rate decay (A23), imported from one place
(`models/direct.py: learning_rates`), not copied.

*Where recorded:* `build/handovers/P3-C04.md`.

### A25 — fixtures (P3-C05): a shared core, row-hashed noise, one new seed purpose (found building P3-C05)

**In plain words:** the spec says each broken model "wraps a copy of Model A, trained
normally". Building it showed four things the spec should say out loud.

1. **One trained network, not four.** `direct` and the three fixtures all get *the
   same* network object, trained once (`models/direct.py: shared_direct_core`, keyed
   on the run seed, the world's numbers and the identity of the training data, with the
   name `"direct"` — so it is bit-identical to a separately trained `direct`, which a
   test checks). Training four times costs minutes per world and proves nothing. One
   slot only; a harness that builds model-by-model across both worlds would retrain
   (8 trainings instead of 2) — build world-by-world, or widen the slot (P6-C01 note).
   Consequence: `direct_factory` no longer reads its own seed name (before, a
   `SeedSource(seed, None)` raised; now it trains from the `"direct"` seed regardless).
2. **"Seeded noise" is a function of the input row, not a stream.** A stateless model
   must give a row the same numbers alone or in a batch of 200 (TC-MU1-04). A noise
   stream consumed call by call cannot do that. So `fx-honest-rough`'s noise is hashed
   from the row's value and a seed-derived key (integer mixing; sum of twelve uniforms
   ≈ N(0,1); no transcendental function). Its tails are slightly lighter than a true
   normal (3σ tail 0.20% vs 0.27%). `-0.0` and `0.0` get the same noise.
3. **A new seed purpose:** `(name, "noise")` for `fx-honest-rough` — add it to the
   spec's purpose list.
4. **"Honest by construction" needs a qualifier:** `fx-honest-rough`'s error bar is
   honest *relative to Model A's own error bar being right*. Measured on the real LV
   run, Model A's held-out z-std was 0.85–0.90 and the fixture's 0.97–0.98.

*Where recorded:* `build/handovers/P3-C05.md`.

5. *Two further limits (from review):* because the noise is a function of (state, action),
an identical repeated input gets identical noise — "honest by construction" holds per
row, not across repeats of the same input. And `fx-honest-rough` refuses (loudly) an inner error bar outside 1e-100 to 1e100
(`HONEST_SPREAD_RANGE`): beyond it `sqrt(spread² + σ²)` silently loses precision
(denormals, measured wrong by up to ~27% near 1.4e-162) or overflows. Real error bars are
~1e-4 to 1e-2, so the guard is unreachable in a real run.

### A26 — the action-response check: the one number MU-3 leaves open, and the probe design (found building P3-C08)

**In plain words:** MU-3 fixes the rule ("the two predictions must differ by more than
floating-point noise for at least one probe; a model that never distinguishes any pair
fails") but not what "floating-point noise" is, nor which probes. Building the check
required choosing both, so they are written down here for the next design review.

1. **Noise level:** a difference of more than `1e-9` of the world's own scale
   (`harness/action_response.py: ACTION_RESPONSE_TOLERANCE`) in any dimension of the guess
   **or of the error bar**. float64 rounding is ~1e-16 relative; the real Model A's action
   effect is 2.4e-2 to 5.0e-2 of scale on LV (3.2e-1 at most on the pendulum), so the choice has seven orders of room either side.
2. **Probes:** 16 start states uniform in the training box from the harness's own stream
   `("action-response", <world>, "states")`, identical for every model; three action levels — the
   low end, the middle and the high end of the trained interval (closed ends included) —
   compared as three pairs. This is a **new seed purpose** for the spec's list.
3. **Error bar counts as a response** (a model that only changes how sure it is still uses
   its action); **a stateful model is `reset()` before every prediction**; **a non-finite
   prediction is an error**, never "identical".
4. **The baselines are flagged:** `persistence` and `linear` ignore the action by
   construction, so the check flags both. The spec says every model faces the check; it does
   not say what the verdict does with a baseline's flag — P6-C01 must decide (REMEMBER).
5. **Known limits (to be stated with any verdict using the check, JU-10 spirit):** three fixed levels can miss a response that is zero at both ends and the middle and non-zero only in between (a pathological shape; every model that uses its action responds on all 48 probes — Model A and the models built on it do; `persistence` and `linear` respond on none, by construction); a model with random answers that ignores the action is not flagged (the check does not predict the same input twice; every roster model is deterministic); a response even in the action (e.g. `action²`) is correctly *not* flagged (the middle level differs).
6. **`fx-action-blind`'s corruption is "the null action":** Model A's forecast with the
   action replaced by zeros (inside every world's trained interval), after the action has
   been checked for shape and finiteness.

*Where recorded:* `build/handovers/P3-C08.md`; measurement `build/measurements/p3-c08-action-response.md`.

### A27 — Phase 3 wiring audit (Hard Gate 7): the matrix is missing rows and one wrong name (found at the Phase 3 end audit, 2026-10-04)

**In plain words:** at the end of each build phase the wiring matrix is checked against the
code: for every row whose wiring chunk was in the phase, does the code really call what the
row says? Phase 3 passes that check, but the check also showed the matrix itself is
incomplete.

*Row audit (mechanical greps, all pass):* `harness.derive_thresholds` imports and calls
`harness.serialize.canonical_serialize`; `check_prereg` exists (`harness/prereg.py`);
`worlds.actions.kick_sequence` is called by `harness/kicks.py`, which `harness/training.py`
calls; `World.transition_batch` is called by `harness/training.py` and `harness/benchmarks.py`;
`models.mlp` is imported by `models/direct.py` and `models/ensemble.py`; `predict_batch` exists
on persistence, direct, ensemble and all four fixtures (and is roster-tested for bit-identity).
Rows whose consumer is P6-C01 (`harness.action_response`, `models.fixtures`, `Model.predict_batch`
consumed by trials) cannot be verified until P6-C01 and are re-audited then.

*Corrections for the next design review:*
1. The row `harness.check_prereg` names a module; the code is `harness/prereg.py` (function `check_prereg`).
2. **No row exists for `harness.training`** (`build_training_data`, `make_world_context`,
   `assert_eval_starts_disjoint`) — it is consumed by `wmj run` at P6-C01 and should have one
   (wiring chunk P6-C01; `assert_eval_starts_disjoint` must be called there, MU-7).
3. **No row for `harness.sufficiency`** — it is deliberately a build-time, one-time tool (its
   decision is recorded in `prereg/recipe.md`, not read by `wmj run`); it should be listed as an
   allow-listed internal tool, not left implicit.
4. No row for `harness.kicks` (consumed by `training` and, at P6-C01, `trials`) or
   `harness.thread_guard`.
5. The GVM `_module_audit.py` helper assumes `scripts/_shared/*.py` and stem names; this project's
   `src/wmj/<package>/<module>.py` layout makes it flag 28 false positives (e.g. every `base.py`), so
   the audit was done by hand above. A project-specific audit (dotted module names) is worth a P6 chunk.

### A28 — judge input/verdict: choices made building P4-C01 that the spec should state (found 2026-10-06)

**In plain words:** the judge spec describes the input and the verdict in prose and one example.
Building the two doors in code needed a few exact rules; they are written here for the next review.

1. **`JudgeInput.world`** (the world's name) is not in §4's "JudgeInput (complete)" list, yet `Verdict.world` needs it. Added as the one free-text field a run must supply, alongside region and task names. No field names a model.
2. **The verdict's entries are closed schemas.** Every entry of every group has the spec's own fields and no others (unknown fields are refused so identity cannot ride along); `climatology.switch_step`, `agreement_mean_abs_z` and `agrees` are all null together (the task never left trajectory grading) or all present, and `trust_horizons.natural_units` may be null; `exceptions.bands` is **required** and must be `{green:[lo,hi], amber:[[lo,hi],[lo,hi]], red:text}` — whole-number ranges, contiguous (amber-low, green, amber-high, no gap or overlap) — and agree with the entry's `band` name; `horizon_step` is whole and ≥ 1 (ADR-J4: h ∈ {1, h_task}); calibration coverage never falls as the level rises; `divergence_reference` is non-negative; a trust horizon never exceeds its task's switch step (ADR-J5). `calibration.levels` are exactly the four ADR-J2 constants and `calibration.per_dimension` (shape unspecified in the spec: "...") is one row per level of per-quantity coverages. Quantities that are counts, widths, scores or times are non-negative; `trust_horizons.world_time` equals `steps × dt`. P4-C02..C05 must produce exactly these (`verdict.py: ENTRY_FIELDS`).
3. **Completeness across groups:** skill, calibration, sharpness, climatology, trust_horizons, exceptions and trials must cover the same (task, region) pairs, and `error_vs_horizon` the same regions; `exceptions.n_trials` must equal the number of trial points, `observed` the sum of their flags (TC-JU9-03 enforced at assembly as well as in P4-C04).
4. **A built verdict is read-only** (frozen maps, tuples); copying or pickling a `JudgeInput` or a `Verdict` goes back through every check; the judge's types and the verdict cannot be subclassed (P4-C02..05 should still check `type(inp) is JudgeInput` at their doors). `calibration.n_trials` equals `exceptions.n_trials` (one shared trial set per region).
5. **Equality on the array-bearing judge input types is identity**, never value (arrays would make `==` raise); the small value types (`RegionLabel`, `TaskSpec`, `Bands`) compare by value. Label-swap tests (TC-JU1-02, P4-C06) must compare the produced verdicts' `to_dict()`, not the inputs.
6. **What no type can prevent:** a person writing a model's name into a free-text field (world, region, task name). The harness supplies only these three; a test pins that these are the only text fields.

7. **`Bands.n` must equal each region's trial count** (the pre-registered N = 200 bands are only valid for 200 trials) — enforced at the input door; the verdict's `exceptions.bands` carries no `n`, so P4-C04 must copy the input's bands verbatim. **Spec gaps found:** ADR-J4 defines `h_task` as the switch step but never says what it is when `switch_step` is null; very small `n` can make an amber range empty, which the verdict cannot express (unreachable at N = 200).

*Where recorded:* `build/handovers/P4-C01.md`.

### A29 — NF-1 narrowed: byte-identity holds on the same CPU family and library build (code-review-002 Panel E; owner decision 2026-10-06)

**In plain words:** the requirement says results are identical "across machines of the same
platform". A reviewer showed that is not true across different processors: NumPy and its maths
library pick different low-level routines depending on the CPU, so the same training run gives
slightly different weights (measured: different OpenBLAS kernels give different bytes for the same
matrix product; `exp` differs between machines with and without a wide-vector unit; the thread
count changes nothing). On one machine everything is exactly reproducible. The owner chose to
**narrow the claim and record the evidence** rather than pin the kernels.

1. NF-1 should read: byte-identical on the **same CPU family and library build** (Python, NumPy,
   OpenBLAS versions and the CPU features NumPy detects), same seed, same recipe.
2. Every run records `harness.fingerprint.runtime_fingerprint()` in its envelope's `meta`
   (P6-C01 wires it): Python, NumPy, BLAS name/version, platform, the detected CPU features, and
   any `OPENBLAS_CORETYPE` override. A sceptic re-running elsewhere can then tell a hardware
   difference in the last digits from a real disagreement.
3. The ten-run byte-identity gate (TC-NF1-01) proves same-machine reproducibility only; it cannot
   prove cross-CPU identity and should not be read as doing so.
4. Not done (the other option): pinning `OPENBLAS_CORETYPE` and disabling the wide-vector paths
   so any modern CPU gives the same bytes. Revisit if cross-machine identity is ever required.
5. The requirements text and cross-cutting ADR-002 (lines 51 and 131) still say "same platform" —
   for the next design review to reword. JU-10's seven texts are unchanged (verbatim by rule).

*Where recorded:* `REMEMBER.md` §3 (P6-C01), §7; `src/wmj/harness/fingerprint.py`.

### A30 — skill block conventions (found building P4-C02, 2026-10-07)

**In plain words:** the spec fixes the skill formula (ADR-J1) but leaves three things implicit
that the code had to decide.

1. **Normalised units are the harness's job.** `JudgeInput` carries no scale vector (the spec's "JudgeInput (complete)" list has none), yet CRPS "on normalised state" needs one. The judge therefore computes in the units its arrays arrive in, and the harness must divide forecasts and outcomes by the world's scale vector before handing them over (`skill.py` already says so). Consequence for later chunks: task tolerances, divergence curves and the sharpness-hedge threshold must be in the same normalised units — the pre-registered `sharpness_hedge_threshold` (currently the raw scale vector, ratified "= scale" at design-review-010) would be all 1s in normalised units. P4-C03 and P6-C01 must settle this; it is a spec gap, not decided here.
2. **Step indexing:** `[n, H, d]` arrays hold steps 1..H (array index `k` is step `k + 1`); divergence curves `[H + 1]` are indexed by step from 0; one step ahead is array index 0.
3. **Every task of a region carries identical skill numbers** (skill is pinned to h = 1); the entries repeat per task only because the keying rule demands explicit `task` and `region`.

*Where recorded:* `build/handovers/P4-C02.md`.

### A31 — calibration and sharpness: the evaluation step `h_task` (found building P4-C03, 2026-10-07)

**In plain words:** calibration and sharpness are measured at one step per task — "the task's
switch step" (ADR-J2, J3, J4) — but the spec does not say exactly how to find it or what to do when
there is none. These choices were made and are written here for the next design review.

1. **Finding the switch step:** the first step `s` in `1..task.horizon` where the region's divergence curve is *strictly* above the task's tolerance (a distance equal to the tolerance still passes — worlds §4.1). Step 0 is never a switch step (no forecast is made at step 0). It is searched only within the task's own horizon, not the world's full horizon `H`.
2. **No switch step (ADR-J4 is silent):** the evaluation step is the task's horizon — the last step it is graded on ("graded by trajectory error for its entire horizon", ADR-J5). The verdict's `climatology.switch_step` is null for that task.
3. **Coverage is closed** (exactly `z·σ` away is inside) and joint over quantities; `per_dimension` is four rows (one per level) of per-quantity rates.
4. The helper lives in `climatology.py` (ADR-J5's module); P4-C05 extends that module.
5. Open for P4-C04: the hedging cross-flag compares the mean 90% width with `sharpness_hedge_threshold`, a per-quantity vector in the *raw* scale vector's units, while the arrays arrive normalised (A30). The comparison rule (a scalar width against a vector) is not defined in the spec either; P4-C04 must settle both and record it.

*Where recorded:* `build/handovers/P4-C03.md`.

### A32 — exceptions and trials: conventions pinned while building P4-C04 (2026-10-07)

**In plain words:** four small choices the spec left open about counting misses, written here for
the next design review.

1. **"Width" is a radius.** The spec's `trials.band_hi` says "the interval's width", but each point is a *distance from the model's mean*, so the matching band edge is the interval's half-width — z90 × the stated spread (RMS over quantities). A full width would draw misses as hits. `band_lo` is 0.
2. **A miss is decided per quantity, never from the two drawn numbers.** `is_exception` is true iff some quantity lies strictly outside z90 × its own spread; the plotted distance and radius are RMS summaries and cannot reproduce that test, so they are never used to re-derive it.
3. **The hedging flag** (`low_side_sharpness_flag`) is true iff the count is green-or-better (`observed ≤ green_hi`, so including the low-amber and low-red counts) **and** the task/region's mean 90% width from the sharpness block is strictly above the mean of `sharpness_hedge_threshold`. The spec compares a scalar width with a per-quantity vector; the vector's mean is the chosen reduction. The threshold must be in the arrays' normalised units (A30) — the ratified "= scale" rule becomes the number 1.
4. **Bands that cannot be written out.** If the pre-registered bands leave no amber range on one side of green (tiny n), the judge refuses rather than invent one. Unreachable at n = 200.

*Where recorded:* `build/handovers/P4-C04.md`.

### A33 — the step at which calibration, sharpness and exceptions are measured is invisible (found at P4-C03 review, 2026-10-10)

**In plain words:** on the real worlds almost every task/region pair is *never* judged to have drifted past its tolerance, so the rule "judge at the switch step" falls back to "judge at the last step of the task's horizon" (A31). The verdict shows numbers but not which step they were measured at, so a reader cannot tell "calibration at step 700" from "calibration at step 1".

1. **Measured:** with 8 starts and default settings, 10 of 12 task/region pairs have no switch step (curve maxima 2e-7–4e-6 against tolerances 0.1–0.4); only the pendulum's `out-near-inverted` region has one (steps 4386 and 4775).
2. **Owner decision D20 (2026-10-10):** keep the fallback rule; disclose it.
   *Settled by design-review-011 (A49 item 2, 2026-12-26): D20 closed by D22 — calibration, sharpness and exceptions are measured at step 1 only, recorded as `horizon_step` (always 1) on every entry; one name per fact, not `evaluation_step` (item 3 below).*
3. **Proposed spec change (not applied):** an `evaluation_step` field on every `calibration`, `sharpness` and `exceptions` entry, and one more fixed JU-10 sentence saying most pairs are judged at the end of the horizon. ADR-J7 fixes seven texts and the entry schemas are closed, so this needs a design-review round first.
4. **Also reconcile:** ADR-J5 says the switch search runs "within the world's declared horizon"; A31 searches the task's horizon. Identical in both built worlds (task horizon = world horizon); P4-C05's trust-horizon cap must use the same rule as `switch_step`.
5. **Related:** when `h_task == 1` the pair {1, h_task} is one `exceptions` entry, not two (a duplicate key is refused) — P4-C04 emits one.

*Where recorded:* `REMEMBER.md` D20; `build/handovers/P4-C03.md`.

### A34 — error curve, climatology agreement and trust horizon: conventions pinned while building P4-C05 (2026-10-10)

**In plain words:** the spec describes these three blocks in prose; to compute them, a few small
choices had to be made. They are written here for the next design review.

1. **Step zero of the error curve is exactly 0.** The curve starts at step 0 (the shared origin, ADR-J5 / worlds §5); no forecast is made there, so its typical error is recorded as 0.0 rather than left out.
2. **"Median error" is the median over the region's trials of the root-mean-square distance** between the predicted mean and the outcome (ADR-J5's distance), per step. For an even number of trials NumPy's median (the average of the two middle values) is used.
3. **The agreement window** is the steps `switch .. task.horizon` inclusive — the *task's* horizon (A31), not the world's. The spec says "averaged per dimension over the post-switch window"; the score reported is the single mean of |z| over trials, steps *and* quantities, since the pass mark is one number.
4. **The climatology bin** is the pre-measured `invariant_bins[trial, step]` for the trial's own region's table; the table's open-ended outer bins make every value fall in one bin (ADR-J5). A bin's per-quantity spread must be > 0 (the input door enforces it).
5. **Trust-horizon cap with no switch step.** The spec caps at "the world's declared horizon H"; this build caps at the *task's* horizon (the same rule as the switch-step search, A31). Identical in both built worlds (task horizon = H); the cap at a switch step is inclusive (`steps ≤ switch_step`, as the verdict door requires). Tolerance comparisons are closed (an error exactly equal to τ is within it).
6. **Natural units** are written `"<steps × dt ÷ cycle length, 2 decimals> cycles"`, null where the world has no natural cycle length.
7. **Module layout:** the spec lists `distance.py` (now exists) and `horizon.py` (now exists); `regions.py` was added for the helpers (`region_rows`, `region_curve`, `require_finite`) shared by every block, which also avoids an import cycle between `climatology.py` and `calibration.py`.

*Where recorded:* `build/handovers/P4-C05.md`.

### A35 — P4-C05 split in two: the judge half is done, the harness half is its own chunk (2026-10-10)

**In plain words:** the implementation guide gave P4-C05 both the judge's arithmetic for the
climatology and the harness code that *produces* the reference table and the per-step bin
indices. The arithmetic is built and reviewed (P4-C05). The producer — a long reference run, the
sixteen equal-population bins, and the true-invariant bin of every trial at every step — is a
separate, larger piece of harness work with its own measurement owed to the owner (D15), so it is
built next as **P4-C05b** rather than squeezed into the judge chunk. Nothing is dropped: the
list is in `REMEMBER.md` §3.

Note for the next design review: `JudgeInput` carries only bin *indices* (and each bin's range, which the judge never reads), so "the invariant is re-measured per step, not frozen" (TC-JU6-02) cannot be checked by the judge — it is a harness property and its test belongs with the producer.

### A36 — the climatology reference cannot be "one trajectory from the training region's centre" (found at P4-C05b, 2026-10-14)

**In plain words:** the spec builds the judge's reference table from one long run starting in the
middle of the training region. In both worlds the middle of the region is a resting point, so that
run never moves: it has one conserved value, no sixteen ranges and zero spread (the judge refuses a
zero spread). The owner ruled (2026-10-14) to build the table from many seeded starts spread over
the region instead, same total size (200 starts × 1,000 steps = 200,000 samples).

1. **Recipe now built:** `harness/climatology.py` — starts from `rng_for(world, "training", "climatology-starts")`, null actions, pooled, quantile edges (`k/16`), open outer ranges, a value on an edge goes to the upper range, mean and population sd per range, refusals for fewer than 16 distinct values, a range under 50 samples or with a zero-spread quantity.
2. **Spec text to correct:** worlds §5 and judge ADR-J5 ("one continuous 200,000-step … trajectory … from the world's training-region centre").
3. **Open (D21):** the true world does not agree with a training-region table in the state-axis out-of-range regions (truth score 1.24 and ≈ 5 against a pass mark of 1.0). Per-region tables fix it at early times for most regions (`region_name` parameter, no judge change) but not at the horizons the tasks run to — only predator-prey is clear there. See `build/measurements/p4-c05b-d15.md`.
4. **D15 answered, then corrected by review:** over the early steps kicks barely change the true world's score in the training region (LV 0.885 vs 0.885; pendulum 0.835 vs 0.851), but over the pendulum's full 5,000-step horizon they do (training region, scored over steps 1–5,000 against its own 200 × 1,000 table: 0.833 → 0.994; 1.21 in the judge's window) and they inflate `out-large-action` (2.65–3.10). Kicks therefore are **not** harmless on the long pendulum horizon. The judge scores only the window from the switch step, which exists in one place (pendulum `out-near-inverted`, control, step 4,750); there the true world scores 4.3 / 5.9 against its own spec-sized table (every one of 7 table seeds above the 1.0 pass mark) and 0.77–0.87 unkicked / 0.86–1.27 kicked against one built from 50 starts × 20,000 steps (3 of 7 table seeds above 1.0 when kicked). See D21.
5. **Serialisation:** the table's open ends are ±∞, which the project's one serializer refuses (`allow_nan=False`, ADR-002 rule 4); `serialisable_table` writes them as `null` and `judge_tables` reads either form. Worlds §5's example shows `-Infinity`; the next design review must pin the encoding.
   *Settled by design-review-011 (A49 item 8, 2026-12-26): the open edges are written as `null` in the serialised table (worlds §5).*
6. **Spread floor:** a bin's spread must exceed 1e-9 of the quantity's size (or its scale), not merely be positive, or a flat quantity (spread ≈ 1e-16 from rounding) would give every standardised gap an enormous value.
7. **`reference_run_steps`** now means the total pooled samples (starts × steps per start), not one run's length.

*Where recorded:* `build/handovers/P4-C05b.md`.

### A37 — the runtime purity harness: spec wording to correct, routes to disclose (found at P4-C06, 2026-10-14)

**In plain words:** building the purity guard and having it reviewed showed that the spec's description of it is slightly wrong in four places and that several routes need either rigging or an honest mention in the list of things it cannot catch.

1. **"Exactly one disclosed rebind" is false.** `numpy.datetime64`, `datetime.datetime` and `datetime.date` are all C types that cannot be changed in place, so all three are *replaced* by subclasses (cross-cutting ADR-002 rule 3 names only `datetime64`). Side effect to disclose: inside the guard `isinstance(np.datetime64('2020'), np.datetime64)` and `np.issubdtype(.., np.datetime64)` are False, and a `datetime` made inside the guard is an instance of a local class.
2. **`numpy.datetime64` is bound in five modules** (`numpy`, `numpy.core`, `numpy.core.numeric`, `numpy.core.numerictypes`, `numpy._typing._array_like`); the spec speaks of one. The guard rebinds all five, found by identity.
3. **`numpy.random` bindings:** besides the six private submodules the spec lists, `numpy.random._pickle` and `numpy.random.mtrand` (`_MT19937`, and the hidden legacy singleton `_rand`) also bind the classes; the guard finds every binding by identity and replaces `_rand` with a raising stand-in. The spec's list should say "every module that binds the object".
4. **`os.environ`:** judge spec §4 (and TC-JU12-01's wording "→ a raising proxy") still describe guarding the *instance*; cross-cutting ADR-002 and the guard mutate the *class* (`os._Environ`).
5. **Undisclosed C-clock routes** that the guard does not stop (add to the residual or rig): `np.dtype('M8[s]').type('now')`, `np.array('now', dtype='M8[s]')`, `np.asarray(['now'], dtype='datetime64[ns]')`, `np.datetime64(b'now')`.
6. **Routes beyond the spec's list that the guard now also rigs** (siblings of listed names): `time.gmtime`/`clock_gettime*`, `os.getrandom`/`os.open`, stdlib `random`, `uuid.uuid1`/`getnode`, more `socket` lookups, process-creation siblings. Still unrigged and not in the spec's list: `secrets`, `platform`, `multiprocessing`, `resource`, `threading`, `print`/`sys.stdout`/`sys.stdin`, `pathlib` file methods (they reach the rigged `io.open`/`os` underneath), `_io.open`, `posix.*`, `_socket.*`, `_posixsubprocess`, `import` of a not-yet-loaded module (the loader reads files). The next design review should decide which belong in the list.
   *Settled by design-review-011 (A49 item 8, 2026-12-26): disclose all, rig none — the still-unrigged routes are written into the disclosed residual list (cross-cutting ADR-002 rule 3, judge §4); none is newly rigged (owner decision D8).*
7. **"No guard fired" was not observable** if the judge caught the error. The guard now records every rigged call and refuses to exit cleanly if any was made; the error type derives from `BaseException` so an ordinary `except Exception` cannot swallow it.

7a. **Further findings, pass 2:** `np.datetime64('today')` (and `b'now'`, `' NOW '`) read the wall clock through the same C entry point and are now tripped; `np.busday_count/offset(.., 'today')` and `np.sctypeDict['datetime64']('now')` still read it and are not rigged (add to item 5); a module-level read at import time was invisible to a guard that started after the import — the guard test now imports the judge in a fresh interpreter under the guard, and the scratch copies are imported under it; `types.py` `_plain_number` tests `isinstance(.., np.datetime64)`, which is False for real values inside the guard — inert (such values are refused either way) but worth knowing; further unrigged siblings: `os.access/read/write/pipe/umask/nice/getpgrp`, `time.mktime/tzset`, local-timezone readers (`datetime.fromtimestamp`, `astimezone`, naive `.timestamp()`).
*Where recorded:* `build/handovers/P4-C06.md`.

### A38 — Phase 4 wiring audit: matrix rows to add (2026-10-14)

**In plain words:** the audit asks "is every module that was built actually used by the thing that is supposed to use it?" At the end of Phase 4 the judge's pieces are all built and tested, but only the final assembly (`wmj run`, Phase 6) will call them, so three of them have no caller in the program yet. That is expected, but the guide's table needs rows for the new modules so the Phase 6 audit can check them.

1. **Verified now (P4-C01's rows):** `judge.limitations` → `judge.verdict` ✓; `judge.types` is imported by `calibration`, `sharpness`, `exceptions`, `climatology`, `horizon`, `skill`, `regions`. The row says "every judge module": `distance.py` (array arithmetic only) and `verdict.py` (checks plain dictionaries by design) do not import it — the row should say "every judge module that takes a `JudgeInput`".
2. **No caller in `src/` yet (expected; wired at P6-C01):** `judge.exceptions`, `judge.horizon`, `judge.verdict` (all three are named in the `wmj run` row); `judge.calibration`/`judge.sharpness`/`judge.climatology`/`judge.skill` are imported only by other judge modules, tests and the early slices (`skill`).
3. **Rows to add:** `judge.regions` (producer; consumed by `calibration`, `sharpness`, `exceptions`, `horizon`, `climatology`; wired P4-C03/P4-C05); `judge.distance` (producer; consumed by `exceptions`, `horizon`; P4-C04/P4-C05); `harness.climatology` (producer: climatology table, `judge_tables`, `serialisable_table`, `measure_invariant_bins`, `truth_mean_abs_z`; consumed by `wmj run`; wiring chunk **P6-C01**, demanded by TC-JU6-02 end to end); `harness.fingerprint` (A29; P6-C01).
4. **The module-audit script** (`gvm-build/scripts/_module_audit.py`) looks for `scripts/_shared/*.py`, which this project does not have; it was not applicable and the audit was done by hand-run greps as at Phase 3.

*Where recorded:* `REMEMBER.md` §3 (P6-C01 notes).

### A39 — code-review-003: the exception test is a joint 90% region; other spec text to correct (2026-10-22)

**In plain words:** the independent review of Phase 4 found that the spec's "a miss is any quantity outside its own 90% range" makes a perfectly honest model look overconfident when it predicts several quantities (10% per quantity becomes about 19% with two and 34% with four). The owner ruled (2026-10-22) that a miss means *the whole answer falls outside the joint 90% region*, so an honest model misses 10% of the time however many quantities it states. The spec text below must be corrected at the next design review; the code was changed first because the review found it wrong.

1. **Joint region (judge ADR-J2, ADR-J4, ADR-J7; TC-JU4-*, TC-JU8-*):** a trial is covered at level L when sqrt(Σ((y−μ)/σ)²) ≤ sqrt(χ²ᵈ(L)) (`judge/_chi2.py`, bisection on the regularised incomplete gamma, pure `math`). The limit depends on the number of quantities d (d=1: 1.645; d=2: 2.146; d=4: 2.790 at 90%). The per-quantity rates are kept in calibration as `per_dimension` for diagnosis only. The sharpness width (2·1.6449·σ) is unchanged.
2. **Chart (judge §5, reporting):** the exception chart's `band_hi` is now the joint limit / √d × RMS(σ), and `outcome_distance` is RMS(y−μ), so "above the band" is exactly "outside the joint region" in the chart's own units; the spec's "2·1.6449·σ in the normalised distance" no longer applies for d > 1.
3. **Hedge flag (amends A32 item 3):** each exception entry's low-side flag uses the mean 90% width at *its own* step (step 1 or the judged step), not the judged step's width for both.
4. **Bands (ADR-J4):** `Bands.p` must be exactly 0.1 — the exception test is the 90% region, so a miss has probability 0.1; any other p is refused at the door.
5. **Table units (amends A30):** the judge's `RegionClimatology` must be in the judge's units (divided by the world's scale vector). `harness.climatology.judge_tables(table, region_names, scale)` now requires the scale and divides; `measure_invariant_bins` still takes RAW states (the conserved quantity is a function of the world's own units). Owed in P6-C01: pass `world.scale` when building the judge input.
6. **`Verdict` lives in `judge.verdict`**, not `judge.types`; `TaskSpec` carries name, kind, tolerance and horizon only. The implementation guide's import lines should say so.
7. **Trust-horizon cap** now uses the one shared `evaluation_step(switch, horizon)` (no behaviour change).
8. **Citation:** the "same metric as the worlds" claim is worlds spec §4 (TC-WD6-02); `judge.distance.rms_distance` of scaled arrays now has a cross-module test against `worlds.base.distance`.

**Independent fix-check (2026-10-22, a fresh reviewer; owner-triaged the same day):**

9. **The chart plots the test itself (supersedes item 2).** In the old chart (plain RMS distance against limit/√d × RMS(σ)), the plotted dot disagreed with the miss flag about one trial in ten when the stated spreads differed between quantities. A miss of (3, 0) with spreads (1, 10) is a miss, yet its dot sat far inside the band. Now `outcome_distance` is each trial's whole-answer miss in its own stated sizes, RMS over the quantities of |y−μ|/σ (`distance.miss_in_stated_sizes`). `band_hi` is one fixed line per entry, `rms_limit(d, 0.9)` = sqrt(χ²ᵈ(0.9)/d), and `distance_unit` reads "stated-size: …". The decision itself is made on this scale (exception iff miss > line; covered iff miss ≤ `rms_limit(d, level)`), so the chart and the flag compare the very same numbers. `scaled_radius` is removed. Judge §5's trials fields and Chart 1's caption must say so. Widths in world units are shown by sharpness (Chart 3), not by this chart.
10. **Correlated errors (JU-10 sentence 8).** The region reads a model's stated spreads as independent, because MU-1's format cannot state correlation. A model with honest per-quantity spreads but correlated errors misses more often: with 4 quantities, 12% at correlation 0.5 and 15% at 0.9. This is disclosed, not corrected.
11. **D19 (JU-10 sentence 9).** The build-time held-out calibration look is disclosed in every verdict. ADR-J7 and TC-JU10-01 pin *seven* sentences word for word; there are now nine. The spec and test-case text must be amended.
12. **Overflow counts as a miss.** A miss too large to represent in its stated sizes (ratio above about 1e308) is held at the largest float and counted as a miss. Before, the judge refused the whole input.
13. **Not fixed, by owner choice:** `_is_int`/`_is_num` accept 2**63 (int64 tops out at 2**63−1). The per-quantity diagnostic and the sharpness width use the spec's rounded 1.6449, while the d = 1 joint line is the exact 1.644854; about 1 trial in 100,000 can differ.

**D21 (2026-10-22, owner-decided; `build/measurements/d21-pass-mark.md`):**

14. **Agreement mark per world (judge ADR-J5, `prereg/thresholds.json`):** `agreement_threshold` is now a `{world: mark}` map: pendulum 1.63 (1.10 × the largest of 100 perfect-model scores), predator–prey 1.0 (inert, because there is no switch step anywhere). The judge's `Thresholds` still takes one number per world's input.
15. **Tables (worlds §5):** one per region, 50 starts × 20,000 null-action steps (now the default), not one 200,000-step run nor 200 × 1,000.
16. **The statistic needs replacing (next design review):** measured, mean |z| cannot tell a forecast frozen at its start (0.32–0.80) or one with 10% too much energy (0.84–1.50) from the truth (0.82–1.48). It rewards sitting near the middle of an energy level's spread of states. A candidate replacement asks "does the forecast keep the truth's energy level?". JU-10 sentence 10 discloses the weakness until then.

**P5-C01 (2026-10-24):**

17. **Chart 1's caption (reporting ADR-R3) changes with the chart.** The spec's text ("Each vertical bar is what the model said was 90% likely for one test run; the dot is what actually happened…") describes a per-trial range bar. Since item 9 the chart plots each trial's whole-answer miss, in its own stated sizes, against one fixed line. `captions.CHART1_TEMPLATE` now reads: "Each dot is one test run: how far the outcome landed from the model's guess, measured in the model's own stated error sizes and combined over everything it predicts. The line marks the edge of the range the model called 90% likely; dots above it are the misses, circled in red. A model this confident should miss about {expected} of {n} times — it missed {observed}, which lands it in the {band} band drawn on the right." It is still three sentences. TC-RP5-01's judged reading at P6-C03 should use this text.
18. **The fixture rule is enforced at save time (ADR-R4).** `style.save_figure` takes a required `contains_fixture` flag and refuses a mismatch in either direction (`FixtureLabelError`), reading the figure object itself. ADR-R4's "one code path, no per-chart discretion" is now a check, not a convention. The spec could say so. A figure declared fixture-free is also refused if it *shows* fixture output (anything in the fixture colour, or a `FIXTURE:` label), and a hidden label (invisible, on a hidden axes, fully transparent) does not count as the label.

**P5-C03 (2026-10-24):**

19. **Baselines are named by the caller (reporting ADR-R2 Chart 2; judge §5 envelope).** The envelope (`{model_ref, model_name, is_fixture, verdict, meta}`) does not say whether a model is a baseline, and reporting cannot read the registry. `render_horizon_charts(envelope, baseline_envelopes, …)` therefore takes the baselines from its caller (`wmj run`, P6-C01). It refuses a baseline that is a fixture, is from another world, or has a different `dt`, region list or step range, and it skips a baseline that is the charted model itself. The spec should either add an `is_baseline` field to the envelope or name this call shape.
20. **Chart 3's error bars (ADR-R2 Chart 3).** The spec asks for error bars without saying what they measure. Each bar is ±1 binomial standard error *at the stated level*, sqrt(L × (1 − L) / n_trials): how far an honest model's coverage moves by luck with that many runs. The standard error of the observed share was rejected because it shrinks to nothing at 0% and 100%, exactly where an overconfident model sits. The y-label says what the bars are. A bar may reach past 0% or 100% (it shows luck's reach, not a share); the y-axis is padded so no bar is clipped.
21. **Chart 2's caption choice (ADR-R3).** `CHART2_FULL` ("…past each task's marked step…") is used only when switch lines are drawn and every task has its switch step in every region. Otherwise `CHART2_SCOPED` is used: predator–prey has no switch step anywhere, and its caption must not point at marks that are not there. The spec gives one caption for Chart 2; it should give both, with this rule.
22. **Display choices not in the spec:**
    - Chart 3's y-axis runs from just below 0 to 1.3, or further when a bar needs it, so a zero-coverage point and every whole bar show, and the fixture sentence never hides a line;
    - the fixture sentence wraps to its panel's width;
    - each switch-line label reads "{task} switches to climate here (step N)" (ADR-R2's wording plus the step, so a label pushed aside by a neighbour still names its line); labels are placed where they overprint nothing (beside the line, further out, or over two lines), and the chart is refused if no free place exists;
    - line-end labels are spaced by half of each label's height, and none falls below the panel;
    - Chart 3's "perfectly honest" label sits at the diagonal's top-right end, outside the plotted area, spaced with the region labels (inside the panel, overconfident points overprinted it);
    - Chart 2's top axis reads "world time = step × dt" over "(dt = …)" on two lines, so three panels' labels never meet; a switch label never crosses another task's switch line.

23. **Chart 3's caption (ADR-R3), owner-decided 2026-10-26.** The spec's text says "the dashed line … the honest model's lines both hug the diagonal", but both worlds have three regions, so each panel draws one solid and two dashed lines (reporting §ADR-R2 Chart 3: every non-training region dashed). `captions.CHART3_TEMPLATE` now ends: "The solid line is familiar territory; the dashed lines are territory it never saw in training — an honest model's lines all hug the diagonal." Still three sentences. Found by review pass 3 of P5-C03.

**P5-C04 (2026-10-26):**

24. **The writer reaches the canonical serializer through one allowlisted module (cross-cutting ADR-002 rule 4; TC-NF6-10), owner decision 2026-10-26.**
    - The conflict: the spec requires `writer.py` to write `out/verdicts/*.json` and `run-manifest.json` with the one shared serializer, but TC-NF6-10's allowlist did not let reporting import the harness, or even `json`.
    - The resolution: exactly `wmj.harness.serialize` was added to `REPORTING_ALLOWLIST`. The rest of the harness stays forbidden (pinned by `test_tc_nf6_10_only_the_serializer_module_of_the_harness_is_allowed`).
    - Three texts state the old closed set and should name it: TC-NF6-10, cross-cutting ADR-003 item 10, and reporting §4.
25. **Chart 4's disagreement rule (ADR-R2 Chart 4), owner decision 2026-10-26.**
    - **Why change it:** the spec's literal rule ("rows where error-rank and any trust-horizon rank disagree") marks tied rows (several models at 0 steps) and says nothing about fixtures.
    - **Discordant pair:** two non-fixture models where `crps` puts one strictly ahead and some trust-horizon column puts the other strictly ahead. A tie on either side is not disagreement.
    - **Marked rows:** a row is marked when it is in such a pair. Fixture rows are shown and tinted but never marked (MU-4).
    - **Caption:** superseded by item 29.
    - **Control task:** the task with the tightest `trust_horizons` tolerance. The verdict carries no task kind; a tie is refused.
26. **Chart 4 display choices not in the spec:**
    - the rank is a competition rank (ties share);
    - the ordinary-error cell reads "rank N · CRPS x", with both skills beneath;
    - a horizon cell reads steps, then "time units", then the cycle fraction or "—";
    - "1 step" is singular, and "-0.00" is never printed;
    - columns are as wide as their text and the figure grows to fit;
    - fixture rows are tinted light orange with the name in the fixture colour;
    - rows are in rank order, with ties broken by name.
27. **The results page's methods note (TC-JU12-04) states the residual as the build measured it.**
    - What the page says: the purity check cannot see `ctypes`, capabilities captured before it starts, or some of numpy's date routines that reach the clock (A37 items 5 and 7a); the backstop is the ten separate-process runs, valid on the same CPU family and library build (A29).
    - Where the spec lags: judge §4 and cross-cutting ADR-002 rule 3 still name only `ctypes` and pre-capture. TC-JU12-04's three-way consistency holds once A37 is applied to those two texts.
    - The model card shows ten limitations (A39 items 10, 11 and 16), not the spec's seven.
28. **The writer (ADR-R5, §7):**
    - the call is `write_run(envelopes, baseline_names, out_dir, matching_margin, fingerprint)` (the last two added by items 29 and 41);
    - it refuses an `out_dir` that holds files, because a run never mixes with an older one; `wmj run` (P6-C01) decides how to clear it;
    - everything is written into a sibling `out.partial/` and moved into place with one rename. A failure part-way removes the staging folder, so no partial `out/` ever exists;
    - each verdict must round-trip through the judge's `Verdict` unchanged (`VerdictSchemaError` otherwise), and `meta` must be identical across envelopes;
    - the exception charts on the page are grouped per task, one row per task (ADR-R2's "side by side").

29. **Chart 4's caption may say "equals" only within the pre-registered margin (ADR-R3), owner decision 2026-10-26, after review pass 1 of P5-C04.**
    - **The problem:** the spec's sentence "Ordinary error says {A} and {B} are equals; the judge does not." was printed for any disagreeing pair, including one 4.5 times apart on CRPS, where it is false.
    - **When "equals" is allowed:** only when the pair's one-step skill scores against both baselines, at the ranking entry (control task, training), differ by no more than `prereg/recipe.md`'s `matching_margin`. That is the same test as `harness.prereg.within_matching_margin`, MU-5.
    - **Which pair is named:** such a pair is preferred; among the candidates, the closest on CRPS ratio, the better-CRPS model first, ties broken by name.
    - **Any other disagreeing pair** gets a new form that says only what the table shows, naming the column where B's lead is largest (ties go to the first in column order): "Ordinary error ranks {A} ahead of {B}; the judge trusts {B} further ahead on {task}, {region}." (`captions.CHART4_APART`). Owner decision 2026-10-26, after review pass 2: the first wording, "the judge ranks {B} ahead", overclaimed when B led in one column only.
    - **With fixture rows on the table, the agreement form names the real models** (owner decision 2026-10-26, after review pass 3): "Among the real models, the two rankings agree — the interesting case did not occur, and saying so plainly beats manufacturing one." (`captions.CHART4_AGREE_REAL`). Fixtures are never compared, and `fx-brittle` exists to disagree, so the spec's "On this run the two rankings agree" read as false above a fixture row that visibly does. Without fixtures the spec wording is used.
    - **`chart4_caption` must be told** whether a pair is equal (`equals` is required for a pair); omitting it is refused rather than defaulting to "equals".
    - **A tie on CRPS is not a disagreement** (item 25). Two models with exactly equal CRPS but different horizons give the agreement caption. Exact ties do not occur in practice; recorded for the design review.
    - **Plumbing:** `write_run` and `render_comparison_chart` now take `matching_margin`. `wmj run` (P6-C01) passes `harness.prereg.read_matching_margin(prereg/recipe.md)`.
30. **Writer hardening (review pass 1 of P5-C04):**
    - two (world, model) pairs that make the same file name (world `a` with model `b-c`, world `a-b` with model `c`) are refused, and any file about to be written twice stops the run;
    - verdicts must be plain JSON data: no numpy values, tuples or other look-alikes;
    - `out_dir` must be a plain folder (not a symlink) whose parent already exists;
    - the final rename is inside the clean-up, so a failed move also leaves nothing;
    - tolerances must match across a world's models;
    - on the page, a task's exception charts sit in an equal-column grid, at most two per row, so every chart is the same size and its text stays legible;
    - fixture text, on the page and in Chart 4's name cells, uses `style.FIXTURE_TEXT_COLOUR` (the fixture orange darkened to 5.5:1 contrast);
    - a world time that reads as 1 is "1 time unit";
    - an `out_dir` of `.` or `..` is refused; file names that differ only in case are refused as one name (a case-insensitive file system would make them one file).

**Deferred door-tightening (REMEMBER §3, P5–P6):** require the horizon-step-1 entry in each exception/trials pair, require `steps` to equal `range(1, H+1)`, check tolerance consistency across blocks, handle a zero-error chart; one shared pipeline helper across four test files; rename `task_region_step`; a shape variant with 3 regions and d=4; mixed-element list tests; the `io.open` guard case.

*Where recorded:* `code-review/code-review-003.html`, commits 8d5689f, f0f9927, ff692db.

### A40 — Phase 5 wiring audit: one row to correct, rows to add (2026-10-27)

**In plain words:** at the end of each phase the wiring table in the implementation guide is checked against the code. For every row whose wiring chunk is in this phase, the test is that the consumer really imports and calls the module, not that a chunk says it does. Phase 5's seams are all in place. One row names the wrong judge module, and the new reporting modules should be named rather than left under "reporting.*".

1. **Verified by grep (2026-10-27):**
   - `reporting.captions` → all four chart modules: each imports `captions` and calls it (`exception_plot` 4 calls, `horizon_plot` 1, `calibration_plot` 2, `comparison_table` 2) ✓.
   - `reporting.style.mark_fixture` → every chart renderer: one call in each of the four ✓.
   - `harness.serialize` → the verdict writer and the manifest: `reporting/writer.py` imports `canonical_serialize` and calls it for both ✓. The skeleton and thresholds writer were verified at Phases 1 and 3.
   - `wmj chart-preview` → `reporting.horizon_plot`: `harness/preview.py` still calls `render_horizon_chart` ✓, and its CLI tests pass.
2. **Row to correct:** "`judge.types` … consumed by … reporting reader (P4-C01, P5-C04)". Reporting reads the verdict through `judge.verdict` (`Verdict`, `VERDICT_SCHEMA`) and `judge.errors`, never `judge.types`; the `Verdict` lives in `judge.verdict` (A39 item 6). The row should name `judge.verdict`.
3. **Rows to add** (built in Phase 5; today covered only by the `wmj run` row's "`reporting.*`"):
   - `reporting.writer` (producer: `write_run`, the sole writer of `out/`), consumed by `wmj run`, wiring chunk **P6-C01**, demanded by P6-C02's clean-checkout acceptance. **No caller in `src/` yet (expected):** `grep -rlE 'reporting\.writer|write_run' src/wmj/harness` finds nothing.
   - `reporting.comparison_table`, `reporting.page`, `reporting.exception_plot`, `reporting.calibration_plot`, consumed by `reporting.writer` (P5-C04).
   - `reporting.envelope`, an internal helper consumed by the four chart renderers.
4. **The module-audit script** (`gvm-build/scripts/_module_audit.py`) looks for `scripts/_shared/*.py`, which this project does not have. As at Phases 3 and 4, it does not apply, and the audit was done by hand-run greps.
5. **Owed by P6-C01:** call `write_run(...)` from `wmj run`, and move or drop `harness/skeleton.py`'s write into `out/` (sole-writer rule; it also makes `out/` non-empty, which `write_run` refuses). Both are in `REMEMBER.md`.

*Where recorded:* `REMEMBER.md` §3 (Phase 5 line).

### A41 — code-review-004 (Phase 5, reporting): decisions and corrections (2026-10-27)

**In plain words:** the Phase 5 code review found that the charts depended on the machine's own matplotlib settings. It also found two facts the harness must record, the machine's fingerprint and whether each model responds to its action lever, that had nowhere to go. And it found some sentences and checks that no test protected. The owner decided where the two facts go; the rest are fixes the spec should catch up with.

1. **The style starts from matplotlib's built-in defaults (reporting ADR-R1, §7, TC-RP7-02).** `style.apply_style` calls `matplotlib.rcdefaults()` before applying its own settings and pins `font.family` to "DejaVu Sans", the font matplotlib ships with. Before, a `matplotlibrc` in the current folder, the user's config folder or the system changed every chart's bytes, its font and even its size, while every test passed (they ran in one clean environment). A test now renders a whole run with a hostile settings file in the current folder and the config folder, and requires every SVG and PNG to be byte-identical. ADR-R1 should say the style starts from matplotlib's defaults, not just "a fixed style". One consequence: the wider font cannot place a 40-character task-name label on a three-panel fixture chart, so that chart is refused, not overprinted. Real task names are at most 11 characters.
2. **The runtime fingerprint goes in the manifest (amends A29 item 2), owner decision 2026-10-26.** `write_run(..., fingerprint)` takes `harness.fingerprint.runtime_fingerprint()` and writes it into `run-manifest.json` as `runtime_fingerprint`, beside `package_versions`. The envelope's `meta` stays judge §5's four fields. A29 item 2 ("in its envelope's meta") and reporting §6 ("the manifest is `meta`'s four fields plus `package_versions`") should both say so.
3. **Each model's action-response result is a sixth envelope field (MU-3; A26 items 4–5), owner decision 2026-10-26.** The envelope carries `action_response` (`action_blind`, `n_probes`, `n_responding`, `largest_change`, `tolerance`: `dataclasses.asdict` of `harness.action_response.ActionResponseResult`). The writer checks it for consistency, writes it into the verdict file, and the page prints one sentence per model:
   - a model that responds: how many probe pairs moved;
   - a baseline: "ignores its action lever, by construction … not a finding";
   - an action-blind fixture: "the instrument working, not a finding";
   - an action-blind real model: "Flagged (MU-3)".
   Judge §5's envelope (five keys) and reporting §5 should add the field, and TC-MU3-04 should say where the flag is shown.
4. **`wmj chart-preview` writes to `out-preview/`, never `out/`.** Its files had the same names as a real run's Chart 2, so a preview after `wmj run` silently replaced one of the run's charts, and one before made the writer refuse. It also refuses a folder holding a `run-manifest.json`. The implementation guide's P2-C05 text names `out/charts/lv-persistence-horizon.png` and should name `out-preview/`. `.gitignore` now lists `out.partial/` and `out-preview/`.
5. **Chart 1 cross-checks what it circles.** Each `is_exception` flag must agree with its dot (`outcome_distance > band_hi`), and `distance_unit` must be in stated sizes, as the axis says; otherwise the chart is refused. The caption says "dots above it are the misses, circled in red", so a disagreeing verdict cannot be drawn. The P5-C02 pin "drawn as-is, never re-derived" is amended. The judge decides both the same way, so real verdicts are unaffected. The verdict door could make the same check.
6. **Names:** a world, model, task or region name may contain a "." only inside it, never first (it would make a hidden file) or last (it would end a caption's sentence early).
7. **Display choices not yet recorded (A39 item 22):**
   - Chart 1's hedging note sits on its own second header line (§7 shows it appended to the strip);
   - Chart 3's sharpness strip has a `task …` line, then one region per line (the spec shows one line joined by "·");
   - Chart 1's file name is `{world}-{model}-exceptions-{task}-{region}-h{step}` (ADR-R5 shows `{chart}` only).
8. **Deferred to the design review (owner decision 2026-10-26):** an exact zero error at step ≥ 1 is accepted by the judge but refused by Chart 2's log axis, so the whole run writes nothing. The review decides between drawing zeros as a marked floor and refusing them at the door. No real model or baseline reaches exactly zero.
   *Settled by design-review-011 (A49 item 8, 2026-12-26): an exact-zero error is drawn at a marked floor on Chart 2's log axis, never refused (reporting ADR-R2).*
9. **For the design review (observations, not fixed):**
   - Chart 4 shows a trust horizon equal to the task's whole horizon exactly like a measured limit; the verdict does not say it is capped.
   - The page's methods note describes the ten-run check that P6 wires.
   - Line-end labels over about 30 characters clip at the figure edge.
   *Settled by design-review-011 (A49 item 8, 2026-12-26): the first point — a capped trust horizon is shown as "≥ N", from the verdict's new `capped` flag (judge ADR-J5, TC-JU7-03); the other two observations are not settled by A49.*

*Where recorded:* `code-review/code-review-004.html`; `REMEMBER.md` §3 (P6-C01 notes).

### A42 — P6-C01 owner decisions: model discovery and testing before the freeze (2026-10-27)

**In plain words:** two choices were needed before `wmj run` could be built. Where the code that finds every model file lives, and how to test a run without breaking the rule that the two real models are never evaluated before the pre-registration is frozen.

1. **Discovery lives in the harness (D7, amends cross-cutting ADR-003's discovery bullet; owner decision 2026-10-27).** `harness.trials` scans the `wmj.models` package with `pkgutil.iter_modules` and imports each module with `importlib.import_module`, so every module's `register()` runs; then it reads `registry.all_models()`. The models import-allowlist (TC-NF6-09) stays exactly as reviewed. ADR-003 says "`registry.all_models()` calls `importlib.invalidate_caches()` and then `pkgutil.iter_modules`"; it should say the harness does, and TC-MU9-01's graft through `wmj.models.__path__` still applies.
2. **`wmj run` refuses before the freeze; its tests never evaluate direct or ensemble (models §3 fifth residual risk; owner decision 2026-10-27).** The rule is that no evaluation-trial metric of either unrigged model is computed before the freeze. So `wmj run` calls `check_prereg` before anything else and refuses without a freeze. The tests drive the same orchestration code with a stand-in roster (the two baselines and the fixtures, at small sizes) injected for the test. Every listed test that needs the real models moves to P6-C03, after the freeze: TC-NF1-01/02 full scope, TC-MU2-02 full, the judged halves of TC-MU3-01/02/03, and TC-MU4-01 on a real run. One leak needs ruling out: the fixtures are "Model A plus one change", so evaluating a fixture also reveals much of direct's behaviour. The stand-in roster therefore uses fixtures built on a stand-in core, not the trained direct network, so nothing measured before the freeze describes the real direct model.


### A43 — P6-C01a: what the orchestration loop had to decide that the specs leave unsaid (2026-10-27)

**In plain words:** building the loop that runs every model on every world needed seven decisions the specs do not state outright. None edits a reviewed spec; item 6 was the owner's choice. Each is written down here for the next design review to confirm or correct.

1. **A rollout feeds the model its own guesses (amends cross-cutting ADR-004's `roll_out`, which says "one `predict_batch(states, actions)`" without saying which states).** Step 1 is predicted from the true start. Every later step is predicted from the model's previous guess (`mean`), with the trial's true kick for that step. The error bar recorded at step h is the one the model states for step h, from the state it was given. This is the only reading the one-step interface allows. It matches:
   - the requirements ("feeds its own guesses back into itself … small errors pile up");
   - the chart-preview producer (persistence holds the start constant);
   - the linear baseline's rule (current + (current − previous)).

   **Consequence to state at the review:** a model's error bar does not accumulate over steps unless the model itself makes it grow from the state it is fed. That is how the two unrigged models are built, and it is what the calibration and exception checks at the task horizon will see.
2. **`natural_cycle_length` is a world attribute.**
   - LV: `2π/√(αγ)` time units, the value worlds §4.1 declares, as `lv.NATURAL_CYCLE_LENGTH`.
   - Pendulum: `None`, worlds §4.2: "declared absent, not omitted".

   The worlds spec's protocol (§4.3) should list it.
3. **Test sizes.** `RunConfig` takes:
   - a shorter evaluation horizon; each task's horizon is then `min(task.horizon, H)`;
   - a shorter training horizon;
   - smaller climatology and divergence sizes.

   In production every default is the pinned value, and `min` changes nothing. The smallest trial count whose bands leave amber on both sides of green is 36, so the tests use 36.
4. **`preview.py` and `skeleton.py` now take their baselines from `trials.roster()`.** They used to import `wmj.models.baselines` directly, which TC-MU9-01(c) forbids. Their output is unchanged.
5. **TC-MU9-01(a) after D7.** `registry.all_models()` no longer discovers anything. Part (a) now checks that the registry holds the stub after the harness's roster function has run; part (b) checks the roster function itself. The test-cases document's wording of (a) should follow A42 item 1.

6. **The warm start (owner decision 2026-10-27; amends cross-cutting ADR-004 and models ADR-M1's rollout description).** With item 1's rule, a trial that begins at a freshly drawn state gives the linear baseline no previous state. Its first guess falls back to "nothing changes"; it is then fed its own guesses, so its line stays flat. Measured: its guess equalled persistence's at every step, and only its error bar differed. That is one guess with two error bars, not the two baselines MU-2 requires. The fix:
   - **Starts.** Each trial's point is still drawn from the region with `"eval-starts"`. The true world steps it once with no kick. Grading starts from the state after that step.
   - **Warm-up call.** Before the rollout, every model is shown that true step: one call from the drawn point with a zero action, whose answer is checked but not scored. A model without memory is unaffected. Linear gets a real direction, `start + (start − drawn point)`, and carries it on.
   - **MU-7.** Both the drawn point and the start must differ from every training start.
   - **Region labels.** The state axis is judged at the drawn point, the point the region's box was drawn for. The start is one small step from it.

   The next design review must ratify this before the freeze, because it changes what every evaluation trial is.
   *Settled by design-review-011 (A49 'Ratified', 2026-12-26): the warm start is ratified as written here (models ADR-M1, cross-cutting ADR-004).*

   **Two facts the review should see (review of P6-C01a, pass 2, measured at seed 11 and N = 200):**
   - **Some starts leave their box.** The quiet step carries a few starts just out of the box their point was drawn in:
     - predator–prey training region: 2 of 200;
     - pendulum training region: 1 of 200;
     - pendulum `out-large-action`: 4 of 200;
     - pendulum `out-near-inverted`: 2 of 200;
     - predator–prey `out-high-amplitude`: 24 of 200, all still far outside the training box.

     By the rule above they keep their drawn point's label. A model that checks the box itself, like `fx-brittle`, treats them as away from home. A 150-seed sweep found no state-floor failure from the warm step.
   - **The preview and skeleton are not warm-started.** Their one-step checks still reset the linear baseline before each single guess, so there its guess equals persistence's. Those are preview figures, not verdicts.

7. **A one-step error bar is graded many steps out (open owner decision D22; the owner chose on 2026-11-07 to leave it to the next design review, before the freeze).** Item 1's rule feeds each model its own guesses. But a model states its error bar for one step only, so over a long rollout its real error grows while the stated bar does not.

   Measured on the pendulum: `fx-honest-rough` round a perfect core, 36 trials, training region, share of quantities inside the stated 90% range:

   | Step | Inside the stated 90% range |
   |---|---|
   | 1 | 93% |
   | 10 | 49% |
   | 100 (the control task's graded step) | 10% |
   | 200 | 5% |

   Consequences:
   - TC-MU3-02 ("rougher but honest → calibration passes") cannot pass as written.
   - Unless their errors stay tiny, `direct` and `ensemble` will both look badly overconfident at the task horizon, which would blunt the calibration headline. This is related to D20 (which step calibration is measured at).

   Options for the review:
   - **(a) Trajectory sampling (the leading candidate).** Roll each trial out as a small cloud of guesses sampled from each step's stated distribution, and take the cloud's spread as the error bar at step h (Chua et al. 2018). The one-step interface is unchanged; the run costs several times more.
   - **(b) Re-anchor the honest fixture** to the graded step.
   - **(c) Amend TC-MU3-02 and disclose** that the check asks whether a one-step error bar stays valid over the whole horizon.
   *Settled by design-review-011 (A49 item 1, 2026-12-26): D22 — error bars are graded at step 1 only; options (a)–(c) were rejected (A49 item 1 gives why); and the graded step was the task horizon, not step 100 (A49's correction to this item).*

*Where recorded:* `build/prompts/P6-C01a.md`, `build/handovers/P6-C01a.md`, `REMEMBER.md` (Closed decisions; §2 D22).

### A44 — Outside evidence for the next design review: recent work on world-model uncertainty and auditing (2026-12-21)

**In plain words:** before building P6-C01b, the owner asked what has been published recently about world models that could help. Several 2026 papers bear directly on D22 (A43 item 7) and on the judge's design. They are recorded here as input for the design review. **Caveat:** arxiv.org and the conference sites were blocked from the build machine, so everything below comes from search-result summaries, not the papers themselves. Read the full papers before citing any number in a spec, the essay or a verdict.

1. **An independent audit of a real learned simulator found exactly D22's failure.** "Auditing a Learned Simulator for Legged Robots: The Robotic World Model on ANYmal D" (arXiv 2611.23118) and its companion "Right Ranking, Wrong Scale" (arXiv 2611.02699). As summarised:
   - The follow-up model's uncertainty is ensemble disagreement, the same method as our `ensemble`.
   - It ranked rollout errors well (Spearman +0.90 at 100 steps), but covered 4.6% of outcomes at one sigma against 68% for a calibrated estimate.
   - The spread had to be scaled up about 31× at 100 steps and 42× at 368 steps.
   - Training on the model's own rollouts beat one-step training at 368 steps.
   - One-step accuracy did not predict policy performance: 18 fine-tuned copies all predicted better one step ahead, yet 13 gave failing policies.
   - The audit was pre-registered.

   **For the review:**
   - Strong outside support for settling D22 before the freeze.
   - A candidate addition to the judge: report how well a model's stated error bar *ranks* its realised errors (a rank correlation between spread and error at the task step) beside coverage, so "ranks right, sizes wrong" is visible as such. It would be a new verdict field, so it needs the review: JU-4 and JU-5's blocks, and judge §5.
2. **One-step calibration does not carry over to multi-step rollouts (D22's options).**
   - "Learning to Be Uncertain: Pre-training World Models with Horizon-Calibrated Uncertainty" (Wan, Gan, Zhan; ICLR 2026): a training loss that makes uncertainty grow with horizon. That is a model-side remedy, not a judge change; our model recipes are pre-registered.
   - SJEPA (arXiv 2608.04060): judge one-step and multi-step calibration separately.
   - "Uncertainty Quantification via Invariant-Measure Conformal Prediction" (arXiv 2606.31607): extends one-step conformal calibration to recursive prediction with a Lipschitz error-propagation bound.
   - "Gibbs Variational Last Layers for Long-Horizon Dynamics Learning" (arXiv 2611.02891): strong one-step accuracy does not imply stable rollouts.
   - These sit beside D22's option (a), trajectory sampling (Chua et al. 2018).
3. **Ranking right is not the same as being trustworthy.** "World Models Need Not Be Right to Rank Policies Right: Relative Bounds and Audit Limits" (Ariq and Ahmad, arXiv 2611.01139): rankings stayed strong at horizon 500 (Kendall τ 0.962 / 0.800), but paired audit-error correlations were 0.007 / 0.090. This supports Chart 4's premise that ordinary error and the judge can disagree.
4. **Calibration depends on the actions fed.** "Calibrated for Which Policy? Conformal Uncertainty for Fixed World Models Under Intervention" (arXiv 2610.35877). Relevant to the `out-large-action` region and to MU-3.
5. **Governance and the essay (public sources, NF-4-safe).**
   - Stanford HAI, "The World Model and Spatial Intelligence Era: Governing AI Beyond Language": no existing benchmark gives policymakers an adequate basis to judge a world model for safety-critical use; it calls for public capacity to evaluate independently.
   - "Towards Safe World Models: Risks, Defenses, and Evaluation" (arXiv 2610.13372): independent evaluation oracles, version approval, rollback authority, incident reporting.

   Both support the essay's institutional thesis. Whether to cite them is the owner's call (essay items, REMEMBER §2).
6. **No change to the build.** None of these changes P6-C01a's code or P6-C01b's scope. They are evidence and options for the design review that must precede the freeze.

*Where recorded:* this entry; `REMEMBER.md` (D22 row; Before P6-C03).

### A45 — P6-C01b: what the commands had to decide (2026-12-21)

**In plain words:** building `wmj run`, `wmj verify` and `wmj list-models` needed eight decisions the specs leave open. One is the owner's. None edits a reviewed spec; the next design review should confirm them.

1. **The run seed is pre-registered (owner decision 2026-12-21).** `prereg/recipe.md` gains `run_seed: 20260825`. This is an open revision before the freeze, and the value is the one the project has always used. `wmj run` reads it from the certified recipe bytes and has no `--seed` option. Without this, the seed lived only in code, and a run could be repeated under many seeds and the luckiest published, which is the tuning MU-6 forbids. `parse_run_seed` lives in `harness.prereg`. `check_prereg` does not require the line, so its existing behaviour is unchanged; `wmj run` refuses without it.
2. **Certification in two stages (amends models ADR-M5's call shape, not its rules).** Classifying a model as unrigged needs its instance, and building `direct` or `ensemble` trains it. So:
   - **Stage 1**, `certify_prereg`, runs before anything else and needs no model: the files, the freeze, the ordering, the world constants and the margin. It returns the freeze SHA and the exact verified bytes.
   - **Stage 2**, `check_model_entry`, checks each model's own entry after it is built and before it is run, through the loop's new `admit` hook.

   `check_prereg` is now the two stages composed, with the same signature and behaviour; its 184 tests pass unchanged. `run_trials` refuses the discovered roster without an `admit` hook.

   **Disclosed:** because stage 2 needs the instance, a model whose entry is missing is refused only when its turn comes. Models sort by name, so earlier unrigged models may already have been built and run on the first world. This is never before the freeze (stage 1 comes first); it is wasted work, not a leak.
3. **The verified bytes are the only source.** The recipe counts (`parse_training_recipe`, a new from-text twin of `read_training_recipe`), the thresholds, the margin and the seed are all parsed from the bytes `certify_prereg` checked (P3-C10 residual 6, closed). **Limit, stated (review pass 5):**
   - "Only source" covers the recipe counts, thresholds, margin and seed, plus the four world kick keys checked at run time.
   - The training hyperparameters the models hold as code constants (`EPOCHS`, `BATCH_SIZE`, `BETA_NLL`, the learning rates, `ENSEMBLE_MEMBERS`, `SUFFICIENCY_TOLERANCE`) mirror the recipe. They are kept in line with it only by the unit drift tests (backlog A16 item 2), not checked by `wmj run`.
   - A code edit after the freeze, made without running the tests, would be used silently.
   - For the review: extend the run-time check to these keys.
4. **`published/` and what `verify` compares (amends reporting §3).**
   - **Location.** The spec says `verify` "byte-compares `out/verdicts/` and `run-manifest.json` against the committed published copies" without saying where they live. They are `published/verdicts/*.json` and `published/run-manifest.json`, committed after the real run (P6-C03).
   - **Fresh run.** `verify` writes its own run into a new temporary folder and never writes into `published/` or `out/`.
   - **The manifest.** The owner's 2026-10-26 decision put the runtime fingerprint into the manifest (A41 item 2), so a byte comparison of the whole manifest would fail on any other machine even when every verdict matches. The fingerprint is therefore set aside; everything else in the manifest is compared through the canonical serializer, and a different fingerprint is reported as a note.
   - **The result.** Verdict files are compared byte for byte, and missing, extra and changed files are each named. Exit code 0 means identical, 1 means a difference or a refusal.
5. **`wmj list-models`** prints the roster names, sorted, one per line, and builds nothing (TC-MU9-03).
6. **The skeleton writes to `out-skeleton/0.json`.** The writer refuses a non-empty `out/`, so a skeleton run used to block a real one. Plain `wmj run`, which used to fall through to an argparse error, is now the real run and refuses with exit 1 outside a frozen repository; the code-review-001 I5 test is rewritten to that.

7. **Line endings and the published run.** `.gitattributes` gains `published/** -text`, the same reason as `prereg/* -text`: a Windows checkout with `core.autocrlf=true` would otherwise rewrite the published files, and `verify` would report false differences.
8. **Spec text to correct at the review.** `specs/implementation-guide.md` and older handovers still name the skeleton's output `out/wmj-skeleton/0.json`; it is now `out-skeleton/0.json` (item 6). Reporting §3's "byte-compares `run-manifest.json`" should read as item 4 describes.

*Where recorded:* `build/prompts/P6-C01b.md`, `build/handovers/P6-C01b.md`.

### A46 — Phase 6 wiring audit (P6-C01a and P6-C01b): passed; rows to correct and add (2026-12-22)

**In plain words:** at the end of each phase the wiring table in the implementation guide is checked against the code. The test is that the real command actually imports and calls each module, not that a chunk says it does. Phase 6's seams are all in place, and every module in the code is reached from `python -m wmj`, except two that are meant to run only at pre-registration time. Some rows of the table name the wrong file or are missing; the table is a reviewed spec, so the corrections are listed here for the design review.

1. **Verified by grep (41 checks, script kept in the session record; all pass):**
   - **`wmj run` and `wmj verify`** (harness.cli → `harness.run`):
     - `run.judged_run` and `run.verify` are called from the CLI, and `list-models` calls `trials.roster`;
     - `judged_run` calls `certify_prereg`, `check_out_dir`, `trials.run_trials` (with `check_model_entry` as `admit`), `write_run`, `runtime_fingerprint` and `canonical_serialize`.
   - **`harness.trials`**:
     - discovery through `pkgutil.iter_modules(wmj.models.__path__)` and `registry.all_models()`;
     - `lv.WORLD` and `pendulum.WORLD`;
     - `build_divergence_artefact`, `sample_region_starts`, `label_trial`, `check_action_response`, `seeded_kick_sequences` (which calls `worlds.actions.kick_sequence`);
     - `build_training_data`, `assert_eval_starts_disjoint` (×2), `build_climatology_table`, `measure_invariant_bins`, `judge_tables`;
     - `World.transition_batch` and `Model.predict_batch`;
     - every judge block (`compute_skill`, `compute_error_vs_horizon`, `compute_calibration`, `compute_sharpness`, `compute_exceptions_and_trials`, `compute_climatology`, `compute_trust_horizons`) and `assemble_verdict`.
   - **`models.fixtures`** reaches the run through discovery, like every model.
2. **Inverse audit, every built module reached.** A static walk of the import graph from `wmj.__main__`, plus the models package that discovery imports, reaches 61 of the 63 modules under `src/wmj`. A dynamic check agrees: `cli.main(["list-models"])` loads 60, the entry file itself being the one not loaded that way. The two not reached are build-time tools by design and should be listed as such (the project has no `.module-allowlist`; this entry is that record):
   - `harness.derive_thresholds`: run once, by hand (`python -m wmj.harness.derive_thresholds`), at pre-registration, to write `prereg/thresholds.json`. The run reads the frozen file, never this module.
   - `harness.sufficiency`: the pre-registered training-size test (D18), run before the freeze.
3. **Rows to correct:**
   - "`harness.check_prereg`": the module is `harness/prereg.py`. `wmj run` uses its two stages, `certify_prereg` and `check_model_entry` (A45 item 2), not `check_prereg` itself.
   - "`wmj.models.registry` … `tests/gates/test_registry_isolation.py`": the test is `tests/unit/harness/test_roster.py` (TC-MU9-01/02), with TC-MU9-03 in `test_run_command.py`. Discovery lives in `harness.trials` (D7, A42 item 1).
   - "`wmj run` … wiring chunk P6-C01": it was built as P6-C01a (the loop) and P6-C01b (the commands).
4. **Rows to add:**
   - `harness.run` (producer), consumed by `harness.cli` (`run`, `verify`), P6-C01b;
   - `reporting.writer.check_out_dir`, consumed by `harness.run` before the run, P6-C01b;
   - `harness.training`, `harness.kicks`, `harness.climatology`, `harness.regions`, `harness.action_response`, consumed by `harness.trials`, P6-C01a;
   - `harness.fingerprint`, consumed by `harness.run`, P6-C01b.

   These join the rows already owed from earlier phases (A27, A38, A40).
5. **The module-audit script** (`gvm-build/scripts/_module_audit.py`) looks for `scripts/_shared/*.py`, which this project does not have. As at Phases 3–5, it does not apply. The import-graph walk above is a stronger form of the same check.

*Where recorded:* `REMEMBER.md` §3 (Phase 6 line).

### A47 — P6-C02a: the confidentiality scan, its hooks and the startup gates (2026-12-26)

**In plain words:** building the check that keeps the author's professional context out of this public repository (NF-4) needed five decisions. Two are the owner's. None edits a reviewed spec; the next design review should confirm them.

1. **The private terms can live in the cloud, not only in a local file (owner concern 2026-12-23: nothing should depend on the owner's own machine).** The scan reads the union of two sources:
   - the spec's git-ignored `src/wmj/harness/confidentiality_terms.local.txt`;
   - the environment variable `WMJ_CONFIDENTIALITY_TERMS`, kept in the owner's private cloud-environment settings (environment "world-model-judge"), with the terms on one line separated by semicolons (item 6: the settings field may not keep line breaks).

   Neither source is ever in the repository. A term shorter than 3 characters is refused, because it would match almost everything. Reports name the place, never the matched text, so a report cannot leak a term.
2. **Generic patterns:** internal-network hostnames ending in `.corp`, `.intranet` or `.lan`.
   - `.internal` is left out, because it matches ordinary Python module paths in the vendored skills (`myapp.internal.X`).
   - The three kept match nothing in any file or object of the real repository (checked 2026-12-23, and pinned by a test).
3. **A sceptic can run `verify` without the owner's private list.** The startup gates in `wmj run` and `wmj verify` always run the full scan:
   - every tracked file;
   - every commit message, the reflog's included;
   - every object, via `git cat-file --batch-all-objects --batch`, parsed by git's own size headers.

   They use whatever terms are configured, and say which they used. Only the commit hooks require terms, as the spec says. The gates also require `core.hooksPath` to be `.githooks`, with both hooks present, and report every problem together.
4. **Two hooks, not one.** The spec names `pre-commit`. A pre-commit hook cannot see the commit message, so `commit-msg` is added. Staged content needs no separate pass: `git add` has already stored it as objects, which the scan reads.
5. **Committing before the owner's terms are loaded (owner decision 2026-12-26).**
   - The hook correctly refuses every commit while no term is configured, which blocked the build session's own commits.
   - The owner will add `WMJ_CONFIDENTIALITY_TERMS` to the cloud environment; it takes effect from the next session.
   - Until then, the session commits with `--no-verify`, but only after running the full scan itself (generic patterns, every file, message and object, and the commit message) and finding it clean. Each such commit says so in its message.
   - This is the spec's own disclosed residual (`--no-verify` reaches the remote unscanned by the hook), made explicit and narrowed by the manual scan.

6. **Changes from review pass 1:**
   - **How terms are entered.** Terms may be separated by semicolons, line breaks or a typed `\n`. Surrounding quotes and a byte-order mark are ignored. Every check prints how many terms it loaded. The owner's instruction (D23) now says one line, semicolons: the settings field may not keep line breaks, and the documentation does not say it does.
   - **Nothing found is printed.** Any term inside a file, branch or tag name is withheld from the report.
   - **How terms are matched:** case, NFC accents, and runs of whitespace (a name wrapped across lines) are treated alike. A term of 3–4 characters must be a whole word.
   - **What is read:**
     - signatures on commits and tags are skipped, because random letters would otherwise block every commit by chance;
     - trees are read for their names only;
     - branch and tag names are scanned;
     - the pre-commit hook scans the author and committer identity;
     - the commit-msg hook scans the whole message, comment lines included;
     - a third hook, `pre-merge-commit`, covers merges.
   - **Remedy and fail-closed.** A match only in an unreachable object is marked as such, with the command that removes it. Any fault in a hook stops the commit. The startup gates also refuse a hook that git cannot run.
   - **Pass 2:**
     - Comments are dropped before semicolons split a line, so the template loads no term.
     - A space in a term also matches `-`, `_`, `.` or nothing, so "zorba quix" finds `zorba-quix` and `zorbaquix`.
     - A short term must not have a letter beside it, but `ZQX_TEAM` and `zqx2` count.
     - The committer is checked on its own.
     - Signatures inside `mergetag` headers are skipped.
     - Stashes and staged files are no longer called leftovers. A match kept only by a reflog gets its own cleanup command, with a warning that it deletes every stash.
   - **Pass 3:**
     - Git hashes, short hex ids and colour codes (runs of 6 or more hex digits with a digit in them, and `#` codes) are not words, and commit and tag hash headers are dropped.
       - Before this, 90 in 100 random three-letter terms made only of the letters a–f would have refused this repository permanently. Now 23 in 200 do, and those are real words in the text (`add`, `def`, `cdf`).
     - Terms that overlap (`zorba` and `zorbaquix`) are masked by merged spans, so no part of the longer one shows. A name the patterns cannot mask (ß against ss) is withheld whole.
     - Hostnames in names are masked, the whole dotted name.
     - The gate's hooks-path message and every error message pass through the same masking. If the terms cannot be read, only a summary is shown.
     - A term written with `-`, `_` or `.` is loosened like one written with spaces.
     - Tree names are joined so that two neighbouring names never make one term.
   - **Pass 4:**
     - Hex runs are no longer deleted before matching. A match is ignored only when it lies strictly inside a longer hex run (a hash, hex id or colour code), so a term that is the whole token still counts: a numeric cost-centre code, a staff id, a `#channel`, an all-hex word like "facade".
       - Measured: 11 in 100 random three-letter a–f terms refuse this repository, every one a real word in its text.
       - The full scan of the real repository takes about 5.5 s with three terms.
     - Curly apostrophes, Unicode dashes and non-breaking spaces fold to their plain forms.
     - An unusable term explains itself, since its own message holds no term.
     - An inline ` # note` is not part of a term.
     - A term with no letter or digit is refused.
     - Hook faults are tested to never print a term.
   - **Pass 5:** the term list is split on semicolons before notes are removed, and a `#` starts a note only when a space or the end follows it. So a channel name (`#team-chan`) or `Desk #4` is a term, and a note after one term (`Acme # employer; Team X`) can never swallow the next.
7. **Disclosed, not closed:**
   - text inside compressed files (zip, docx, PNG data) and in encodings other than UTF-8;
   - Turkish dotless-i case folding;
   - rebases, cherry-picks, `git revert` and `git am`, which run no pre-commit hook (caught at the next `wmj run`);
   - a short term (3–4 letters) that is also an ordinary word in this repository's text or code (`add`, `def`) refuses, correctly, wherever that word appears; choose such a term only in a longer form;
   - the two-word gap also crosses a sentence end ("risk. Models" matches `risk models`) and joins split words ("over sight"), so a two-word term made of common words can refuse; the report shows where;
   - a repository path that itself contains a term may appear in an error message from git.
   - a name split by quote or comment markers across lines (`# Zorba` / `# Quix`), or joined by an HTML entity;
   - a `-m` message that itself contains git's scissors line is read only up to it (the next `wmj run` reads it all).
   - an annotated tag's message is checked only at the next `wmj run`, since no hook runs when a tag is made;
   - in a partial (`--filter=blob:none`) clone the gates refuse with git's "lazy fetching disabled" error; use a full clone, as the README will say;
   - spellings with `/`, `&`, `%20`, a soft hyphen or a zero-width space between or inside the words of a term are not matched;
   - binary files: none is tracked today, but a committed PNG or zip could contain a short term's letters by chance and refuse permanently (measured: 18 of 100 random three-letter terms match 1 MB of random bytes);
   - a comma is not a separator (names may contain one: "Acme, Inc."), so `a,b` is one term; Markdown emphasis or escapes inside a name (`**Zorba** Quix`, `zorba\_quix`) are not removed.

*Where recorded:* `build/prompts/P6-C02a.md`, `build/handovers/P6-C02a.md`, `REMEMBER.md` (§2 and §4).

### A48 — P6-C02b: the spec pages, the dependency gate and the README (2026-12-26)

**In plain words:** three pieces of honesty about the project itself. The published HTML pages of the specifications are now made from their Markdown and fingerprinted. The dependency promise is checked against the real files. The README says only what the code does. Building them needed these decisions; none edits a reviewed spec.

1. **The generator (`wmj.harness.docs`) uses the standard library only.**
   - It renders exactly the Markdown the documents use, and escapes everything: raw HTML in the Markdown is shown as text.
   - It stamps each page with `<!-- generated-from: {path}.md sha256:{hash} -->` on the line after the doctype.
   - The eight hand-made, stale pages (each carried a "this page is stale" banner) were replaced by generated ones.
   - The page style is the judge spec's former style block, now `docs_style.css`.
2. **What the check requires.**
   - Every Markdown file in `specs/` and `requirements/` must have its page beside it, byte for byte what the generator makes. Bytes are compared, so line endings count.
   - Finding no Markdown at all is refused, not passed.
   - The check finds the repository root itself. A removed specification removes both files.
3. **Where the check runs.**
   - As tests (TC-NF5-02) and as `python -m wmj.harness.docs --check`.
   - In the `pre-commit` and `pre-merge-commit` hooks, as `--check --staged`, which reads both files as staged for the commit. A Markdown change committed without its page is refused, and an unstaged edit does not block an unrelated commit.
   - The spec says "pre-commit/CI"; there is no CI here.
4. **Tables.**
   - A cell wall is a `|` with a space on each side, as every table here is written. If that does not give the header's number of cells, every `|` is a wall.
   - `\|` is a literal bar. A row that fits neither reading is refused, never guessed.
   - **Spec correction for the review:** `specs/worlds.md` line 181 (the `dp-planning` row) has bare bars in `|θ₁|`. The generator renders it correctly by the rule above, but standard Markdown tools split the row. Write it `\|θ₁\|`, or as "the absolute value of θ₁".
5. **Lost from a hand-made page.** The old `specs/architecture-overview.html` held an inline SVG container diagram that its Markdown does not have; the generated page shows the Markdown's text diagram instead. If the drawing matters, the review should add it to the Markdown as an image file.
6. **The dependency gate (TC-NF3-01).**
   - `pyproject.toml` names exactly numpy and matplotlib to run and pytest to test, with no other optional group and no PEP 735 dependency groups.
   - `requirements.lock` holds exactly those and everything they need on this machine. Environment markers are evaluated with `packaging`, which is itself in the lock, so the lock is both clean and complete.
   - A required package that is not installed fails loudly.
7. **The README.**
   - It is rewritten for today: built and not yet run; the two commands; why both refuse before the freeze and the publication; what a person needs; reproducibility, exactly; confidentiality and the run-before-push habit.
   - `wmj run` and `wmj verify` now print "startup checks passed — …", naming the terms the scan used, before any later refusal. So the habit has a visible signal today.
   - Its claims are pinned by tests that read the README and parse every command it gives.
8. **Changes from review pass 2:**
   - A Markdown file that is not UTF-8, or a table row that fits no reading, is refused naming the file. `--write` and `--check` refuse in words on a file they cannot read.
   - The staged check refuses while the generator (`docs.py`, `docs_style.css`) has unstaged changes, because the pages must be checked with the generator being committed. An untracked draft in `specs/` does not block a commit.
   - A fence line with words after its language is still a fence.
   - The README's command table says the run manifest is compared with its machine description aside.
   - The "startup checks passed" line is tested through the command entry point.
9. **Changes from review pass 3:**
   - A page in `specs/` or `requirements/` with no Markdown behind it is refused, in both modes. This covers a stray hand-made page and a page left behind when its specification is removed. The essay, `requirements/wordsareamenu.html`, is the one allowed hand-made page, and the README says so.
   - The README says the hooks cover ordinary commits and merges; a rebase, cherry-pick, revert, `git am` or `--no-verify` skips them.
   - A new gate (`tests/gates/test_third_party_imports.py`) reads every `import` in `src/` and `tests/` and refuses any library outside the budget: numpy and matplotlib for the code, plus pytest and packaging for the tests. So a library that arrives only because matplotlib needs it cannot be used unnoticed.
   - A Markdown file containing a NUL character is refused naming the file.
10. **Changes from review pass 4:**
   - The staged check reads the exact tree the commit will hold (`git write-tree`), so a draft marked only with `git add -N` does not block an unrelated commit.
   - A file name that is not UTF-8 is refused in words in both modes, never with a raw traceback.
   - The import gate allows `mpl_toolkits`, which ships inside matplotlib.
   - Still disclosed: the import gate reads `import` statements only, not `importlib.import_module`. Orphan pages are looked for only directly in `specs/` and `requirements/`, and only with the `.html` ending.
11. **Not handled, disclosed here** (none occurs in today's documents unless noted):
   - backslash escapes other than `\|` show their backslash; `__init__` outside code becomes emphasis;
   - URLs with parentheses are cut short, and `javascript:` links are not refused;
   - fences inside numbered list items, four-backtick and `~~~` fences;
   - lazy block-quote lines, trailing double-space line breaks, tables without a leading pipe;
   - `implementation-guide.html` scrolls sideways on narrow screens.

*Where recorded:* `build/prompts/P6-C02b.md`, `build/handovers/P6-C02b.md`.

### A49 — Design review Round 11: rulings and the corrections to apply before the freeze (2026-12-26)

**In plain words:** the pre-freeze design review read A16–A48 and the open decisions. Its main finding: a model states an error bar for one step ahead, but the judge was grading that bar 700 or 5,000 steps later, so every model, even an honest one, would fail. The owner decided every finding: all are to be fixed as recommended. Nothing below is applied yet. The freeze waits until these are built, checked by a fresh reviewer, and the conditions at the end hold. Report: `design-review/design-review-011.html`.

**Ratified:** A16–A48 as recorded, with the corrections below; the warm start (A43 item 6); D8 (tripwire plus byte-identity, no sandbox; A37's residual list written into the specs).

**Correction to A43 item 7 and REMEMBER D22:** the graded step was not "step 100". The graded steps are the task horizons, 700 (predator–prey) and 5,000 (pendulum; 4,750 where a switch step exists). Measured by seven reviewers on `fx-honest-rough` round a perfect core: inside its stated 90% region about 94–96% at step 1 and 0–1% at the graded step.

**Owner decisions and the work they create:**
1. **D22, step 1 only.** Calibration, sharpness, the hedge flag and exceptions are graded at h = 1, the only step a MU-1 model states a range for. The error curve, trust horizons and climatology agreement keep the free-running rollout. Text: judge ADR-J2/J3 "at step 1, the only step for which a model has stated a range (MU-1: the next state)"; ADR-J4 "h = 1"; the §5 block×axis table; reporting ADR-R2 (Chart 1 and Chart 3 panels are identical across tasks; say so). A new JU-10 sentence: "Error bars are graded one step ahead only. How uncertainty should grow over a long forecast is not tested; long forecasts are graded on the best guess alone." (final wording, 2026-12-26: judge ADR-J7, sentence 11) TC-JU4-01, TC-MU3-01/02 "evaluated one step ahead"; TC-MU3-02 adds "wrapped round a core whose own one-step bar is honest". Rejected options and why: trajectory sampling (measured: the honest fixture then misses 0–7 of 200, red on the low side; the verdict depends on a noise rule the harness chooses; the ensemble's member-per-particle propagation cannot be expressed through MU-1; 15 minutes to hours of runtime); re-anchoring the fixture (a model has no step index); keep and disclose (every model red).
2. **D20 closed by 1.** `calibration` and `sharpness` entries gain `horizon_step` (always 1); exceptions already carry it. One name per fact: not `evaluation_step`. Chart 3 labels the step.
3. **The action-axis region.** Every evaluation trial in an action-axis region gets an out-of-range kick at step 1, its size and sign taken from that step's existing draws (no new random numbers). Measured today: 3 of 200 (predator–prey) and 0 of 200 (pendulum) such trials have one at step 1, and `fx-brittle` scores green there. Text: worlds ADR-W2/W4; test that 100% of that region's trials have |u₁| > umax and that `fx-brittle` is red there. Closes A17 item 3 (D16).
4. **MU-5, publish and mark.** `wmj run` computes the two skill differences per task, region and baseline. A cell at or beyond the margin is published unchanged and marked "not accuracy-matched; the headline comparison is not claimed here". No recipe change, no re-run. The comparison is strict (`<`), as the recipe says "less than" (the code today uses `<=`). Scope stays per task and region, as MU-5 says. Text: recipe.md, prediction.md (dated note), models ADR-M3 line 215, TC-MU5-01.
5. **Code lock, allow but list.** `wmj run` refuses uncommitted or untracked code under `src/`, `pyproject.toml` or `requirements.lock`; the manifest records the code commit; every `src/` file changed since the freeze commit is listed in the manifest and on the results page. A new "Measurement definitions" section in `recipe.md` pins, as machine-read keys checked against the code at run time: the warm start, the rollout rule (own guesses), the graded step, N = 200 trials, the climatology tables (50 × 20,000, 16 bins, per region), 64 divergence starts, the action-response tolerance (1e-9) and probes, task tolerances and horizons, region boxes; plus the training constants of A45 item 3.
6. **D21, add a movement check.** `agrees` = mean |z| within the mark **and** the forecast moves like the truth (activity: median over trials of forecast step length ÷ true step length in the window, at or above a mark). The mark is set from a written no-model recipe, committed before measuring, as D21's was. Measured by two reviewers: truth 1.00, a perfect-dynamics forecast that has lost the path 0.96–1.05, frozen 0.00. An energy-level check was rejected: an honest model that has lost the path gets energy error 0.41–0.43 under kicks. Sentence 10 is rewritten: the test catches freezing, still not a 10% energy error.
7. **Freeze safeguards.** (a) D23 closed before the freeze, and `wmj run` refuses with zero private terms; (b) `wmj run` requires the freeze commit to be on GitHub (reachable from `origin`), with a disclosure that history before the push is the owner's; (c) a pre-push confidentiality hook; (d) a publication rule: the first completed run on the named reference environment is the published one; `OPENBLAS_*`/`NPY_*` overrides are refused; the environment is recorded in the manifest.
8. **The rest, as recommended:**
   - `prediction.md` gets a dated note: calibration (step 1) and trust horizon (best guess only) are separate claims, each judged on its own; the "longer horizons where one-step errors compound" clause is no longer graded; the D19 look already bears on the in-region step-1 result.
   - `fx-brittle` decides home or away once per trial, at the drawn point (the warm-up call), and still checks the action each step (models ADR-M4).
   - One apply-the-backlog pass, with the reviewers' wordings: judge.md:231-235 and :255 (`is_exception[i] == (outcome_distance[i] > band_hi[i])`, computed once); reporting.md:67, :85, ADR-R3; every "seven" disclosures (code has ten, eleven after item 1); judge.md:272 (`harness/results.py` does not exist); judge.md:129 (the 200,000-step reference); models.md:213 (M = 100,000); the ADR-004 pseudocode; mark superseded backlog items; settle the either/or items (A19.1 optional-with-refusal; A36.5 open edges written as `null`; A37.6 disclose all, rig none; A41.8 draw zeros at a marked floor; A41.9 show a capped horizon as "≥ N").
   - P6-C03 gets an ordered checklist: run, publish verdicts, manifest, `results.html` and charts to `published/`, verify, write `published/outcome.md`; after the freeze `prereg/` never changes, a logged crash fix that alters no measurement is allowed, a failing result is published and disclosed. Its test list names TC-NF1-01/02, TC-MU2-02, the judged halves of TC-MU3-01/02/03, TC-MU4-01, TC-RP7-01 and TC-NF2-01.
   - ADR-J6 rewritten with measured figures (estimate today about 500–580 s of 600); the whole run timed with real-size stand-ins before the freeze; over budget is reported, not an abort.
   - Requirements v1.5: RP-1 reworded to what Chart 1 now draws (each outcome's distance in the model's own stated sizes against the edge of its 90% region); NF-1 "on the same CPU family and library build".
   - TC-JU8-02 "exactly 90%-calibrated" (as written, a 95% model lands in the green band only 30% of the time).
   - `wmj verify` also byte-compares the published `results.html`, captions and SVG charts (PNG excluded).
   - A JU-10 sentence and a Chart 3 caption note: a "familiar region" run starts inside the training region and may leave it later.

**The freeze may be made only when:** (1) items 1–8 are applied and pass an independent fresh-context fix-check; (2) the D21 movement mark is measured from its committed recipe; (3) the TC-MU3 judged halves pass at step 1 on a perfect stand-in core (corrected 2026-12-26 by the A49 fix-check: an honest, not a perfect, stand-in core — the true next state plus seeded Gaussian noise of exactly the core's stated spread, so the core's one-step bar is honest by construction; a zero-error core cannot be used: round it `fx-overconfident` never misses and `fx-honest-rough`'s bar is √5/2 times too wide) *(and, added 2026-12-26 by the A49 fix-check pass 2: the stand-in core's stated spread is fixed in advance at 1e-4 × the world's `scale` in every quantity, in both worlds — an order of magnitude below the smallest one-step movement of the true world measured before any judging (median one-step movement as RMS ÷ scale: predator–prey training 0.0055; pendulum training 0.00068, `out-near-inverted` 0.0012, `out-large-action` ≈ 0.12; 18th percentile 0.00036 at the smallest), so that `fx-brittle`'s "nothing changes" answer cannot pass as honest at step 1; it is recorded in the P6-C02c handover with that measurement and is never changed after a judged result is seen)*; (4) the whole run is timed end to end with real-size stand-ins; (5) D23 is closed and the full scan passes with the private terms loaded.

*Where recorded:* `design-review/design-review-011.html`, `reviews/calibration.md` (Round 11).

**Settled while applying A49 to the documents (2026-12-26):**
- **Publication layout.** `out/captions/` is published too (the captions live there, not in `out/charts/`), so `published/` holds `verdicts/`, `run-manifest.json`, `results.html`, `charts/` and `captions/`.
- **`wmj verify` and the code commit (decided for P6-C02d).** The commit that publishes the results is later than the run's `code_commit`, so a re-run from it would differ on `code_commit` and `changed_since_freeze`. Verify sets those two fields aside in the byte comparison, as it does the machine description, and checks instead that the tracked content of `src/`, `pyproject.toml` and `requirements.lock` at the checkout equals that at the published `code_commit`. A difference is reported, never ignored. *(Added 2026-12-26 by the A49 fix-check: the set-aside covers the lines of `results.html` that print `code_commit` and `changed_since_freeze` too, not only `run-manifest.json`.)* *(Corrected 2026-12-26 by the A49 fix-check pass 3: on `results.html` it is the marked block that prints those two fields, delimited so `wmj verify` can set it aside exactly, not loose "lines".)*
- **Overrides refused.** `OPENBLAS_CORETYPE` and any `NPY_*`; not `OPENBLAS_NUM_THREADS`, which the entry point itself pins to 1.
- **The changed-file list** covers `src/`, `pyproject.toml` and `requirements.lock` (wider than item 5's "src/").
- **The roster check** is made once the models are built (classifying a model needs its instance, A45 item 2), before any evaluation trial is rolled out.
- **Open for P6-C02c: the `fx-brittle` latch and the `stateless` flag.** A per-trial latch is memory, which `stateless` forbids. Options: declare `fx-brittle` stateful (rolled out per trial; slower against a tight runtime budget), or keep it batched with a per-row latch set by the first call after `reset()`, with the model contract saying row i is the same trial in every call. P6-C02c measures the cost and chooses; the choice is recorded in its handover and ADR-M4. *(Corrected 2026-12-26 by the A49 fix-check: the choice is recorded in P6-C02c's handover and in this backlog for the next design review, not written into ADR-M4 mid-build — the standing rule never to edit a reviewed spec to match code mid-build.)*
- **Runtime.** ADR-J6's estimate is ≈ 550–580 s (the sum of the separately timed parts), not 500–580. *(Corrected 2026-12-26 by the A49 fix-check: the training row is ≈ 356–366 s, not 366 s — one measured run took 356 s, `build/measurements/p3-c04-model-b-real-run.md` — so the sum is ≈ 536–580 s.)* *(Corrected 2026-12-26 by the A49 fix-check pass 2: only two of the three rows are timed; the evaluation row, ≈ 50–84 s, is not timed — it is the remainder of the estimate, and is timed for real at P6-C02d's end-to-end timing, freeze condition 4; judge ADR-J6, models ADR-M1.)*
- **Open for P6-C02c: the hedge flag at step 1** *(added 2026-12-26 by the A49 fix-check)*. `sharpness_hedge_threshold` is one scale-width; at step 1 the flag can fire only for widths near the state's whole magnitude, so it is close to inert (a hedging model still lands red on the low side through its band). P6-C02c measures it and either re-derives the threshold for step 1 openly before the freeze or adds the disclosure.
- **Open risk for the real core (check at P6-C02c).** On the real `direct` core, `fx-brittle` can land red at step 1 only where the world's one-step movement is large against `direct`'s stated one-step spread. P6-C02c measures `direct`'s held-out one-step error on training data (a training-region measurement, permitted before the freeze) against each away region's one-step movement; if `fx-brittle` could not fail in some region, that goes to the owner before the freeze — it is never fixed by retuning the fixture after a judged result. *(Added 2026-12-26 by the A49 fix-check pass 2.)*
- **The step-1 kick applies to the benchmark kicks too** *(ruled 2026-12-26 at the A49 fix-check pass 2)*. In each action-axis region, benchmark start `i`'s step-1 kick is forced out of range by the same formula as the evaluation trials (worlds ADR-W2), from that start's own `benchmark-kicks` draws; its twin gets the same sequence. Applied so like is compared with like (the R10-P6 principle); the divergence curves of action-axis regions will change, a truth-only measurement made before any model is judged. Text: worlds ADR-W2/W3, cross-cutting ADR-004, the guide's P6-C02c, TC-MU3-05 (d).
- JU-10 sentence 12 reworded (2026-12-26, fix-check pass 1): 'by where it starts' → 'by the point it is drawn from', because the state axis is labelled at the drawn point (`trials.py` label_trial on the warm-up draw).
- **A `reference_environment` mismatch refuses `wmj run`, never `wmj verify`** *(ruled 2026-12-26 at the A49 fix-check pass 3)*. `wmj run` refuses to start, before any model is built, when any of the five runtime-fingerprint fields (`platform`, `cpu_features`, `python`, `numpy`, `blas`) differs from the recipe's `reference_environment`, naming each differing field; so the only `wmj run` that can complete is one on the reference environment, and the first to complete is the published one. `wmj verify` runs on any machine and reports the differing fields beside its comparison, as it reports the machine description (cross-cutting ADR-002 rule 1; TC-NF1-11; built in P6-C02d).
- **The movement check at step 1** *(fix-check pass 3, 2026-12-26; a P6-C02c design choice, to be confirmed by its review)*. `JudgeInput` holds steps 1 to H, not the start, so a window that begins at step 1 takes its movements from step 2, and a window of exactly one step at step 1 has no movement and is refused (judge ADR-J5).
- **Old orphans noted, not Round 11 work:** TC-MU2-03, TC-NF6-10 and TC-NF6-11 are named in no chunk of the implementation guide (since design-review-009).


**A49 document fix-check record (2026-12-26).** The corrections to requirements, test cases and specs were checked by fresh-context reviewers who did not write them, until a pass found nothing serious: passes `[(1, 10), (2, 15), (3, 4), (4, 0)]` (Critical + Important per pass; pass 1 had 2 Critical, the rest none). Pass 4's seven Minor findings were applied directly. Freeze condition (1) still needs the *code* built from these documents (P6-C02c, P6-C02d) to pass its own fix-check.

**In plain words:** four rounds of independent checking brought the design documents to zero serious problems; the code built from them gets its own checks.

**Owner decision, 2026-12-26 (P6-C02c): the hedge flag is re-derived for step 1.** Measured on the true world at the run seed (no model): the step-1 90% width an honest "nothing changes" forecast needs, divided by scale and averaged over quantities, is 0.021 (predator–prey training), 0.165 (`out-high-amplitude`), 0.071 (`out-large-action`); 0.0023 (pendulum training), 0.0052 (`out-near-inverted`), 0.20 (`out-large-action`). Against the pre-registered threshold of one scale-width (1.0), the flag could fire only for ranges 5–500 times wider than that, so at step 1 it was inert. Owner chose "Re-derive it" over "Keep it and disclose". **Rule (P6-C02c stage D, a pre-freeze open revision of `prereg/thresholds.json` with a dated note):** `sharpness_hedge_threshold[world][q] = 2 × 1.6449 × (RMS one-step change of quantity q over the world's training trajectories)`, in state units — the 90% range that "nothing changes" would need to be honest one step ahead at home *(corrected 2026-12-26 at P6-C02c review pass 1: true for predator–prey, about 1×; for the pendulum the rule gives about 2.6× the do-nothing range at the home test starts — the number is kept, see A50 item 2)*. A model stating a wider range claims to know less about the next step than doing nothing, and a green-or-better count with that width is flagged as hedging. Computed by `harness.derive_thresholds` from the training data only; no model is involved.

**In plain words:** the "is this model hedging?" alarm was set for one-step-ahead ranges hundreds of times too wide to ever ring. It is now set at the range a do-nothing forecast would honestly need on the training data, measured from the true world (about 2.6× the home-start figure for the pendulum, about 1× for predator–prey; A50 item 2).

## A50 — P6-C02c build record (2026-12-26): what was built from A49, the measurements, and the choices left for the next design review

**In plain words:** the chunk that applied Round 11's measurement corrections is built. This entry records the numbers it measured, the choices the builders had to make where the spec was silent, and one disclosure for the owner.

1. **The movement mark (D21, freeze condition 2).** Measured from the recipe committed before measuring (19e1f74). The recipe is a section of `build/measurements/d21-activity-mark.md` rather than the separate `d21-activity-recipe.md` the chunk prompt named; it was committed, unchanged, before any score existed, which is what the rule requires. One cell has a switch step (pendulum `out-near-inverted` `dp-control`, 4,750). Honest scores over 100 sets: 0.99884 to 1.00151; mark 0.90 × 0.99884 rounded down = **0.89**. Predator–prey has no switch step, so its mark is 1.0 and inert. Frozen forecasts score 0 (always caught); energy +10% scores 1.012–1.019 (never caught), as judge ADR-J7 sentence 10 already discloses. Reproduced independently at review pass 1.
2. **The hedge threshold as built (owner decision 2026-12-26, then the wording corrected by owner instruction "fix all", 2026-12-26).** The rule is applied literally: 2 × 1.6449 × RMS one-step change over every step of the world's training trajectories. Predator–prey (0.0901, 0.0491) state units; pendulum (0.00526, 0.00752, 0.0884, 0.0339). Review pass 1 found the earlier wording ("the range doing nothing needs to be honest one step ahead at home") is true for predator–prey (about 1×) but not the pendulum: the pendulum's threshold is about **2.6×** the do-nothing range at the home test starts (0.0059 vs 0.0023, scale-divided, mean over quantities), because its training runs wander faster than the home test starts. The number is kept; the wording is corrected in `derive_thresholds`, `prereg/recipe.md` and here. So a pendulum model stating ranges up to about 2.6× wider than doing nothing at home is not flagged. Neither trained model's one-step range is near the threshold (`direct`'s is roughly 18× (pendulum) to 65× (predator–prey) narrower; the ensemble's was narrower still in the earlier 50,000-pair run, `build/measurements/p3-c04-model-b-real-run.md`; corrected at review pass 3), so this does not touch the headline comparison.
3. **The fx-brittle latch: option (b) built.** Home or away is decided per row by the first call after `reset()` (the drawn point), the action is checked at every call, a different row count is refused, and `stateless = True` is kept. Option (a) (trial-by-trial) gives the same bits and is roughly 100–250× slower, varying with the machine's load (first measured 150–175×; re-runs at review pass 3 gave 89–266×) (`build/measurements/p6-c02c-latch-cost.md`). **For the next design review:** models ADR-M1's `stateless` flag should be reworded — fx-brittle now holds per-trial state between calls, which is safe only because the harness calls `reset()` before every batched rollout; "stateless" now means "batchable across trials after a reset", not "holds no state".
4. **The forced step-1 kick: scope as built.** Keyed on the band ("out"), not the region name, for the `eval-kicks` and `benchmark-kicks` purposes; the benchmark twin gets the same sequence; `wmj chart-preview` (internal) gets it too. `force_first` with horizon 0, a non-bool value, or band "in" is refused. Two dated measurement records predate the rule and are left as records: the `out-large-action` rows in `build/measurements/p4-c05b-d15.md` and `d21-pass-mark.md` would differ if reproduced. Switch steps are unchanged.
5. **Freeze condition 3 — met.** The TC-MU3 judged halves at step 1 on the honest stand-in core (true next state plus noise of exactly its stated spread, 1e-4 × scale), 200 trials per region, both worlds: fx-overconfident red (high side) in every region; fx-honest-rough green in every region; fx-brittle green at home and red (200/200) in every away region; fx-action-blind red only in `out-large-action`. No hedge flag fired. `build/measurements/p6-c02c-fixtures-step1.md`, `tests/unit/harness/test_fixtures_step1.py`. The fourth TC-MU3-03 case (state and action both out) has no declared region in either world, so only the fixture unit tests cover it.
6. **Disclosure for the owner — can fx-brittle fail on the real `direct` core?** Yes in every away region, on `direct`'s held-out *training* pairs only (no evaluation metric computed): each away region's true step-1 movement, in units of the joint 90% edge of direct's mean training-data range, is at least 68× in three regions. The close call is pendulum `out-near-inverted`: median 7.4×, smallest 1.5×. If `direct` states a range there wider than its training-data average, the slowest trials stop counting as misses from about 1.5×, half of them from about 7×, and the region stops landing red only from about 9× (red needs more than 35 of 200 beyond the edge). This cannot be measured before the freeze without computing a pre-registered metric. Recorded in REMEMBER §7.
7. **Builder choices where the spec was silent (Stage A), for the next design review to confirm or correct:** Chart 2 draws exact zeros at a floor one tenth of the smallest non-zero value, with a "v" marker and a dotted "exact zero" line; a zero `divergence_reference` is still refused; the wording of `page.STEP_ONE_NOTE`; Chart 1 does not refuse other steps (Chart 3 and the door do); the door's `capped` checks (with a switch step: `capped` == steps equals the switch step; review pass 1 added a check against the error curve, matching `judge/horizon.py`: the error is within tolerance at every step 1..steps, and when not capped the curve reaches steps+1 and the error there is above tolerance; with no switch step the task horizon is not in the verdict, so a capped entry is checked only through `steps` — the judge spec does not yet state this rule); Chart 4 compares raw steps even when capped; a non-moving truth trial is named by its row index; TC-JU6-03's real-pendulum check uses a synthetic setup (curve switch at 100, 12 trials, 400 steps).
8. **The movement check at step 1** (the A49 design choice "to be confirmed by its review"): confirmed by review pass 1 — a window starting at step 1 takes movements from step 2; a one-step window at step 1, and a truth trial that never moves, are refused.
9. **Disclosure — the do-nothing baseline sits on the hedge line (review pass 3, B-2).** Persistence states the sample std (`ddof=1`) of the same one-step training changes whose RMS sets the hedge threshold, so its stated range sits on the threshold by construction, a hair inside: they differ only by the average drift and the n − 1 divisor. Compared exactly as the judge compares it (scale-divided, mean over trials and quantities, strict `>`), its width is 0.9999969 of the line for predator–prey and 0.99999999982 for the pendulum (0.0058793278922 against 0.0058793278933). So persistence is never flagged as hedging, but by a margin of about 2 parts in 10^10 on the pendulum, not by a wide one. This is coherent with what the flag means ("wider than doing nothing"; doing nothing is not wider than itself) and deterministic, but it is a knife edge worth knowing. Pinned by `test_the_do_nothing_baseline_sits_just_inside_the_hedge_line_and_is_never_flagged` (training data and baselines only; no model judged). **For the next design review:** whether the line should be stated as "persistence's own range" outright, which would make the tie explicit rather than accidental.
10. **Open for the independent code fix-check before the freeze — two checks the verdict door does not make** *(found in P6-C02c review pass 3, outside that chunk's brief; recorded by owner instruction, 2026-12-27)*. `judge.verdict`'s `_check_trials_and_exceptions` checks that the per-trial arrays agree in length, that `band_lo` is all zeros and that `is_exception == (outcome_distance > band_hi)`, but it does not check (a) that `distance_unit` is exactly the judge spec §5 text (`exceptions.DISTANCE_UNIT`; the door's schema only asks for a string, and only Chart 1, a consumer, refuses another unit), nor (b) that `band_hi` is one value for every trial of an entry (the fixed edge of the joint 90% region that Chart 1 draws as a single line). Neither can be wrong today, since `exceptions.py` is the only producer and writes both from one constant, so this is defence in depth, not a live defect. Recommended: the fix-check decides whether the door should refuse both, with a test that fails without each.
   **In plain words:** the check at the verdict's front door does not yet confirm two things the chart relies on: that the miss distance is in the agreed unit, and that the miss line is the same for every trial. Nothing breaks them today, but the door should not depend on that.

## A51 — P6-C02d build record (2026-12-27): freeze integrity, the timing, and what is left for the next design review

**In plain words:** the chunk that locks everything the real run depends on is built. This entry records the one owner decision it needed (the run takes about 11 minutes, not 10), the review findings that changed a rule as written, and the small spec corrections it found.

1. **TC-NF2-01 (provisional) fails: the whole run takes 636–651 s against the 600 s target** *(owner decision 2026-12-27: "Keep 600 s, disclose")*. Timed twice end to end on the reference environment with real training and untrained real-size stand-ins (`build/measurements/p6-c02d-timing.md`): 651.2 s and 636.4 s, 106–109% of judge ADR-J6's 600 s; training is about 62% (399–407 s against the estimate's 356–366 s); the charts and the start-up scan were in neither of the estimate's rows. The target is not changed before the freeze: requirements NF-2 calls it a revisable engineering target ("10 or 20 minutes serves re-runnability equally; hours does not") and TC-NF2-01 says a time over budget is reported, not an abort. The case is recorded as failing; the judged run (P6-C03) is timed again; the publication's "Where we stopped, and why" section states the miss. **For the next design review:** revise the 600 s target to a measured figure, and add the charts and scan rows to ADR-J6's estimate.
   **In plain words:** the full run takes about eleven minutes instead of ten. That still lets anyone re-run it on a laptop, which is the point; we say so openly rather than move the number.
2. **The code-record block of `results.html` is checked, not only set aside** *(P6-C02d review pass 1, B-1; owner decision 2026-12-27 "fix all nine")*. Reporting §3, ADR-R5 and TC-RP7-03 say `wmj verify` sets the block aside. As built, it is set aside against the fresh run (its commit differs on every reproduction) but must equal the block rendered from the **published** manifest's `code_commit` and `changed_since_freeze`; otherwise a published page could say "no file differs from the freeze commit" while its manifest lists changes, or carry HTML that hides the page, and still verify as identical. **For the next design review:** reporting §3, ADR-R5 and TC-RP7-03 to say so.
3. **The code that runs must be the code that was locked** *(review pass 1, A-1)*. `wmj run` and `wmj verify` also refuse unless `wmj` is imported from the repository's own `src/wmj`, and when any loaded module's file lies inside the repository but outside `src/wmj` (a root-level `numpy.py` would shadow numpy under `python -m`); files inside the running Python installation (`sys.prefix` and its kin) are allowed, because the reference checkout keeps `.venv/` inside the repository (`freeze_integrity.check_loaded_code`, commit 26c7f56). This makes cross-cutting ADR-003's code lock mean what it says; **for the next design review:** state it there and in TC-MU6-10.
4. **The pre-push hook refuses a tag on a blob or tree** *(review pass 1, B-2)*: only tags on commits are published, so the README's "searches everything a push would publish" is true. **For the next design review:** the NF-4 section of cross-cutting to say so.
5. **Spec corrections found while building (Stage D):** cross-cutting's NF-4 residual still names the habit as "run `wmj run`/`verify` before every push"; the README now says "after any change made outside this checkout". TC-NF2-01 says "4-core consumer laptop"; the measurement and the judged run are on the recipe's `reference_environment`, a 4-core cloud Xeon.
6. **Known limits, not fixed (owner decision 2026-12-27: no new safeguards), to be listed in "Where we stopped, and why":** a `refs/remotes/origin` ref can be forged locally (the freeze witness never fetches); the code lock is checked once, at the start of a run lasting minutes; anything under `__pycache__/` is allowed, so a stale `.pyc` with a matching timestamp and size could be imported (setting `sys.pycache_prefix` to a fresh folder would close it); a recipe line indented inside "Measurement definitions" is not reported as an unknown key; the test stand-in roster in `tests/unit/harness/_standin.py` is kept aligned with the fixture factories by name only; `wmj verify` names code differences only after its full fresh run; the loaded-code check trusts everything inside the Python installation (an edited installed library or a `.pth` file there is outside the lock; the fingerprint records versions only), does not catch a `wmj.*` module placed in `sys.modules` from a file outside the checkout, and runs once, so a top-level module first imported later could in principle be shadowed (measured at the fix: none is).

7. **The pictures on `results.html` are PNGs, which `wmj verify` checks only for presence** *(P6-C02d review pass 3, 3B-1; owner decision 2026-12-28: "Fix 1, disclose 2")*. Reporting ADR-R5 excludes PNG from the byte comparison by name (PNG encoding is not byte-reproducible), and the page shows the PNGs, so an edited published picture, which is what a reader actually sees, would verify as identical. That is at odds with ADR-R5's own aim ("an edit to what a reader actually sees is caught"). Not changed before the freeze: the README and verify's report now say plainly that the page's pictures are checked for presence only and that their SVG twins, the same charts written by the same code, are compared byte for byte, so a reader who doubts a picture should compare it with its SVG. **For the next design review:** whether `results.html` should show the SVG twins instead, which would put what a reader sees inside the byte comparison with no new check.
   **In plain words:** the re-check proves the chart files that can be reproduced exactly; the pictures the page shows are a different encoding of the same charts and are only checked to be present. We say so on the page's README and in the re-check's own output.
8. **`wmj verify` refuses untracked code under `src/wmj/`** *(review pass 3, A3-1)*. Finding the models imports every module in `src/wmj/models/`, so in a reader's checkout an untracked file there would have run unchecked (at worst making `wmj verify` exit as if successful having compared nothing), and an untracked package could shadow a tracked model. The loaded-code check now refuses, before importing anything, any file under `src/wmj/` that git does not track and Python could import (ignored files included; only `__pycache__` caches accepted, as item 6). Stricter than the roster strictly needs (an untracked `.py` in a folder without `__init__.py` is also refused). **For the next design review:** state it in cross-cutting ADR-003 and TC-RP7-03.
9. **Small known limits found at review pass 3, not fixed:** the untracked-code refusal runs once, at the start (as item 6's "checked once"); a git timeout in these checks surfaces as a pre-registration refusal rather than a freeze-integrity one (still a plain-words refusal); the pre-push hook header, README and `confidentiality.py` summary still say it searches "message, author and committer" though a merged tag's text in the header is searched too; a tag whose message really ends with a quoted full signature block looks like a signed tag and its inside is not searched; an x509 or `PGP MESSAGE` tag signature is searched (errs safe), as is a signed tag's signature quoted into a merge message as `# ` lines (could false-refuse; errs safe).
10. **Untracked code: the class closed with two rules** *(P6-C02d review pass 4, A4-1/4B-1, A4-2, A4-3/4B-2; owner decision 2026-12-28: "Close the class")*. Pass 3's filter by file suffix still let an untracked folder link, a nested repository, or a package inside a `__pycache__` folder run when the models were looked for. Replaced, not patched: (1) in `wmj run` and `wmj verify` the model roster is built only from the `wmj.models` modules git tracks (`freeze_integrity.model_modules`, `trials.roster_of`), never a folder listing, and the same table is the one the names check sees and the run judges; (2) every untracked path under `src/wmj/` is refused by name, whatever it is, with two exceptions only: a real byte-code cache for this interpreter inside a `__pycache__` folder, and the private-terms file at its exact path. Item 8's wording is superseded by this. **Disclosed, not fixed:** a file shadowing one of the modules the command line loads at start-up (most of `wmj`) runs before any check can look, so the README now tells a reader to run `wmj verify` in a fresh clone of the published commit; an accepted cache file is accepted whatever its bytes (item 6's stale-`.pyc` limit); `wmj list-models` and the chart previews still list models by folder, so in a dirty checkout they can import untracked code and show a model the judged run would refuse. **For the next design review:** state both rules in cross-cutting ADR-003 and TC-RP7-03, and the fresh-clone instruction in RP-7.
    **In plain words:** the re-check now loads only models that were committed, and refuses to start if anything uncommitted sits in the judge's code folder. What it cannot guard against is a file swapped in before it even starts, so we tell readers to check from a fresh copy.

## A52 — Independent code fix-check before the freeze (2026-12-28; freeze condition 1)

**In plain words:** fresh reviewers compared the code with everything design review Round 11 decided. They found one real problem, in a chart caption, and three small ones. All four are fixed.

1. **Pass 1** (three reviewers: the measurements, the freeze locks, and the tracing of rules to tests): 0 Critical, 1 Important, 3 Minor. All fixed (3f1c713 red, 5e33177 green).
2. **Chart 4's caption claims only what is matched** *(owner decision 2026-12-28: "Claim only matched")*. The caption could say "Ordinary error says direct and ensemble are equals; the judge does not." when the judge's disagreement showed only in a column the same chart marks "† not accuracy-matched; the headline comparison is not claimed here". As built: for the two unrigged models, only a column that is not marked † may carry the claim, and "equals" also needs the ordinary-error column to be matched. When their only disagreement is in † columns and no other pair can be named, the caption reads: "Ordinary error and the judge disagree on {A} and {B} only in columns marked † (not accuracy-matched), so no headline comparison is claimed in this table." The table, its marks and its footnote are unchanged, so the two rows can still read "⇄ disagree" under a caption that claims nothing. **For the next design review:** add this form and the rule to reporting ADR-R3 and "When the caption may say 'equals'", and to TC-RP4-02.
   **In plain words:** the chart no longer makes its headline claim from a comparison it has itself marked as unfair.
3. **A50 item 10 closed: the verdict door stays as it is** *(owner decision 2026-12-28: "Leave as is")*. No document requires the door to refuse another `distance_unit` or a `band_hi` that varies between trials, and one function produces both. The exact unit text is now pinned by a producer test. The door checks remain an idea for the next design review.
4. **Small fixes:** Chart 1's title naming "step 1" is now tested; the README no longer says the check on the two unrigged models runs before any model is built (it runs once a world's models are built, before any is run on a test trial).
5. **Pass 2 is one narrow check of these fixes by one fresh reviewer** *(owner decision 2026-12-28)*, not another round over everything, because pass 1 covered all of A49 and found nothing else serious.
6. **Pass 2: 0 Critical, 0 Important, 1 Minor. Freeze condition (1) is met.** The reviewer compared the caption rule with an expectation written from the owner's decision on 147,456 synthetic cases and found no mismatch; the table is identical to before in all of them; 13 of 13 mutations were caught. The Minor finding, N-1: the new sentence ended "on this run", but there is one table per world and a run has two, so it could contradict the other world's caption on the same page. It now ends "in this table" (15526fb red, then the green commit that adds this line). Passes, counting Critical and Important: `[(1, 1), (2, 0)]`.
   **For the next design review:** the older agreement sentence of ADR-R3, `CHART4_AGREE` ("On this run the two rankings agree …"), has the same one-table-only scope. The judged run always has fixture rows, so it prints the other form, `CHART4_AGREE_REAL` ("Among the real models, the two rankings agree …"), and the sentence is left as the spec words it.

## A53. P6-C03, the judged run (2026-12-28): what the run taught us, for the next design review

**In plain words:** the run went through once and is published. These are things it showed about the judge itself. None changes a published number. The code and `prereg/` stay as they are.

1. **Some tasks are too easy to tell models apart.** Both real models reach the cap (700 steps) in predator–prey `training` and `out-large-action`, on both tasks, and `persistence` reaches the cap (5,000) on pendulum planning in `training`. Five of twelve trust-horizon comparisons are therefore undecided. Tasks need a stated rule for being hard enough, for example that no baseline may reach the cap.
2. **Chart 4 cannot make the headline claim in the case the project cares about most.** It compares ordinary error with trust horizons only. In predator–prey `training` the two real models are accuracy-matched and differ sharply in calibration (124 against 6 exceptions, 20 expected), and Chart 4 is silent about it, because both horizons are capped. A calibration column, or a second caption rule, would show it.
3. **"Ordinary error" is CRPS, which includes the error bar.** On the pendulum in `training`, `linear` has the smallest median best-guess error one step ahead of all the real models and ranks seventh by CRPS, because its spread is far too wide. MU-5's accuracy match uses the same score. The next review should decide whether the match should use the best guess alone, or both.
4. **A trust horizon carries no uncertainty.** 4,053 against 3,994 steps cannot be called a difference or a tie.
5. **The prediction gave no rule for combining places or for comparing two models that both fail.** A future pre-registration should name the statistic and the rule for the overall verdict.
6. **TC-MU3-02 on the real core.** `fx-honest-rough` is green in both `training` regions and red in all four unfamiliar ones. Its own precondition (a core whose one-step bar is honest) does not hold there, because `direct`'s bars fail. TC-MU3-01 and TC-MU3-03 behave as designed on the real core. In pendulum `out-near-inverted`, `fx-brittle` ("nothing changes") beats `direct`; the close call noted at A49 went the safe way (199 of 200 exceptions).
7. **Climatology agreement** ran in one cell (pendulum control, `out-near-inverted`), and all eight models fail it. `persistence` passes the distance half (0.43) and fails only the movement check added at Round 11 (0.0), which is what that check was added for.
8. **Runtime:** the judged run took 463 s against 600 s (TC-NF2-01 passes on this machine). The stand-in timings had been 636–651 s.

## A54. The outside work in A44, read in full (2026-12-28)

**In plain words:** A44 listed outside papers from search summaries only, because the paper sites were blocked. The owner allowed those sites today, and the main ones were downloaded and read in full. This entry says what they really say, so nothing is cited from a summary. No code, spec or published number changes.

1. **Stanford HAI, "The World Model and Spatial Intelligence Era: Governing AI Beyond Language"** (issue brief, July 2026; Zhang, Wald, Adeli, Cryst, Ho, Meinhardt, Wu, Zegart, Li). Confirmed: "No existing benchmark gives policymakers an adequate basis to evaluate a world model for safety-critical deployment." It also says: "Ensuring that developers are not the sole judges of their own systems is already a key focus of AI governance", and "The tools to evaluate these systems reside largely with their developers, and the science for rigorous audits does not yet exist." This is the essay's thesis, stated a month before the essay. **The essay and the follow-up post should credit it** (the post now does; the essay is an owner item).
2. **Singh, "Auditing a Learned Simulator for Legged Robots" (arXiv 2611.23118) and "Right Ranking, Wrong Scale" (arXiv 2611.02699).** A44's numbers are confirmed (Spearman +0.90 at 100 steps; 4.6% coverage at one sigma against 68%; rescaling 31x at 100 steps and 42x at 368). **Corrections to A44:** no real robot was used (the data are simulated, and policies were tested in a physics model the author built); "pre-registered" means decision rules committed to the author's own version control before each measurement, self-timestamped, and one was withdrawn for arriving late; the ensemble is five heads on one shared network; the coverage numbers are on data the model may have been trained on; the policy result (13 of 18 fine-tuned copies failing) is descriptive, and the registered tests of what predicts a working policy "were not settled".
3. **Kahana, "World Models and the Validity of the Learned Environment"** (Stanford Law School, CodeX, 2026-07-29). Not in A44. It asks: "Who approved the evidence, and who can stop deployment when it proves inadequate?"
4. **Ariq and Ahmad, arXiv 2611.01139.** Numbers confirmed (Kendall 0.962 and 0.800; paired audit-error correlations 0.007 and 0.090). **Correction:** "audit" there means a few real test runs used to check a ranking, not an institutional audit. Do not cite it as support for an independent auditor.
5. **Wang et al., "Towards Safe World Models" (arXiv 2610.13372).** The phrases A44 quoted are there, but only as one-line lists in its future-work section, and "oracle" means a reference answer, not an organisation. It does not say who should own evaluation. It does say: "Acceptance thresholds should be declared before final results are inspected."
6. **Not read:** the other papers in A44 item 2 and item 4. They stay summary-only.

## A55. Privacy and tidiness check of the public repository (2026-12-28)

**In plain words:** before the follow-up post goes out, the whole public repository was checked for anything private and for leftovers. Nothing private was found. Two stale notes in `CLAUDE.md` were brought up to date. No code, spec, locked rule or published number changed.

What was checked, and what came back:

1. **The private term, across all history.** Every one of the 348 commits was searched whole (message, author and committer, every file name and every file) with the project's own scanner: no match. The private terms file has never been committed, and it is ignored by git.
2. **Secrets.** No keys, tokens or passwords in any file or in any past change.
3. **Machine details.** No home-folder paths or machine names in any file. The charts carry only the plotting library's name in their metadata.
4. **Email addresses.** None, other than the assistant's no-reply address on commits and two made-up addresses in tests.
5. **The owner's name.** It appears four times in `risks/risk-assessment.md` (as the person who asked the questions) and as the author of the first four commits (18 and 23 August 2026), together with the name of the computer those commits were made on. **Left as it is:** removing it from history would rewrite every commit after it, including the freeze commit `12de591`, and the freeze is only worth something if that commit never changes. Owner decision if ever wanted.
6. **Private links.** `REMEMBER.md` §4 holds two links to pages only the owner can open, and most commit messages end with a link to the working session, which is also owner-only. They show nothing to anyone else.
7. **Outside requests.** The essay page loads its fonts from Google when opened in a browser. Nothing else in the repository calls out.
8. **The imported method files (`.claude/skills/`).** They are other people's work and `NOTICE` says so. One of them states its licence two ways (its package file says "Proprietary", its README says MIT and points to the method's own repository). **Owed by the owner:** confirm the method's licence allows it to be shared here, and add its licence text or a credit line if it asks for one.
9. **The GitHub page itself.** Public, Apache 2.0 recognised, two branches (`main` and the working branch, identical), no pull requests, issues, releases or tags. It has no description and no topics yet (owner decision).
10. **Stale text fixed:** `CLAUDE.md` said the build was "under way" and "Phase 3 in progress", and gave old version numbers for the requirements and test cases. The known stale text in reviewed specs (`REMEMBER.md` §5) is unchanged: it waits for the next design review, as the standing rule says.
