# REMEMBER — everything owed, promised, or waiting on a decision

**In plain words:** this file is the project's memory. Sessions don't carry
memory from one to the next; only files in this repo do. So everything the
owner asked to be kept, every item pushed to "a later stage", every decision
still waiting on the owner, and every promise the assistant made lives here,
with where it came from. **Every session reads this after `CLAUDE.md`.** When
an item is done, move it to the *Closed* section with the date and commit;
when something new is deferred, add it here the same day. Nothing is removed
silently.

*Compiled 2026-09-27 from a full sweep of: the conversation transcript,
`HANDOVER.md`, `CLAUDE.md`, `README.md`, `risks/`, the essay
(`requirements/wordsareamenu.html`), `requirements/`, `test-cases/`, all
`specs/`, `reviews/calibration.md`, design reviews 001–009, code-review-001,
every build handover and prompt, and `build/spec-corrections-backlog.md`.
Build state at compile time: P1-C01…P3-C02 and P3-C07 done; P3-C06 next.*

---

## 1. Standing rules — hold in every session, never expire

| Rule | Source |
|---|---|
| **This judge can have no margin of error.** When in doubt, verify by running it, not by reasoning about it. | Owner, 2026-09-04 |
| **Confidentiality is absolute (NF-4).** Public repo from the first commit. Nothing from the owner's professional context: no employer, internal figures, team or committee names. Banking described from published sources only (SR 11-7, since superseded by SR 26-2; PRA SS1/23). | `CLAUDE.md`, NF-4, `risks/` |
| **Plain English is a functional requirement.** Every artefact explains itself in ordinary words, inside the artefact; every requirement keeps its "In plain words" line. Never assume knowledge carries across fields, including from the owner's own. | `CLAUDE.md`, NF-5, `HANDOVER.md:310` |
| **Auto-commit and push at milestones.** The owner does not run git. | `CLAUDE.md` |
| **Anything that must survive goes in a file** — this one. | `HANDOVER.md:317` |
| **Never edit an already-reviewed spec to match code mid-build.** Record it in `build/spec-corrections-backlog.md` for the next design review. Changelog rows are append-only. | build practice since P1 |
| **No changes after seeing results.** Recipe, thresholds and predictions are fixed before judging (MU-6, JU-11). Changes *before* any result are allowed — through the proper route (requirements → test cases → design review → build, or an open, dated recipe revision), never a quiet edit. | MU-6, JU-11; clarified 2026-09-27 |
| **Fixtures are engineered failures, never findings** — labelled as fixtures in code, docs and charts. | MU-4, RP-8 |
| **The owner does not trust a single self-review.** Every build chunk runs the independent review loop until zero Critical/Important. Findings are presented to the owner; the assistant recommends, the owner decides. | `HANDOVER.md:223`, GVM Gate 3, shared rule 28 |
| **Design decisions (not patches) belong to the owner** unless explicitly delegated. | `HANDOVER.md:148` |
| **No model identifiers** in commit messages, PR bodies, code comments or any pushed artefact, beyond the required commit attribution footer. | session rule |
| **Requirement IDs appear** in gate-test names and error messages. | build practice |
| **Keep the essay's employer disclaimer verbatim** (essay line 73; "standing firm-required disclaimer"). | commit `71efc74` |
| **Keep `risks/risk-assessment.md` pointing at essay draft v2.1** — it is the historical record of what it was written against. | `HANDOVER.md:199` |
| **Editorial stance:** banking is the illustrative anchor; the project takes no side on which discipline should own AI risk. | commit `c37961f` |
| **The dominant risk is not technical:** on clean toy worlds every model passes and the judge says nothing surprising. If that happens, say so plainly — never pad (OQ-3). | `risks/`, requirements OQ-3 |
| **The build must deliver what essay draft v2.7 promised**, or state the difference openly (Constraint 4). Promises: two worlds with a lever; state+action→next state; one shared integrator/step; drift vs the world's own divergence, grading the pattern not the path (weather vs climate); one-step accuracy vs "nothing changes" and "straight line"; 90%-sure check including unseen starts; hedging (sharpness) check; task-named trust horizon; backtesting exception plots; "drift curves and all". | requirements:443, essay:182–191 |
| **Settled scope decisions — do not re-litigate:** see the table in `CLAUDE.md`. | `CLAUDE.md` |

## 2. Decisions waiting on the owner

Ordered by when they bite. *(D1–D6, D12 and D14 were settled at Round 10 on
2026-09-28 — see Closed.)*

| # | Decision | Recommendation | Source |
|---|---|---|---|
| D15 | **New, found while applying Round 10 (not yet reviewed): the climatology reference is still null-action.** JU-6's conditioned climatology comes from one 200,000-step *unkicked* trajectory, binned by the conserved quantity; evaluation trials now carry kicks, which move a trajectory between bins after the switch step. With small, sparse kicks the effect should be modest, but it is unmeasured. Options: disclose it, measure it at P4-C05, or build the climatology from a kicked trajectory. | **ANSWERED at P4-C05b (2026-10-14) — see D21 and `build/measurements/p4-c05b-d15.md`; kicks do not upset the reference for predator-prey but do on the long pendulum horizon.** | backlog A16; 2026-09-28 |
| D16 | **New at P3-C09 (backlog A17):** should every `out-large-action` test run be *guaranteed* at least one kick (by construction), rather than checked by a test as now? Without a kick a run in that region would be labelled "fully familiar". Rare (≈0.09% of LV runs) and absent with the pinned seed. Also: two small helper modules and a `kick_rate_per_s` world setting are not yet named in the specs. | Ratify at the next review; guaranteeing a kick is a one-line rule. | backlog A17; 2026-09-29 |
| D23 | **Owner action (agreed 2026-12-26): add your private confidentiality terms.** In Claude Code on the web, open the environment settings for **world-model-judge** and add a variable `WMJ_CONFIDENTIALITY_TERMS` with your terms **on one line, separated by semicolons** (for example `First Name;Second Name;THIRD`): employer name and short forms, internal team or committee names, internal product or project code names, internal host names, a work email domain. (Corrected 2026-12-26 after review: the settings field may not keep line breaks; semicolons always work.) Every check prints how many terms it loaded: compare that number with your list. Never put them in the repository or in chat. Until a session starts with it loaded, the commit hook refuses every commit, and sessions commit with `--no-verify` after running the full scan themselves on the generic patterns (backlog A47 item 5). | Owner to do; then the next session confirms the hook passes a clean commit. **Now a freeze precondition (design review Round 11, A49 item 7a): the freeze waits for it, and `wmj run` will refuse with zero private terms.** | A47 |
| D9 | **Essay: "No threshold forces a stop" is still unaddressed** — frontier AI labs publish risk policies where crossing a capability threshold triggers mandatory action. Mention it? | Owner's call. | `HANDOVER.md:296` |
| D10 | **Essay: the AI-assistance transparency note.** Commits `71efc74` and `HANDOVER.md:198` say it was added "alongside the disclaimer"; **no committed version of the essay contains it** (checked 2026-09-27). Add it, or correct the record. | Add it — an undisclosed gap in a project about honest disclosure. | verified 2026-09-27 |
| D11 | **Essay Sources:** Deborah Raji is in the requirements' expert panel but not in the essay's Sources table. | Owner's call. | essay:197–215 |
| D13 | **P1-C01 check-in** "has not yet been presented to the user" per its handover; later chunks proceeded. | Treat as superseded unless the owner wants it. | P1-C01 handover:136 |

## 3. Owed work, by stage

**Now: Phase 4 (the judge) — P4-C01 (types and verdict assembly) DONE (five review passes, handover `build/handovers/P4-C01.md`); P4-C02 (skill), P4-C03 (calibration/sharpness) and P4-C04 (exceptions) and P4-C05 (judge half) DONE with handovers; then P4-C03 (calibration/sharpness), C04 (exceptions), C05 (horizon), C06 (blindness/purity gates). Phase 3 is DONE: all ten chunks, its wiring audit (passed) and its code review (code-review-002; fixes applied 2026-10-07). Handovers are in `build/handovers/`. The freeze (`prereg/FREEZE`) has NOT been made; see "Before P6-C03".**
- **Independent re-check of the v1.8 purity guards and the rewritten ADR-004 orchestration loop** — owed by BC-2 since `calibration.md:249`; Rounds 9 and 10 were scoped elsewhere. Neither is built yet (P4-C06, P6-C01).
- Fold the remaining spec text corrections listed in §5 into the specs at the next review.


**P3-C10 — DONE.** Carry-forward: P6-C01 must hold the bytes `check_prereg` verified (or re-check immediately before use) — the certificate is a commit id, not the bytes later read (residual 6). Making the freeze itself (committing `prereg/FREEZE`) is a human act after the recipe is final; D17 and the sufficiency-test result come first.

**P3-C06 — training data: DONE 2026-10-03 (five review passes, handover `build/handovers/P3-C06.md`; `src/wmj/harness/training.py`). Kick-safety gate calls the real generator. Full-scale: LV 13,874 kick pairs available (need 12,500), pendulum 19,900; builds in ~1 s / ~11 s. (D17 — the small held-out kick share — was closed 2026-10-04: the held-out set now has 1,000 kicked pairs.) Note for P6-C01: `read_training_recipe` has no from-bytes entry; add one if holding verified bytes.**
- Draw kicks with `wmj.harness.kicks.seeded_kick_sequences(..., "train-kicks", ...)` and step with `transition_batch` (both built at P3-C09); then point the training half of `tests/gates/test_kick_safety_full_scale.py` at the real generator.
- 2,000 kicked full-horizon trajectories per world, then the harness's subsample (12,500 kick pairs + non-kick pairs to M), held-out and grad-check sets — models §4 as revised at Round 10.
- **Measure runtime** for real and report it against judge ADR-J6's new measured envelope.
- Start-disjointness (TC-MU7-01), purpose-keyed seeds (TC-MU7-02, TC-NF1-10), subsample (TC-MU7-03), train-twice-identical (TC-MU8-01).

**P3-C03 / P3-C04 — Models A and B** (P3-C03 DONE 2026-10-04, ten review passes, handover `build/handovers/P3-C03.md`; built: `src/wmj/models/direct.py`, `harness/sufficiency.py`; see `build/measurements/p3-c03-model-a-real-run.md` and D18)
- β-NLL with the written-out gradient (TC-MU5-04); `forward_invariant` + `predict_batch` (TC-MU1-04).
- **Run the M-sufficiency test** (TC-MU5-05) and report the result, and the kick/non-kick held-out split, to the owner. The test never looks at the MU-5 margin.
- Report measured convergence + runtime at `epochs: 100`; any change is an open recipe revision, never silent — and only before the freeze.
- Per iteration: `forward` → `backward` → `Adam.step`, in that order (no runtime guard exists).
- Gradient-check on real normalised training inputs before training; factories pass `seeds.rng("weights")` / per-member streams.
- P3-C04: `sqrt(1+1/K)·std(ddof=1)` spread mapping (TC-MU5-03).
- **Independent re-check owed for the 2026-10-04 amendments (D17 quota in `harness/training.py`, D18 cosine decay in `models/direct.py`, median-of-seeds in `harness/sufficiency.py`):** built with tests and the author's own mutation checks only; fold them into P3-C04's review passes (they share the files).
- ~~P3-C02 must be re-opened~~ **DONE with P3-C04 (2026-10-04):** persistence/linear `stateless`, persistence `predict_batch`, TC-MU1-04 over the roster.
- ~~D17 clarification~~ **closed 2026-10-04:** the held-out set now carries its own kick quota (1,000 kicked pairs), so a kick-split figure rests on 1,000 examples, not 6–10.
- Serialising `KickSplit` counts (numpy ints) to JSON at P6-C01: cast to `int`.
- **Contract from P3-C06's review (read before building the models):**
  - *Factories must refuse `train_pairs is None`* (the pair fields are optional only for the skeleton/preview callers; backlog A19).
  - *Shuffle every epoch with your own seeded stream:* `train_pairs` lists the 12,500 kick pairs first, then the non-kick pairs.
  - *Sufficiency test:* build the 2M set with `dataclasses.replace(recipe, subsample_pairs=...)` (the M set is an exact prefix of it, verified at full scale). **The held-out set of an M build and a 2M build are different draws and overlap with the other's training set (361/10,000 LV rows, 57/10,000 pendulum rows of the M build's held-out set sit inside the 2M training set) — score *both* models on the 2M build's held-out set, never each on a different one or the 2M model on the M build's.** Also disclose next to D17 that held-out pairs are pair-level draws, so about 3.5% (LV) have their successor pair in the M training set (7% in the 2M set), which mildly favours the 2M model.
  - *The fallback count lives in the recipe* (`subsample_pairs_fallback: 100000`) and the sufficiency tolerance in `sufficiency_tolerance:`; `read_training_recipe` does not read them — add one shared reader rather than hard-coding either.

- **NF-2 runtime (new, from P3-C04):** training the two practice models on both worlds takes ≈ 6 min (ensemble ≈ 150 s/world, Model A ≈ 33 s/world) against a 600 s run target that must also include evaluation (≈ 5–6 min est.). P6-C01 re-measures end to end; revise NF-2's number openly if it does not fit.
- **Judge minors deferred at P4-C02/P4-C03 review (2026-10-10, none reachable through the doors):** `switch_step`/`evaluation_step`/`task_region_step` called directly with odd arguments (NaN/inf tolerance, float horizon, list curve, step 0, unknown region) raise raw errors or return silently — wrap in `JudgeInputError` if ever made public; control-character refusal is stricter at the input door than at `Verdict`/`assemble_verdict` (a `Verdict` accepts `"w\x00"`), and the input door still accepts Unicode category Cf/Zl/Zp characters (zero-width, bidi override) — decide whether to refuse them, weighing legitimate names; `phi()` is not list-safe (`Phi()` is); `skill.py` re-implements `region_rows`; TC-JU5-01's test never checks the tight model's own calibration; `np.mean` over huge widths/threshold vectors sums before dividing (a mean of ~1e307-scale values is refused although representable — unreachable in normalised units); `skill.py` `_region_crps` can leak an overflow RuntimeWarning at ~1e308 before the judge's refusal; no direct unit test of `require_finite` for NaN.
- **Climatology minors deferred at P4-C05b (2026-10-14):** each table bin holds ≈ 12 independent starts however many samples it has, so `min_samples` cannot detect thin bins (consider recording distinct starts per bin); `measure_invariant_bins` makes one Python call per state (≈ 2 s per region for the pendulum — vectorise only if NF-2 needs it); the builder does not reject a world whose transition changes the state dimension.
- **Purity-guard residuals deferred at P4-C06 (2026-10-14, backlog A37):** the guard's `restore()` is not interrupt-safe (a KeyboardInterrupt *during* restoration could leave part of the process rigged) and overlapping non-LIFO use is unsupported; the C-clock routes (`np.dtype('M8').type('now')` etc.) and the unrigged beyond-spec routes (`secrets`, `platform`, `pathlib`, `print`, `posix.*`, `_socket.*`) are for the next design review to rig or disclose; reporting's methods note (`results.html`) must repeat the TC-JU12-04 residual wording when P5 builds it; a warning displayed inside the guard can trip it via `linecache` (harmless under pytest's capture).
- **Judge test shapes deferred at P4-C06 (2026-10-14):** every shared input variant has 2 regions, 6 trials, H = 5, d = 2 whereas the real worlds declare 3 regions and up to 4 quantities — add one variant with 3 regions, d = 4, larger n and H (the judge has no branch on these quantities, so this guards a hypothetical shape-conditional read); the learned-component inspection is a heuristic (a bare recalibration constant or a 20-point interpolation table passes it, though the sharpness unit tests would catch them).
- **Action-response check (from P3-C08, backlog A26):** `persistence` and `linear` are flagged action-blind *by construction* — P6-C01 must decide how a baseline's flag is presented (never as a finding or a defect). The tolerance `1e-9` of scale, the probe design and the new seed purpose `(action-response, <world>, states)` are chosen in code, not in `prereg/recipe.md`: the owner may want them pre-registered (low risk — the real margin is seven orders of magnitude). P6-C01 must call `check_action_response` for every model and put the result in the envelope's `action_response` field (owner decision 2026-10-26, A41 item 3): the writer stores it in the verdict file and the page says it plainly, baselines "by construction", never as a finding.
- **Phase-3 wiring audit (2026-10-04): PASSED by hand-run greps; the matrix itself needs rows (backlog A27)** — `harness.training`, `harness.sufficiency` (build-time only), `harness.kicks`; `harness.check_prereg` is `harness/prereg.py`. At P6-C01 re-audit the rows whose consumer is `wmj run`: `harness.action_response`, `models.fixtures`, `Model.predict_batch`, `harness.training` (incl. `assert_eval_starts_disjoint`).
- **Shared-core cache is one slot (from P3-C05, backlog A25):** `shared_direct_core` holds the most recent (data, seed, world) network. P6-C01 must build models world-by-world (or widen the slot) or training doubles/quadruples; `fx-action-blind` (P3-C08) must also use `shared_direct_core`.
- **Fixtures must join the roster test:** add each new model module's import to `tests/unit/models/test_roster_batch.py` (auto-discovery lands at P6-C01), declare `stateless`, implement `predict_batch`.

**P3-C05, P3-C08 — fixtures, action-blind check** (TC-MU3-01..04, TC-MU4-01/02, TC-MU1-04). **P3-C08 must report whether the smaller LV lever (kicks ≤ 0.1, Round 10) is still enough for the action-blind fixture to be caught.**

**Phase-3 end — Hard Gate 7 wiring audit.** Also explicitly re-run Phase 1's (no recorded run; Phase 2's inverse audit did cover all modules). Watch: the matrix says `harness.check_prereg` but the module is `harness/prereg.py`; include `harness.action_response`.

**Phase 4**
- **TC-MU6-05(b)** — now owned by P4-C02 (Round 10 closed the wiring gap).
- Judge-side `wmj/judge/distance.py` (ADR-J5) — chunk not named; place it in P4.
- **P4-C05b — the harness half of P4-C05 (built 2026-10-14: `harness/climatology.py`; D15 answered, D21 opened; item (4) resolved by the A36 change — both populations are now seeded draws over the same region box; item (5) moved to P6-C01, where the harness first builds a real `JudgeInput`).** Original list: (1) the climatology producer in `harness.benchmarks` (one 200,000-step reference trajectory per world, 16 equal-population bins on the conserved quantity, outermost bins open to ±∞, ≥50 samples per bin asserted, the table handed to the judge as `RegionClimatology`); (2) the per-trial/per-step `invariant_bins` built from the **true trajectory at each step** (TC-JU6-02 — the judge only receives bin indices, so a test that the harness re-measures per step rather than freezing is owed here and again at P6-C01); (3) **measure D15** (kicked trials against the unkicked climatology) and disclose the figure; (4) reconcile the climatology reference population with the drift benchmark's, or narrow the drift bound's rationale; (5) swap the `harness/preview.py` stand-in `error_vs_horizon` for the real one. Recorded in backlog A35.
- P4-C06: runtime purity harness owns the lint's disclosed residual (`ctypes`, pre-capture).
- **code-review-003 (2026-10-22, closed; backlog A39) — deferred, owed in P5–P6:** tighten the verdict door (require the horizon-step-1 entry for each exception/trials pair, `steps` equal to `range(1, H+1)`, tolerance consistent across blocks, a zero-error chart); one shared pipeline helper across the four test files that rebuild it; rename `task_region_step` (it lives in `calibration.py` but is used everywhere); a shape variant with 3 regions and d = 4; mixed-element list tests; the `io.open` purity case; spec text (ADR-J2/J4/J7, chart `band_hi`, `Bands.p` = 0.1, A30 table units, `Verdict` lives in `judge.verdict`) to be corrected at the next design review.

**Phase 5** — P5-C01 done (2026-10-24, handover; every renderer must call `save_figure(..., contains_fixture=any(...))` and `mark_fixture`). P5-C02 done (2026-10-24, Chart 1; `render_exception_charts(envelope, charts_dir, captions_dir)`). P5-C03 done (2026-10-26, Charts 2 and 3; four review passes; `render_horizon_charts(env, baseline_envs, …)` takes the world's two baseline envelopes from the caller, `render_calibration_chart(env, …)`; Chart 3 caption amended by owner decision, A39 item 23; keep model names to about 20 characters; Chart 2 refuses an exact zero error). P5-C04 done (2026-10-27; four review passes; owner decisions 2026-10-26: reporting may import exactly `wmj.harness.serialize`; Chart 4 disagreement = strict pairs of real models, fixtures never marked; "equals" only within the pre-registered matching margin, otherwise the caption names the column where B leads; "Among the real models…" when fixture rows are shown — A39 items 24–30). **P6-C01 owes:** call `write_run(envelopes, {"persistence","linear"}, out_dir, read_matching_margin("prereg/recipe.md"), runtime_fingerprint())`, each envelope carrying `action_response = dataclasses.asdict(check_action_response(...))` (code-review-004 owner decisions, backlog A41) with an empty or absent `out_dir` whose parent exists (P6-C01 decides how to clear an old `out/`); move or drop `harness/skeleton.py`'s write into `out/` (it breaks the sole-writer rule and makes `out/` non-empty). TC-RP-CARD-01 and TC-JU12-04 are judged: the owner reads the rendered page at P6-C03. **code-review-004 (2026-10-27, Merge with caveats):** 0 Critical, 8 Important, all fixed or decided by the owner (A41); `wmj chart-preview` now writes to `out-preview/`; a zero-error model stays deferred to the design review (A41 item 8). **Phase 5 wiring audit passed (2026-10-27):** every Phase 5 seam is called in code; one matrix row to correct (`judge.types` → `judge.verdict`) and the new reporting modules to add as rows (backlog A40). **Process rule (from two slips in Phase 5): run `tests/gates/test_import_graph.py` in the same command as every commit, after the last edit.** Phase 5 display choices for the next design review: A39 items 17–30 and P5-C02's handover (log switch at 8 line-heights, headroom, dotted expected count, 40-character names).

**P6-C01a — DONE 2026-11-07 (`harness/trials.py`, the orchestration loop; five review passes; handover `build/handovers/P6-C01a.md`; build decisions backlog A43, owner decisions: warm start, D22).** Done in it: registry discovery (D7), `check_action_response` per model, `assert_eval_starts_disjoint`, per-region climatology, the units rule, batched rollouts, TC-NF1-05/09, TC-MU9-01/02, TC-WD3-01 full, TC-MU6-05(b). **P6-C01b — DONE 2026-12-21** (`harness/run.py`, `wmj run` / `verify` / `list-models`; five review passes; handover `build/handovers/P6-C01b.md`; decisions backlog A45; owner decision: `run_seed: 20260825` pinned in the recipe before the freeze). `wmj run` refuses until `prereg/FREEZE` exists and needs a full (not shallow) clone. **Phase 6 wiring audit — PASSED 2026-12-22** (41 grep checks; the import graph from `python -m wmj` reaches every module except the two build-time tools, `derive_thresholds` and `sufficiency`; rows to correct and add are in backlog A46). **P6-C02a — DONE 2026-12-26** (the NF-4 confidentiality scan, three commit hooks, the startup gates in `wmj run`/`verify`; six review passes; handover `build/handovers/P6-C02a.md`; decisions backlog A47; owner action D23 open). **P6-C02b — DONE 2026-12-26** (the spec pages generated from their Markdown and fingerprinted, `wmj.harness.docs`, with the parity check in the tests and the commit hooks; the dependency-manifest gate TC-NF3-01 and an import-budget gate; the README rewritten and pinned by tests; five review passes; handover `build/handovers/P6-C02b.md`; decisions and two spec corrections for the design review in backlog A48). **Design review Round 11 — DONE 2026-12-26** (`design-review/design-review-011.html`; verdict **Build with caveats**; 4 Critical and 16 Important findings, all decided by the owner as fix; rulings and the work list in backlog A49). **P6-C02c — DONE 2026-12-26** (the A49 measurement corrections; three review passes; handover `build/handovers/P6-C02c.md`; build record and choices for the next design review in backlog A50). It met freeze conditions 2 (D21 movement mark: pendulum 0.89, predator–prey inert) and 3 (the TC-MU3 judged halves at step 1 on the honest stand-in core). **Next:** P6-C02d (freeze integrity: measurement definitions, the code lock, MU-5 compute-and-mark, the freeze witness, the refusals, the pre-push hook, end-to-end timing = freeze condition 4), then an independent code fix-check (freeze condition 1), D23 (condition 5, owner), then the freeze, then P6-C03. TC-RP7-01 and TC-NF2-01 at full scope go to P6-C03, after the freeze (A42).

**P6-C01 (Phase 4 wiring audit, 2026-10-14 — PASSED by hand-run greps; matrix rows owed, backlog A38)** — wire `judge.exceptions`/`horizon`/`calibration`/`sharpness`/`climatology`/`verdict` and `harness.climatology` (`build_climatology_table` per region at the D21 default 50 × 20,000, `serialisable_table`, `measure_invariant_bins` on the *true outcomes* every step, so TC-JU6-02 holds end to end) into `wmj run`; normalise forecasts, outcomes, the hedge threshold and the tolerances by the world's scale vector before building a `JudgeInput` (A30); **the climatology table must be scaled too: call `judge_tables(table, regions, world.scale)` (it now requires the scale) and keep `measure_invariant_bins` on RAW states (A39 item 5);** build one climatology table **per region** (`region_name=`) at the D21 default 50 × 20,000, and hand the judge the per-world `agreement_threshold` from `prereg/thresholds.json` (now a {world: mark} map). — TC-MU6-05(b) end-to-end half (a registered `is_baseline` model still leaves the skill block with exactly `vs_persistence`/`vs_linear`); put `harness.fingerprint.runtime_fingerprint()` into the run manifest via `write_run`'s `fingerprint` argument (NF-1 narrowing, A29; owner decision 2026-10-26, A41 item 2 — not into `meta`); call `check_action_response` for every model (A26); wire `harness.training` incl. `assert_eval_starts_disjoint` (A27); registry auto-discovery + D7 carve-out; `wmj run`, `wmj verify`, `wmj list-models` (output format unspecified — pin it); orchestration loop with baseline pre-pass and **batched rollouts** (Round 10); **record the freeze SHA `check_prereg` returns as `meta.prereg_commit`** (TC-MU6-07); TC-MU9-01/02/03, TC-MU2-02 full, TC-NF1-05/09, full TC-WD3-01, full TC-NF1-01/02; wire benchmarks, regions, action_response, fixtures into `wmj run`. **Also wire `harness.training.assert_eval_starts_disjoint` into the run** (models spec lines 289/313 say the harness asserts start-disjointness at run time; it is built and tested at P3-C06 but no caller in `src/` uses it yet). Read and hold the bytes `check_prereg` verified (P3-C10 residual 6).

**P6-C02** — regenerate the stale `specs/*.html` twins with the parity hash; runtime/dependency/confidentiality gates; README must state the PNG byte-identity exclusion and the SVG reproducibility property.

**Before P6-C03 — the freeze.** D19 and D21 are settled (2026-10-22, see Closed). Design review Round 11 (2026-12-26) ratified the warm start and settled D22 (step-1 grading) — see backlog A49 for the corrections and **the five conditions the freeze waits on**: A49 applied and fix-checked; the D21 movement mark measured from a committed recipe; the TC-MU3 judged halves passing at step 1 on a perfect stand-in core (corrected 2026-12-26 by the A49 fix-check: an honest, not a perfect, stand-in core — the true next state plus seeded Gaussian noise of exactly the core's stated spread, so the core's one-step bar is honest by construction; a zero-error core cannot be used: round it `fx-overconfident` never misses and `fx-honest-rough`'s bar is √5/2 times too wide; fix-check pass 2, 2026-12-26: its stated spread is fixed in advance at 1e-4 × the world's `scale`, and P6-C02c checks that `fx-brittle` can fail on the real `direct` core in every away region, taking any region where it cannot to the owner before the freeze — backlog A49 'Settled'); the whole run timed end to end; D23 closed. (The rest of this paragraph is the earlier list; A49 supersedes it where they differ.) Bring backlog A44 (2026-12-21) to that review: recent outside work on world-model uncertainty, including an independent audit that found D22's failure on a real robot simulator, and a candidate 'ranks right, sizes wrong' field. Read the full papers first: A44 was written from search summaries only. Confirm no open recipe revision is pending (the last was 2026-10-22: the D21 agreement marks) and that the next design review has ratified backlog A39 (the joint 90% region, the chart, the ten JU-10 sentences, the per-world agreement mark). Then commit `prereg/FREEZE` once (one freeze, ever — models ADR-M5). **No evaluation-trial metric of either unrigged model may be computed before it** (disclosed residual #5).

**P6-C03 — the judged run** — `check_prereg` → full run → publish `out/` → **publish either way (TC-MU6-02) — the owner's job, not code**; human passes: TC-JU10-02 (a newcomer sees judge and models share an author), **TC-NF4-02 (a reader with banking knowledge checks every description is generic and publicly sourced)**, TC-NF5-01 (no overclaim), TC-RP5-01; answer OQ-3 honestly.

**Before anything is published** — verify every arXiv citation in full text (only abstracts were read; arXiv is blocked in this environment).

## 4. Promises the assistant made

| Promise | Made |
|---|---|
| Flag the moment the pieces exist to run the **MU-5 separability test** — the thesis's moment of truth — and offer a clearly labelled throwaway spike if the owner wants certainty sooner. | 2026-09-11 |
| Say when the build reaches **cosmetic work** (Phase 5/6 copy, README, changelog) so the owner can switch to a cheaper model; keep the strongest for the numerically delicate chunks. | 2026-09-11 |
| Surface the **measured epoch/runtime numbers** at P3-C06/C03. | 2026-09-11 |
| Report **Model A's fit openly** — now via the pre-registered sufficiency test and the kick/non-kick held-out split (Round 10 replaced "fit vs the MU-5 margin", which would have tuned against the comparison). | 2026-09-27, revised 2026-09-28 |
| Report whether the **smaller LV lever** still lets the action-blind fixture be caught (P3-C08). | 2026-09-28 |
| Report the **first end-to-end runtime** (TC-NF2-01) against ADR-J6's measured envelope, and say plainly if it is over. | 2026-09-28 |
| Keep the **progress page** current (the owner asked to see what's complete and where we are, end to end): https://claude.ai/artifact/YaTnTEep1qZbjpnn4xueHR — republish from `judge-progress.html` (kept in the session scratchpad; regenerate from `build/handovers/` if lost) after each build step. | 2026-10-03 |
| Keep the **verdict-sheet mock-up** (the picture of the finished product the owner asked for): https://claude.ai/code/artifact/75cc45a4-1164-4312-8299-9ff9297a78fa — illustrative placeholder numbers and fixture names only; regenerate from real output after the judged run. | 2026-09-05 |

## 5. Housekeeping debt (stale text)

*Reviewed specs — change only at the next review:* `worlds.md:257`
example emits `-Infinity` (not valid JSON — encode or disclose); implementation
guide's P1-C03 row lists the old models allowlist, and its ASCII dependency
diagram predates P3-C09/P3-C10 (the text re-derivation is current); `requirements.md:192` MU-1
cites JU-11 where MU-6 is meant, `:238` MU-9 lacks the unrigged-model
carve-out, `:96` still says the expert panel was single-pass scored (later
verified per `CLAUDE.md`); TC-MU2-03, TC-NF6-10, TC-NF6-11 appear in no guide
`[Test:]` tag (tests exist); ADR-J6 lacks the MU-9-vs-runtime tradeoff sentence.

*Other records:* `requirements/requirements.html` banner still reads v1.2
(only NF-2 was synced to v1.4 on 2026-09-28 — regenerate at P6-C02 with the
other twins); `calibration.md` — BC-1/3/5 statuses never updated, Round 7–8
score rows missing, line 27 truncated, line 94 unclosed bold; code-review
recurrence tracking starts at code-review Round 2; the backlog's B1 row still
says "not decided" (it was accepted, `7fc4c59`); `HANDOVER.md` "What exists"
table stale since 2026-08-31 (now bannered); optional `.stub-allowlist` for
the five dismissed Panel-F symbols.

## 6. Future-version candidates — front door only, not now

Conformal trust horizons (complement to JU-11's binomial bands); policy-ranking
agreement; a "motion under zero action" check; a check that a model's rollout
respects the world's conserved quantity; `importlib.reload` as an evasion
shape in the TC-NF6-04 corpus; a WorldContext anti-drift check against WD-5's
constants; an NF-4 check whenever logging is designed; per-region sharpness
threshold; revisiting the Won'ts (WD-8, MU-10, JU-13) in a later round; **hash-published
cached weights** (Round 10 R10-F19, deferred: only needed if the judge ever
ships pre-trained weights instead of training from scratch).

## 7. Disclosed limits — keep them disclosed, never quietly drop

ADR-M5's five residuals (rewritable git history, undetectable
non-publication, forgeable commit timestamps, entry substance (A13), no
evaluation before the freeze — procedural, not enforceable); the gradient
check's near-dead-unit blind spot (A10); the train/eval kick-share shift (12.5%
vs ~1% / ~0.2%); the small LV lever (kicks ≤ 0.1);
JU-10's limitation texts — the judge ADR-J7 list: ten built, thirteen after P6-C02c (A39, A49), verbatim, in every verdict; the not-tested
list; TC-JU12-04 (`ctypes`, pre-capture); NF-4 gaps (no pre-push layer until P6-C02d,
web-UI merges, gc-pruned objects); byte-identity holds on the same CPU family and library build, not across different CPUs (different CPUs choose different maths routines — A29; every run records a fingerprint, `harness/fingerprint.py`); PNGs
outside byte-identity; BLAS thread settings not verifiable at runtime; worlds
hardcoded, not auto-discovered. The pendulum hedge alarm rings at about 2.6× the do-nothing range at the home test starts, not 1× (A50 item 2). fx-brittle on the real `direct` core in pendulum `out-near-inverted` is a close call: if `direct` states a range there wider than its training-data average, the slowest trials stop counting as misses from about 1.5×, half of them from about 7×, and the region stops landing red only from about 9× — not measurable before the freeze (A50 item 6). The D21 movement mark (pendulum 0.89) does not catch an energy-inflated forecast (judge ADR-J7 sentence 10). The do-nothing baseline (persistence) sits on the hedge line by construction and escapes the flag by about 2 parts in 10^10 on the pendulum; pinned by a test (A50 item 9).

## Closed

*(Move items here with date and commit when done.)*

| Item | Closed | How |
|---|---|---|
| Hedge flag at step 1 (judge ADR-J4 open point) | 2026-12-26 | Owner: "Re-derive it". The threshold becomes the step-1 90% range an honest "nothing changes" forecast needs on the training data (truth only), written into `prereg/thresholds.json` by P6-C02c stage D as a dated pre-freeze revision (backlog, after A49). Built literally from all training steps: predator–prey about 1× the do-nothing range at the home test starts, the pendulum about 2.6×; the number kept and the wording corrected (owner: "fix all", 2026-12-26; backlog A50 item 2). |
| D22 One-step error bar graded many steps out | 2026-12-26 | Design review Round 11: grade calibration, sharpness, the hedge flag and exceptions at step 1 only; the error curve, trust horizons and climatology keep the free run; a new JU-10 sentence. Trajectory sampling rejected on measurement (the honest fixture fails the other way; depends on a harness noise rule; runtime). The "step 100" in the old row was wrong: graded steps were 700 and 5,000. Backlog A49 item 1. |
| D20 Which step is calibration measured at | 2026-12-26 | Closed by D22: always step 1, recorded as `horizon_step` on the calibration and sharpness entries (A49 item 2). |
| D8 BC-4 purity decision | 2026-12-26 | Ratified by design review Round 11 (tripwire plus byte-identity, no sandbox); A37's residual list goes into the specs. |
| D21 statistic redesign (A39 item 16) | 2026-12-26 | Owner chose at Round 11: keep mean \|z\| and add a movement check (forecast step length ÷ true step length), mark from a committed no-model recipe; energy check rejected on measurement. A49 item 6. |
| D7 Registry discovery | 2026-10-27 | Owner chose the recommendation: discovery lives in the harness (`harness.trials` scans `wmj.models` with `pkgutil`/`importlib`, then reads the registry); the models import gate stays as reviewed (backlog A11, A42 item 1). |
| Pre-freeze testing of `wmj run` | 2026-10-27 | Owner decision: `wmj run` refuses until the freeze exists; P6-C01 tests drive the orchestration with a stand-in roster (baselines and fixtures), so direct and ensemble are never evaluated before the freeze; full-scope tests needing the real models move to P6-C03 (backlog A42 item 2). |
| Warm start for evaluation trials | 2026-10-27 | Found building P6-C01a: from a freshly drawn start, a free-running linear baseline has no previous state, so its guess equalled persistence's at every step (one guess with two error bars, not MU-2's two baselines; measured). Owner chose the recommendation: each trial's drawn point is stepped once by the true world with no kick, grading starts there, and every model is first shown that step (an unscored warm-up call). Region labels judge the state axis at the drawn point. Needs ratifying at the next design review, before the freeze (backlog A43 item 6). |
| D17 Held-out kick quota | 2026-10-04 | Implemented on the owner's "go ahead with your recommendations": `heldout_kick_pairs: 1000` (backlog A23; recipe revision log). Re-checked independently in code-review-002 (2026-10-06): quota drawn kicks-first, no other stream shifts, held-out disjoint. |
| D18 Sufficiency test noise | 2026-10-04 | Implemented the same way: cosine decay 1e-3 → 1e-5, median of 5 seeds; fallback to 100,000 enacted by the pre-registered rule (A23). Re-checked independently in code-review-002. |
| Phase 3 wiring audit (Hard Gate 7) | 2026-10-04 | Passed by hand-run greps; matrix gaps recorded as backlog A27. |
| code-review-002 (Phase 3) | 2026-10-06 | 0 Critical, 6 Important, 19 Minor; owner chose "fix all recommended" and "narrow NF-1, record the CPU" (backlog A29). `code-review/code-review-002.html`; fixes in the commit that follows it. |
| D19 Build-time held-out calibration look | 2026-10-22 | Owner chose "disclose, keep the prediction": a dated disclosure in `prereg/prediction.md` (the look went against the prediction; prediction deliberately unchanged), a recipe revision-log line, and JU-10 sentence 9. Commit a97dff7. |
| D21 Climatology-agreement test fails a perfect model | 2026-10-22 | Owner chose per-region long-run tables (50 × 20,000, now the default) and a pass mark measured from the true world. The recipe was committed before measuring (4bd2728, `build/measurements/d21-pass-mark.md`). Mark = 1.10 × the max of 100 perfect-model scores = **1.63 for the pendulum**; predator–prey 1.0, inert (no switch step anywhere). The bad-forecast check failed: the test cannot tell persistence or a 10% energy error from the truth. Owner chose to pin 1.63, disclose (JU-10 sentence 10) and redesign the statistic at the next design review (backlog A39). Commits 28a422f, 01fc049. |
| code-review-003 (Phase 4) | 2026-10-22 | 1 Critical (joint 90% region), 2 Important (table units, hedge-flag step), 13 Minor, 7 Observations; then an independent fix-check (2 more Important: the chart contradicted the flag, now it plots the test; correlated errors disclosed). Verdict: Merge with caveats. `code-review/code-review-003.html`, backlog A39. |
| D1 Model A's loss | 2026-09-28 | β-NLL, β = 0.5, gradient written out (models ADR-M3, recipe). Round 10. |
| D2 Freeze-point contradiction | 2026-09-28 | One freeze, ever: the commit that adds `prereg/FREEZE` (models ADR-M5); build at P3-C10. |
| D3 Training recipe over budget | 2026-09-28 | 50,000-pair harness subsample, batch 256, batched evaluation; NF-2 purpose stated (requirements v1.4); ADR-J6 measured envelope. `sharpness_hedge_threshold = scale` ratified. |
| D4 Gradient-check tolerance | 2026-09-28 | A10 ratified: floor 1e-3, tolerance 1e-5, blind spot disclosed; check on 64 pairs. |
| D5 A13 disposition | 2026-09-28 | Confirmed "disclose, don't fake a check"; ADR-M5 residual #4. |
| D6 B1 design review | 2026-09-28 | Reviewed in Round 10; no finding against it. |
| D12 When to run Round 10 | 2026-09-28 | Run 2026-09-27/28; `design-review/design-review-010.html`. |
| Independent fix-check of the Round 10 edits | 2026-09-28 | Five fresh checkers until clean: passes [(1,5),(2,2),(3,6),(4,2),(final,0)]; commits 1ccf8ce, 3426161, 8d34120, 913231f. `reviews/calibration.md`. |
| P3-C09 built (batched worlds, kick generator, `out-large-action`, kicked benchmark) | 2026-10-03 | Review passes [(1,1),(2,1),(3,2),(4,0)]; 429 tests; `build/handovers/P3-C09.md`. |
| D14 How action sequences are drawn | 2026-09-28 | Sparse seeded kicks from one generator; LV kicks shrunk after crash measurements (worlds ADR-W2, §4.1). |
