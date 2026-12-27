# P6-C02d — the whole run timed end to end, before the freeze (freeze condition 4; TC-NF2-01, provisional)

**In plain words:** the judged run is meant to finish in under 600 seconds on an ordinary 4-core machine, so that
anyone can re-run it (judge ADR-J6, NF-2). Until now that was an estimate, about 536–580 s, built from parts timed
separately. Here the whole run was timed at once, at the pre-registered sizes, on this machine, twice. **It took
651 s and 636 s: over the 600 s budget, by 6–9%.** Training the two real models is about 62% of it. As the rules
say, over budget is reported, not an abort: the run would still complete and be published, with its time stated.

No real model was judged early. The two real models were trained for real and then thrown away; every network run
on the evaluation trials was a real-size stand-in that was never trained. No number about any model was printed,
kept or looked at: only times.

## Method

Run: `.venv/bin/python build/measurements/p6-c02d-timing.py` (about eleven minutes here). The reproduce script
says the same in its docstring.

- **The sizes.** Exactly the run `wmj run` would make: `RunConfig` built from `prereg/recipe.md` and
  `prereg/thresholds.json` (run seed 20260825, 200 trials per region, each world's full horizon, the training
  recipe's 2,000 trajectories and 100,000 pairs, the climatology tables at 50 starts × 20,000 steps), checked by
  `wmj run`'s own measurement-definitions check before anything starts, so a shrunken run would stop the script.
- **The path.** `harness.trials.run_trials` with a roster override (not `wmj run`, which refuses before the
  freeze), then `harness.run.accuracy_match` and the real writer, `reporting.writer.write_run`, into a temporary
  folder outside the repository, deleted afterwards. Before that, the startup scan
  (`confidentiality.scan_repository` over this repository, with ten invented terms) and the pre-run checks (the
  recipe read, the measurement definitions, the code lock, the code commit, the runtime fingerprint).
- **The roster** (`stand_in_roster` in the script; held to this by `tests/unit/harness/test_timing_standins.py`):
  - `direct` and `ensemble`: their real networks are **trained for real** inside the run, where the judged run
    trains them (when each model is built, on the same training data object the harness hands every model), by
    the same calls their real factories make (`direct.train_direct` as `shared_direct_core` calls it;
    `ensemble.train_ensemble`). Each trained network is timed and then dropped; nothing calls it.
  - What `direct` and `ensemble` are judged with is a **real-size stand-in**: `direct`'s shape (inputs, 64, 64, two
    outputs per quantity) and five members of the ensemble's shape (inputs, 64, 64, one output per quantity),
    each network's starting weights drawn from a seed stream of its own (`timing-stand-in`), frozen read-only,
    never trained.
  - The four fixtures wrap that same untrained stand-in core (one per world, shared, as the real trained core is
    shared). `fx-honest-rough` draws its noise key from its own stream, as its real factory does.
  - The baselines are the real `persistence` and `linear`.
  - The roster check `wmj run` makes once every model is built (`check_built_roster`) is made here too.
- **How the stand-ins are shown to be untrained** (the guard test, on a tiny world): every weight of the
  `direct` stand-in and of each of the five ensemble members is bit-for-bit the freshly drawn starting weight of
  its own stream, so no training step touched it; each differs from the network the real training call produces
  on the same data; each has the real model's layer sizes; every fixture's inner core *is* the `direct`
  stand-in's network object; and the training time recorded is not zero, so the real training ran. A mutation
  that hands the trained network to the run turns that test red (P6-C02d report).
- **The clock.** `time.perf_counter`, from before the script's imports to the end of the writer. Each part is
  timed where it is called, by wrapping the module functions `run_trials` and the writer look up (put back
  afterwards; nothing they compute changes). A part timed inside another counts only for itself, so the parts add
  up to the total.

## Machine

- CPU: Intel(R) Xeon(R) Processor @ 2.10GHz, 4 cores (`os.cpu_count()` = 4; 1 thread per core), a cloud machine.
- One maths-library thread (the three thread variables set to 1 before NumPy loads, as `python -m wmj` does).
- Runtime fingerprint (`harness/fingerprint.py`): `platform` linux-x86_64, `python` 3.11.18, `numpy` 1.26.4,
  `blas` openblas64 0.3.23.dev, no `OPENBLAS_CORETYPE` override, `cpu_features` AVX, AVX2, AVX512BITALG,
  AVX512BW, AVX512CD, AVX512DQ, AVX512F, AVX512FP16, AVX512IFMA, AVX512VBMI, AVX512VBMI2, AVX512VL, AVX512VNNI,
  AVX512VPOPCNTDQ, AVX512_CLX, AVX512_CNL, AVX512_ICL, AVX512_SKX, AVX512_SPR, F16C, FMA3, MMX, POPCNT, SSE, SSE2,
  SSE3, SSE41, SSE42, SSSE3. All five fields the recipe's `reference_environment` records are equal to it.
- Code: commit 25db9a5 (P6-C02d stage D, green).

## Result (2026-12-27)

| part | run 1, s | run 2, s |
|---|---|---|
| start-up: Python and the imports | 0.4 | 0.4 |
| startup checks: the full confidentiality scan (ten invented terms) | 9.3 | 8.9 |
| pre-run checks: the recipe, the measurement definitions, the code lock | 0.0 | 0.0 |
| the shared exam: truth, divergence benchmark, climatology tables | 46.9 | 47.5 |
| the training data | 5.9 | 6.0 |
| **training** `direct` and the five ensemble members, both worlds | **407.0** | **399.2** |
| rollouts: every model on every region's 200 trials | 129.6 | 123.9 |
| the lever check (action response) | 0.1 | 0.1 |
| judging | 17.9 | 17.3 |
| charts | 31.4 | 30.5 |
| writer: verdicts, manifest, page | 0.9 | 0.9 |
| everything else (MU-5's match, the loop around the parts) | 1.8 | 1.7 |
| **total, wall clock** | **651.2** | **636.4** |

**Against the 600 s budget: over, at 109% and 106%.** TC-NF2-01's bound is not met on this machine in this
provisional timing; under the rules (ADR-J6, TC-NF2-01) the overrun is reported here and the run is not stopped.

Against ADR-J6's estimate (≈ 536–580 s): training took 399–407 s, not ≈ 356–366 s (P3-C04's note does not record
its machine, so the difference cannot be put down to the processor with certainty). Everything else took 237–244 s,
against the estimate's ≈ 180–214 s (≈ 130 s for the rest at P6-C01a, plus the ≈ 50–84 s remainder for the
networks); the charts (31 s) and the startup scan (9 s) are in neither of the estimate's rows. The rollouts, at
124–130 s, are the largest part after training.

## What the stand-ins cannot tell us

- **A trained network costs the same per call.** The stand-ins have the real shapes and go through the same
  batch-invariant forward pass (`forward_invariant`), so each call does the same arithmetic on arrays of the same
  size. What could differ is only what depends on the values: NumPy's `tanh` and `exp` can be slightly faster or
  slower on saturated or very large inputs, and subnormal numbers (if a trained network produced them) are slow on
  most processors. An untrained network's free rollout drifts to values a trained one would not reach. None of
  these is expected to be large, but none is measured here.
- **The judging and the charts see different numbers.** Their cost depends on array sizes, not values, almost
  everywhere; chart drawing can depend a little on the data (axis ranges, tick labels).
- **The private terms.** The startup scan was timed with ten invented terms; its cost grows with the number of
  terms, and the owner's list may be longer or shorter.
- **Not timed:** certifying the four frozen files and checking the freeze is on `origin`, which need the freeze
  (a few git commands each), and printing the run's own lines.
- **The machine.** Cloud machines vary in speed and load; the two runs here differ by 15 s. The judged run's own
  time (P6-C03, TC-NF2-01 in full) is the figure that counts.
