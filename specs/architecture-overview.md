# World Model Judge — Architecture Overview

Version 2.0 · 26 December 2026 · Synthesises: cross-cutting v2.1 and the domain specs as corrected at design-review-011 (at design-review-011 only the lines named in the change note below changed; the rest of this overview predates it)

> **Change note (v2.0 — design-review-011, owner-triaged 2026-12-26).** Only what backlog A49 made stale is changed. **(1) The grading step:** a model's stated error bar is graded one step ahead only (A49 item 1, owner decision D22); the free-running rollout still drives the error curve, the trust horizons and the climatology agreement (ADR-J4 row, §6). **(2) Freeze integrity:** `wmj run` also checks the code lock, the recipe's measurement definitions against the code, that the freeze is on the public remote, and that the private confidentiality terms are loaded; the MU-5 accuracy match is computed after judging and an unmatched cell is published and marked (ADR-M3/ADR-M5 rows, §1, §4). **(3) The hook layers:** NF-4 is enforced by commit, merge and pre-push hooks plus the run-time gates (§4). Also: NF-1 scoped to the same CPU family and library build, the disclosures counted as the ADR-J7 list, `wmj verify` covering `results.html`, captions and SVG charts, the NF-2 envelope re-measured, and the `published/` folder. **In plain words:** the overview now says that error bars are checked one step ahead, and that the real run refuses to start unless the code, the settings and the confidentiality list are exactly as frozen and the freeze is public. *Corrected by the A49 fix-check, pass 1 (2026-12-26):* the sceptic's `wmj verify` sets `code_commit` and `changed_since_freeze` aside and checks the tracked code instead (§1); the reference environment is named in the recipe as `reference_environment`; the runtime estimate is ≈ 536–580 s. **In plain words:** the overview now matches the corrected specs on how a later re-check works, which machine counts, and the time estimate. *Corrected by the A49 fix-check, pass 2 (2026-12-26):* the container diagram's envelope gains its sixth field, `action_response`; the byte-identity scope in §5 lists the set-asides and the captions and SVG charts; the runtime line says the evaluation of the real networks is not timed; "matches the reference environment" is defined by five runtime-fingerprint fields. **In plain words:** the overview's picture and its few numbers now say exactly what is built and what is only estimated. *Corrected by the A49 fix-check, pass 3 (2026-12-26):* `wmj run` refuses on any machine whose runtime fingerprint differs from `reference_environment`, naming the fields, while `wmj verify` runs anywhere and reports them (§5); `results.html`'s set-aside is a marked block. **In plain words:** the judged run can only finish on the agreed machine, and the re-check can run on any machine and says how it differs.

> **Change note (v1.8 — design-review-008 repair, execution-verified).** Version references updated to the v1.8 suite. The §2 judge-isolation note is updated: the purity harness's guards now generalize to every reachable binding of each guarded object (Round 8 found the v1.7 hardening had itself only patched the first binding found for `os.environ` and `numpy.random`, the same class of bug BC-4 names, recurring in different objects across three rounds), and the disclosed residual narrows to `ctypes` and pre-capture-before-install only — the `getrandom()`-via-unseeded-`Generator(PCG64())` route Round 7 disclosed is now closed. No conceptual-integrity claim in §6 changed; the container diagram (§2) needed no change — it already showed `[reporting]───▶[out/]` as the only write path, which design-review-008's `out/` ownership decision (cross-cutting ADR-002 rule 4) now makes true in the prose too. See design-review-008.html.

> **Change note (v1.7 — design-review-007 repair, execution-verified).** Version references updated to the v1.7 suite. The §2 judge-isolation note is corrected to match cross-cutting v1.7's honest reframe of the purity harness: it is a **best-effort tripwire over the known ambient-capability surface, with the ten-run byte-identity gate (TC-NF1-01) as the load-bearing reproducibility backstop** — not a completeness guarantee. Round 7 executed escapes the in-process harness cannot catch (`ctypes` resident via numpy → raw syscalls; unseeded `Generator(PCG64())` → `getrandom()`), confirming BC-4: no finite enumeration closes Python's reflection/syscall graph, so JU-12 is delivered by tripwire + byte-identity together with the residual disclosed. No conceptual-integrity claim in §6 changed. See design-review-007.html.

> **Change note (v1.6 — design-review-006 repair, execution-verified).** Version references updated to the v1.6 suite. The §2 judge-isolation note is unchanged in substance but the runtime purity harness it names is now specified as *mutate-the-shared-object-in-place* (cross-cutting v1.6 ADR-002 rule 3) after Round 6 executed the v1.5 `sys.modules`-swap wording and proved it did not reach numpy's pre-bound `os`. No conceptual-integrity claim changed. See design-review-006.html.

> **Change note (v1.5 — design-review-005 repair).** Version references updated to the v1.5 spec suite (worlds v1.4). The envelope diagram in §2 used the field name `name` where the schema and every consumer use `model_name` — corrected (Round 5). The judge-isolation "load-bearing wall" §2 note now reflects the reframe cross-cutting v1.5 made: the *runtime* purity harness (TC-JU12-01) is the load-bearing control (it guards effects, so reflection escapes trip); the static AST gate is fast lint, not proof. No conceptual-integrity claim in §6 changed. See design-review-005.html.

> **Change note (v1.4).** Revised in the design-review-004 repair session. Version references updated to the v1.4 spec suite (worlds v1.3). The NF-4 credibility line in §4 no longer mentions a "CI-vs-local enforcement gap": Round 4 found the CI layer was a phantom — no CI system is built, configured, or listed anywhere in this design, and this document's own §1 System Context says there are no external systems beyond git — so cross-cutting v1.4 deleted the claim rather than building the contradiction; the two real enforcement layers (pre-commit hook, `wmj run` startup gates) are what §4 now names. See design-review-004.html and the repair entry in reviews/calibration.md.

> **Change note (v1.3).** Revised after `/gvm-design-review` design-review-003 (Round 3, dual/blind — 14 independent reviewers). Version references updated to the v1.3 spec suite. No new conceptual-integrity finding this round — Rounds 1–2's fixes to this document held under independent re-check. See design-review-003.html for the full findings, including the two Build Checks promoted to `reviews/calibration.md` (schema/consumer granularity mismatch; self-verified enforcement-mechanism fixes requiring adversarial pressure-testing).

> **Change note (v1.2).** Revised after `/gvm-design-review` design-review-002 (Round 2). No conceptual-integrity claim in §6 was found false this round (Round 1's correction held under independent re-check). Updated version references throughout to the v1.2 spec suite, and the NF-4 mention in §4 now reflects the redesigned local-terms-file scan mechanism (cross-cutting v1.3) rather than the v1.1 mechanism Round 2 found self-defeating. See design-review-002.html for the full findings.

**What this document is.** The one-page-up view: how the pieces fit, the decisions that matter most, and an honest check that the whole thing coheres as one design rather than five documents stapled together.

**In plain words:** if you read only one spec, read this one — it says what the system is, then points into the four domain specs for every detail.

---

## Expert Panel

| Expert | Work | Role in This Document |
|--------|------|----------------------|
| Simon Brown | C4 Model / *Software Architecture for Developers* | Context and container views |
| Frederick Brooks | *The Mythical Man-Month* / *The Design of Design* | The conceptual-integrity review (§6) |
| Bass, Clements & Kazman | *Software Architecture in Practice* (4th ed.) | Quality-attribute framing (§4) |

---

## 1. System Context (C4 Level 1)

**The system:** one Python command-line pipeline (`python -m wmj run`) that builds two toy worlds, trains and rolls out models against them, judges every model blind, and writes verdicts and charts.

**People:**
- **Dev** (the essay's reader) — opens the published `results.html` (`published/results.html`, copied from `out/` after the judged run), reads two charts and their captions in ten minutes.
- **Mor** (the validator) — reads the model interface (models spec ADR-M1) and the verdict schema (judge spec §5) to judge adaptability.
- **The sceptic** — clones the public repo, runs `python -m wmj verify`, and byte-compares the published verdicts, run manifest (machine description, `code_commit` and `changed_since_freeze` aside), `results.html` (the marked block that prints those two fields set aside), captions and SVG charts (PNG excluded; design-review-011), and checks that the tracked code at the checkout (`src/`, `pyproject.toml`, `requirements.lock`) equals the code at the published `code_commit`.

**External systems:** exactly one — **the git repository itself**, which serves as the pre-registration ledger: commit timestamps of `prereg/` files are the mechanical evidence that recipes, margins, and thresholds predate judging (MU-6/JU-11; models spec ADR-M5). The freeze commit must also be on the public remote (`origin`) before `wmj run` will start: its public push history is the outside witness that the rules came first, since the author controls the repository (design-review-011, A49 item 7b). There are no other external systems: no services, no data sources beyond the equations; the only network use is git's own push and fetch.

## 2. Container View (C4 Level 2)

One deployable unit; the containers are the five packages plus two artefact stores. Data flows one way:

```
[worlds]────trajectories, tasks,──────▶┌─────────┐
            divergence curves          │ harness │────JudgeInput────▶[judge]
[models]────predictions + spreads─────▶│  (hub)  │◀───pure Verdict───  pure,
                                       └─────────┘                    no I/O
[prereg/]──recipe, thresholds,             │ harness wraps the pure
           git timestamps─────────────────▶│ Verdict in a {model_ref, model_name,
                                           │ is_fixture, verdict, meta,
                                           │ action_response} envelope
                                           └────────────▶[reporting]───▶[out/]
```

(design-review fix: the judge returns only a pure `Verdict`; the harness — never the judge — attaches identity and run metadata, per judge spec v1.8 §5, and writes the resulting envelope through the same canonical serializer as every other byte-compared artefact, cross-cutting v1.8 ADR-002 rule 4.)

- **`wmj.worlds`** — LV + pendulum, shared RK4 integrator, divergence benchmark, regions, tasks. Pure functions of (state, action).
- **`wmj.models`** — baselines, fixtures, the direct/ensemble pair; registry-only discovery. Sees `(state, action)` arrays, never world internals.
- **`wmj.judge`** — pure functions, arrays in → verdict out; imports stdlib + NumPy only; cannot represent a model's identity in its types.
- **`wmj.reporting`** — verdict records in → charts, captions, results page out; computes no metric of its own.
- **`wmj.harness`** — the only package that imports everything: seeding, orchestration, gates, prereg checks, CLI.
- **`prereg/`** (committed) and **`out/`** (generated) — the ledger and the product; **`published/`** holds the one published run, copied from `out/` (design-review-011).

The judge's isolation is the load-bearing wall: everything else may know about the judge; the judge knows about nothing (cross-cutting ADR-003). Its purity is enforced by two controls with divided roles: TC-JU12-01's runtime effect-guarding harness is the **primary tripwire** (it mutates the shared `os`/`builtins`/`numpy.random` objects in place, at every level each is independently bound — module and private submodule alike — so an impure call through a documented API trips however it was reached and however it was constructed; Round 6/7/8 executed this, Round 8 generalizing the guards after finding two of them had only patched the first binding found), and the **ten-run byte-identity gate (TC-NF1-01, run across separate processes) is the load-bearing reproducibility backstop** that catches any impure read varying between runs, including routes the tripwire's finite enumeration cannot name. Cross-cutting v1.7 dropped the harness's earlier "complete" claim after Round 7 executed uncatchable in-process escapes (`ctypes`, `getrandom`) — BC-4 — so JU-12 is delivered by the two together with the residual disclosed, not by the harness alone; Round 8 found the disclosed residual itself narrower than stated (the `getrandom()` route is now closed) and corrected it. The static AST import gate remains fast lint on top.

## 3. Key Decisions (the ADRs that shape everything)

| ADR | Decision | Spec |
|---|---|---|
| ADR-001 | Pure NumPy stack; hand-rolled MLPs; deps = {numpy, matplotlib} | cross-cutting |
| ADR-002 | Determinism via single-thread + explicit seeds + no ambient inputs + canonical serialization; maths-library environment overrides refused (design-review-011) | cross-cutting |
| ADR-003 | Five packages; judge imports nothing; blindness by type | cross-cutting |
| ADR-W1 | Shared fixed-step RK4; drift measured, bounded at 1e-6 relative | worlds |
| ADR-W3 | Divergence benchmark: empirical median curve per region, 64 seeded starts | worlds |
| ADR-M3 | Same network twice: direct variance head vs 5-member ensemble with pre-registered `sqrt(1+1/K)` spread correction; 0.05 matching margin, checked by `wmj run` after judging per task, region and baseline (strictly less than 0.05); an unmatched cell is published unchanged and marked (design-review-011) | models |
| ADR-M5 | Pre-registration enforced by git commit ordering and one freeze; at run time also the code lock, the recipe's measurement definitions checked against the code, and the freeze on `origin` (design-review-011) | models, cross-cutting ADR-003 |
| ADR-J1 | CRPS (closed-form Gaussian) as the strictly proper score; skill vs both baselines | judge |
| ADR-J4 | N=200 independent trials; exact-binomial bands green [12,29] / amber / red, derived and committed; calibration, sharpness and exceptions graded at step 1, the only step a model states a range for (design-review-011) | judge |
| ADR-J5 | Per-task climate switch at divergence-exceeds-tolerance; conditioned climatology re-measured from the true trajectory; 16 equal-population bins, out-of-range and no-switch cases defined; agreement also needs the forecast to keep moving like the truth (its mark still to be measured, design-review-011) | judge |
| ADR-J7 | The ADR-J7 list of JU-10 limitations disclosures (thirteen since design-review-011), authored verbatim (design-review addition) | judge |
| ADR-R3 | Captions authored as templates in the spec, not improvised at render time | reporting |
| ADR-R5 | `wmj run` / `wmj verify` command pair; byte-identity scoped to verdicts + manifest, and since design-review-011 also `results.html`, captions and SVG charts (PNG excluded) | reporting |

## 4. Quality Attributes (how the ASRs are answered)

- **Reproducibility (NF-1, WD-7, MU-8):** the four ADR-002 rules + the ten-run byte gate + `wmj verify`. Scoped to the same CPU family and library build (requirements v1.5, backlog A29); the runtime fingerprint is stated in the manifest, and the first completed run on the named reference environment is the published one (design-review-011): the reference environment (its CPU family and library build) is written into the recipe's "Measurement definitions" as `reference_environment` before the freeze, and the published run is the first completed one whose recorded environment matches it (a run's recorded environment matches `reference_environment` when the runtime fingerprint's `platform`, `cpu_features`, `python`, `numpy` and `blas` fields — `harness/fingerprint.py` — are all five equal to the recorded ones). `wmj run` refuses to start, before any model is built, when any of the five fields differs from `reference_environment`, naming each differing field — so the only `wmj run` that can complete is one on the reference environment, and the first to complete is the published one. `wmj verify` never refuses on it: it runs on any machine and reports the differing fields beside its comparison, as it reports the machine description.
- **Credibility (NF-4, NF-5, MU-4, JU-10):** fixture labels burned into images; limitations as fixed constants in the judge; the forbidden-terms scan (private terms kept out of the repository, enforced locally by three hook layers — commit, merge and pre-push — and by the `wmj run`/`verify` startup gates, which also verify the hooks are switched on; `wmj run` refuses with zero private terms; the residual gaps — a web-UI edit, `git push --no-verify` — named rather than hidden, cross-cutting v2.1); the agreement-case caption that declines to manufacture a punchline.
- **Separability (NF-6, JU-12, JU-1):** enforced by import-graph AST test, purity-under-blocked-environment test, and identity-free types.
- **Adaptability (MU-9):** registry + one-interface rule; the zero-diff-outside-own-file test is the contract Mor checks.
- **Performance (NF-2):** the whole run — training, rollouts, judging, charts — finishes in minutes so anyone can re-run it and check the verdict (NF-2's purpose, requirements v1.4). Target 600 s on a 4-core laptop, a revisable engineering target; judge spec ADR-J6 carries the envelope (re-estimated at design-review-011 at about 536–580 s of the 600: training and the rest of the run as built are timed; evaluating the real networks, batched across trials, is not timed and is the remainder of the estimate). The whole run is timed end to end with real-size stand-in models before the freeze; a run over budget is reported, not aborted. Single-threaded by design. *(The earlier "two orders of magnitude inside budget" claim was withdrawn at design-review-010: it rested on a FLOP count that ignored per-call cost.)*
- **Comprehensibility (RP-5, NF-5):** captions specified as content; plain-words docstrings; the ten-minute reader is a named quality attribute, not a hope.

## 5. Domain Spec Index

| Spec | Covers | In one line |
|---|---|---|
| `cross-cutting.md` | stack, determinism, structure, errors, deps | The rulebook: NumPy-only, four determinism rules, judge-imports-nothing. |
| `worlds.md` | WD-1..8 | Two pinned worlds, one integrator, measured divergence, declared regions and tasks. |
| `models.md` | MU-1..10 | Baselines with honest spreads, four one-corruption fixtures (`fx-action-blind` added design-review-009), the training recipe revised at design-review-010 (batched prediction, β-NLL, harness-drawn subsample, one-time freeze), the direct-vs-ensemble experiment, prereg mechanics. |
| `judge.md` | JU-1..13 | The arithmetic of the verdict: CRPS, coverage, sharpness, derived bands, climate switch, trust horizons, full schema. |
| `reporting.md` | RP-1..8 | Four charts with authored captions, fixture marking, machine-readable verdicts, one-command reproduction. |

## 6. Conceptual Integrity Review (Brooks)

Does it cohere as one design? The checks, run across all five specs:

- **One distance for error/tolerance/divergence, and one separate, deliberately different metric for anti-gaming scoring — corrected (design-review fix: the previous "no second metric exists anywhere" line was checked against the specs by Panel C and found false).** The normalised RMS distance defined in worlds ADR-W3 is the divergence measure, the tolerance unit, the trust-horizon cutoff, and the chart axis — one metric, restated explicitly in judge spec ADR-J5 rather than only asserted here. CRPS (judge spec ADR-J1) is a genuinely different metric, used only for the JU-4(b) anti-gaming skill summary, because that job specifically needs a strictly proper scoring rule over the full predictive distribution — a job RMS point-distance cannot do. Two metrics, two distinct and non-overlapping jobs, both named here so the claim is checkable rather than asserted. ✓ (corrected)
- **One uncertainty vocabulary.** Per-dimension mean + one standard deviation (MU-1), from the baselines to the fixtures to both unrigged models to every judge computation. The spread is a one-step claim, and the judge grades it only one step ahead (design-review-011). ✓
- **One serializer.** Every byte-compared artefact goes through the cross-cutting canonical serializer; reporting adds none of its own. ✓
- **One refusal discipline.** Missing baseline, missing verdict field, prereg violation, gate failure — all stop the run before output exists; nothing degrades silently. ✓
- **One pre-registration mechanism.** MU-6 and JU-11 share the same git-timestamp machinery rather than two bespoke checks; since design-review-011 the same run-time certification also covers the code (the code lock and the measurement definitions) and the freeze's public witness. ✓
- **Tension found and resolved during synthesis:** cross-cutting ADR-002 said canonical serialization covers "every artefact NF-1 compares"; reporting ADR-R5 scopes byte-identity to the verdicts, the manifest (with the machine description, `code_commit` and `changed_since_freeze` set aside), `results.html` (the marked block that prints those two fields set aside), the captions and the SVG charts, excluding PNG encoding (design-review-011). These are consistent — NF-1's own wording covers *verdicts* — but the exclusion is now stated openly in the reporting spec and the README obligation, rather than discovered by a sceptic. Resolution: reporting's scoping stands; no spec change needed beyond the disclosure it already carries.
- **Residual asymmetry, accepted:** the judge defines its own input dataclasses instead of importing shared types — a deliberate duplication paid for NF-6 (cross-cutting ADR-003 records it). It is the design's one repetition, and it is load-bearing. ✓

Verdict: the system reads as one mind's design. The single idea it expresses everywhere: **decide the rules first, in writing, then let arithmetic apply them — and refuse loudly rather than improvise.**

---

## Changelog

| Version | Date | Change |
|---|---|---|
| 1.0 | 2026-08-25 | Initial version, synthesised after all four domain specs were individually approved. |
| 1.1 | 2026-08-25 | Design-review fixes (design-review-001): corrected the "no second metric exists anywhere" overclaim (CRPS and RMS distance are both genuinely in use, for distinct purposes); updated the container view to the harness-owned envelope; added ADR-J7 to Key Decisions. |
| 1.2 | 2026-08-30 | Design-review-002 (Round 2): version references updated to the v1.2 spec suite; NF-4 description updated to the redesigned local-terms-file scan; no new conceptual-integrity finding — Round 1's fix held under independent re-check. |
| 1.3 | 2026-08-30 | Design-review-003 (Round 3, dual/blind): version references updated to the v1.3 spec suite; no new conceptual-integrity finding. |
| 1.4 | 2026-08-31 | Design-review-004 repair session: version references updated to the v1.4 spec suite (worlds v1.3); §4's NF-4 line rewritten — the "CI" enforcement layer was a phantom contradicted by this document's own System Context and is deleted from the design, leaving the two real local layers. |
| 1.5 | 2026-08-31 | Design-review-005 repair: version references → v1.5 suite (worlds v1.4); envelope diagram field `name`→`model_name`; §2 judge-isolation note updated to the runtime-harness-is-load-bearing / static-gate-is-lint reframe; §4 NF-4 line notes the newly-disclosed web-UI/no-pre-push bypasses. |
| 1.6 | 2026-08-31 | Design-review-006 repair: version references → v1.6 suite; §2 purity-harness note updated to mutate-in-place (Round 6 executed the `sys.modules`-swap failing). (Changelog row added in v1.7 — design-review-007 found v1.6 stamped the banner and change note but never added this table row.) |
| 1.7 | 2026-08-31 | Design-review-007 repair (execution-verified): version references → v1.7 suite; §2 judge-isolation note corrected to tripwire-plus-byte-identity-backstop (BC-4 — Round 7 executed `ctypes`/`getrandom` escapes the in-process harness cannot catch, so the "complete" claim is dropped); the missing v1.6 changelog row added (I1). |
| 1.8 | 2026-08-31 | Design-review-008 repair (execution-verified): version references → v1.8 suite; §2 updated for the generalized purity guards (every reachable binding, not just the first) and the narrowed residual (`getrandom()` route now closed); the `out/`-ownership decision made the container diagram's existing `[reporting]───▶[out/]` path true in the prose too, no diagram change needed. |
| 1.9 | 2026-09-28 | Design-review-010 fix-check: NF-2 line restated with its purpose and the measured envelope (the "two orders of magnitude" claim withdrawn); models row counts four fixtures and names the recipe revision; banner versions refreshed. |
| 2.0 | 2026-12-26 | Design-review-011 (owner-triaged; backlog A49): only what A49 made stale — step-1 grading (ADR-J4 row, §6), freeze integrity (ADR-M3/M5 rows, §1), the three hook layers and the zero-terms refusal (§4), NF-1 scope, the ADR-J7 count, `wmj verify`'s wider comparison, the NF-2 envelope, `published/`. |

---

*Developed using the Grounded Vibe Methodology*
