# World Model Judge — a checker for learned simulators

A deterministic harness that issues a **verdict** on a learned simulator: how
far ahead it can be believed, for which task, measured against what, and with an
explicit list of what was never tested.

The source thesis is the essay *Words Are a Menu. The World Is Not.* Its claim:
evaluation metrics for learned simulators exist in fragments across separate
fields, but the **institution** does not — nobody independent owns the number,
has to report it, or can force a stop when it crosses a line. Banking built that
institution for financial models. Meteorology built the measurement discipline.
Neither has been pointed at world models.

**The product is the judging.** The models being judged are deliberately
trivial, because the judging is the scarce thing. This is not a world model,
not a chatbot, and not an attempt to advance simulation.

---

## Read `REMEMBER.md` next — before doing anything

**`REMEMBER.md` is this project's memory.** It holds every standing rule, every
decision waiting on the owner, everything deferred to a later stage (by
chunk), and every promise made to the owner. Read it at the start of every
session. When an item closes, move it to its *Closed* section; when anything
new is deferred, add it the same day. A deferral that is not in that file will
be forgotten.

## Standing gates — read before doing anything

- **The build is finished and published (2026-12-28).** The one judged run
  has been made. `prereg/` never changes again, nothing is re-run to get a
  better result, and `published/` (verdicts, manifest, results, charts) is
  never edited. Code under `src/` changes only for a logged crash fix that
  alters no measurement. Any new build work goes through `/gvm-build`, one
  chunk at a time, with the independent review loop to zero
  Critical/Important.
- **This judge can have no margin of error** (the owner's words). Verify by
  running things, not by reasoning about them.
- **Every step must be explained in plain English, inside the artefacts.** The
  user must be able to narrate what was built to other people; a working thing
  they cannot explain has failed its purpose. This is a functional requirement
  (NF-5 territory), not a tone preference. Every requirement in this repo
  carries an "In plain words" line — keep that pattern in every new document.
- **Auto-commit and push at milestones.** The user does not run git commands.
- **Confidentiality is absolute (NF-4).** The repo is public from its first
  commit. Nothing from the author's professional context — no internal figures,
  no employer name, no internal team or committee names. Banking practice is
  described from published public sources only (SR 11-7 — since superseded by
  SR 26-2 — and SS1/23). There is no window in which a mistake could be quietly
  fixed.
- **Never edit an already-reviewed spec to match code mid-build.** Record the
  correction in `build/spec-corrections-backlog.md` for the next design review.

---

## Scope decisions already made — do not re-litigate

| Decision | Why it was made |
|---|---|
| **Two worlds**: predator-prey *and* double pendulum | The user chose both over a recommendation to defer the pendulum. Predator-prey drifts apart slowly; the pendulum is chaotic. Having both forces the judge to separate *the model is wrong* from *the world is unpredictable*, and stops the judge being secretly specialised to one world. |
| **Every world has an action lever** | Without it this is a time-series backtester and the project's name is a lie. The judge must always grade `state + action → next state`. |
| **Truth and model share one integrator and step size** | Named in the essay as a trap. If they differ, every chart measures the integrator rather than the model — and still looks plausible. Enforced by test (WD-3), never by convention. |
| **Trust horizons are task-relative** | Each world declares a tight-tolerance control task and a loose-tolerance planning task. "Trusted for 14 steps" is unsayable without naming the task. |
| **At least two *unrigged* models** | Matched on accuracy, differing only in how they derive uncertainty (self-predicted error bar vs ensemble disagreement). This is what makes the headline claim possible: ordinary error ranks them equal, the judge does not. |
| **Deliberately-broken models are fixtures, never findings** | Detecting a failure you engineered is a passing unit test. Presenting it as a discovery would destroy the project's credibility faster than anything else. Labelled as fixtures in code, docs, and on charts (MU-4, RP-8). |
| **Recipes and expected rankings recorded before judging** | MU-6 and JU-11. A model tuned until its verdict looks good is a fixture in disguise; thresholds moved after seeing results are not thresholds. |

---

## Two design decisions that came from the expert panels

Both would have been missed otherwise, and both change behaviour:

- **Sharpness is reported alongside calibration (JU-5).** A model predicting
  "somewhere between zero and a million" is perfectly calibrated and useless.
  Without this rule the judge rewards hedging and the vaguest model wins.
- **Calibration uses a strictly proper scoring rule (JU-4).** With the wrong
  scoring rule an overconfident model scores well *by being overconfident* —
  the exact failure this project exists to catch.

And one honesty requirement pointed at ourselves: **every verdict states the
judge's own limits (JU-10)** — this method validates the middle of the
distribution, not the tails, which is where the damage happens (Rebonato); and
a toy world validates the harness, not the field (Derman).

---

## Layout

```
REMEMBER.md                     the project's memory — read every session
requirements/requirements.md    requirements (v1.5, approved)
requirements/wordsareamenu.html the essay, draft v2.7 (the build must keep its promises)
risks/risk-assessment.md        four product risks, written before requirements
test-cases/test-cases.md        test cases (v1.8)
specs/                          the technical spec suite + implementation guide
design-review/, code-review/    review reports; reviews/calibration.md tracks them
build/prompts/, build/handovers/  one prompt + one handover per built chunk
build/spec-corrections-backlog.md  spec fixes found while building (for Round 10)
prereg/                         committed pre-registration (recipe, prediction, thresholds), frozen 2026-12-28
published/                      the judged run and its outcome page
src/wmj/                        the code: worlds, models, judge, harness, reporting
tests/                          unit tests and gates
```

Build state (2026-12-28): all planned chunks built; the judged run is published. Phase 3 (the models and the
harness around them): P3-C01 to P3-C10, its wiring audit (passed) and its independent
code review (code-review-002: 0 Critical, 6 Important, all fixed). Phase 4 (the judge):
P4-C01 (the input and verdict doors), P4-C02 (skill), P4-C03 (calibration, sharpness), P4-C04
(exceptions), P4-C05 (error curve, climatology agreement, trust horizons), P4-C05b (the harness's
climatology table and measured bins) and P4-C06 (blindness and purity gates, five review passes) are
done and reviewed to zero Critical/Important each; the Phase 4 wiring audit passed (matrix rows owed,
backlog A38). The Phase 4 independent code review (code-review-003, 2026-10-22: Merge with caveats) is
closed — its Critical (the exception test now uses the joint 90% region, backlog A39) and Important
findings are fixed. Phase 5 (reporting) built: P5-C01 (style + captions; the fixture label is enforced
at save time), P5-C02 (Chart 1, the exception plot), P5-C03 (Chart 2 at full scope, Chart 3
calibration; Chart 3's caption amended by owner decision, A39 item 23) and P5-C04 (Chart 4 comparison
table, `results.html` with the model card, `writer.py` the sole writer of `out/`; owner decisions on the
disagreement rule and caption, A39 items 24–30) are done and reviewed to zero Critical/Important
(2026-10-24 to 10-27); the Phase 5 wiring audit passed (matrix rows owed, backlog A40), and the Phase 5 independent code review (code-review-004, 2026-10-27: Merge with caveats; 0 Critical, 8 Important, seven fixed and one deferred by owner decision, backlog A41) is closed. Phase 6 (full wiring) under way: P6-C01a (the orchestration loop, `harness/trials.py`) done 2026-11-07 after five review passes. It brought two owner decisions for the next design review before the freeze: the warm start, and D22 (a one-step error bar graded many steps out; backlog A43). P6-C01b (`wmj run`, `wmj verify`, `wmj list-models`; `wmj run` refuses until the freeze exists) done 2026-12-21 after five review passes; the run seed is now pre-registered in the recipe (owner decision, backlog A45). The Phase 6 wiring audit passed on 2026-12-22 (backlog A46). P6-C02a (the confidentiality scan, commit hooks and startup gates) done 2026-12-26 after six review passes (backlog A47); the owner still has to add the private terms (REMEMBER D23). P6-C02b (the spec pages generated from their Markdown and fingerprinted, the dependency and import-budget gates, the README pinned by tests) done 2026-12-26 after five review passes (backlog A48). Design review Round 11 (2026-12-26, pre-freeze: Build with caveats; 4 Critical and 16 Important, all decided as fix by the owner; backlog A49) settled D22 (error bars graded at step 1 only), D21 (a movement check added), MU-5 (publish and mark), the code lock and four freeze safeguards. P6-C02c (the A49 measurement corrections: step-1 grading, the movement check and its mark, pendulum 0.89, capped horizons, the thirteen JU-10 sentences, the forced step-1 kick, the fx-brittle latch, the step-1 hedge threshold; freeze conditions 2 and 3 met) done 2026-12-26 after three review passes (backlog A50). P6-C02d (freeze integrity: the run-time checks, the code lock and the loaded-code check, MU-5 publish and mark, the wider `wmj verify`, the pre-push hook, the end-to-end timing — 636–651 s against 600 s, kept and disclosed by owner decision; freeze condition 4 met) done 2026-12-28 after five review passes (backlog A51). The independent code fix-check (freeze condition 1) passed on 2026-12-28 after two passes (backlog A52). D23 closed, the freeze made (12de591) and P6-C03, the one judged run, done and published on 2026-12-28 (`published/`; backlog A53): the pre-registered prediction did not hold as a general claim, and it is published as it came out. `prereg/` never changes again. `main` was brought up to date the same day. The licence is Apache 2.0 (owner decision, same day; `NOTICE` lists what it does not cover). Next: the follow-up post, the human read-throughs (REMEMBER §3). Owner decisions D19 (disclosed; prediction unchanged) and D21 (agreement mark measured
from the true world: pendulum 1.63; the test is weak and its statistic goes to the next design review)
were settled on 2026-10-22, after an independent fix-check of code-review-003. Round 10 design review closed 2026-09-28. Owner decisions D17/D18
were applied on 2026-10-04 (`subsample_pairs` now 100,000). The freeze
(`prereg/FREEZE`) was made on 2026-12-28. NF-1 is narrowed:
byte-identity holds on the same CPU family and library build (backlog A29) — see
`REMEMBER.md` §3 and §7. `HANDOVER.md` is a historical record
up to 2026-08-31.

The dominant risk is not technical: it is that on a clean toy world every model
passes and the judge never says anything surprising. Requirements MU-5 and MU-6
exist specifically to give that risk a chance to resolve honestly.

---

## Method

Built with the Grounded Vibe Methodology (`/gvm-*` skills, committed at
`.claude/skills/` — project-scoped, so any session on this repo has them).
The pipeline, end to end: risk assessment → requirements → test cases → tech
spec → eleven design-review rounds (Round 9, 2026-09-04: "Build with caveats",
the first verdict that cleared the build; Round 10, 2026-09-28, on the
training-recipe revision; Round 11, 2026-12-26, before the freeze) → build
(Phases 1–6, each chunk reviewed to zero Critical/Important, with four
independent code reviews) → the freeze → one judged run → publication
(2026-12-28). The detail is in the build state above and in `REMEMBER.md`.

The five project-specific expert-scoring files (`model-risk-world-model-judge.md`,
`forecast-verification.md`, `ai-evaluation.md`, `world-models.md`,
`predictive-neuroscience.md`) referenced by requirements.md's Expert Panel
table exist and are scored, at `.claude/skills/gvm-design-system/references/industry/`
— an earlier version of this note flagged them as missing; they were
regenerated and verified later in the same session that wrote this
correction, including catching and fixing a collision where a project-
specific file was initially written over GVM's generic `model-risk.md`
(restored; the project-specific one lives at the World-Model-Judge-suffixed
filename instead).

**Update (30 Aug 2026):** five of the `/gvm-*` skills were upgraded from a
newer GVM version found in a sibling repo (`oza977-max/ai-raf-precheck`,
public, confidentiality-scanned before import): `gvm-design-review`,
`gvm-code-review`, `gvm-doc-review`, `gvm-site-survey` (each gained new
defect-class panels — Security and ATAM-driven Quality-Attribute panels
for design review), and `gvm-graph` (new — the fan-out/verify/merge
orchestration engine that wide review phases now dispatch through, with
independent blind verification built into the pattern rather than
deferred to a later review round). All five still depend on the same
`gvm-design-system/references/` library already in this repo. A sixth
skill from that source, `verify`, was deliberately **not** imported — it
is a project-specific verification checklist for that other repo's own
product, not portable methodology.
