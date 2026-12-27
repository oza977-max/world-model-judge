# Pre-registered ranking prediction

**In plain words:** this is the prediction we commit to *before* seeing any
judged result — which of the two unrigged models the judge will rank better,
and why. Writing it down in advance is the whole point: if the judge later
contradicts it, both the prediction and the result are published unchanged
(MU-6 / TC-MU6-02). A prediction edited after the fact is not a prediction.

The two unrigged contestants are **direct** and **ensemble** (named here so
`check_prereg` can confirm each was declared in advance — TC-MU6-03).

## The prediction

By ordinary one-step error, **direct** and **ensemble** are expected to be a
statistical tie — they share the same architecture, data, and training, and
differ only in how they derive their uncertainty (direct predicts its own
error bar from a variance head; ensemble reads its spread from the
disagreement among five members). That tie is the point: the pre-registered
`matching_margin` of 0.05 is what we require their one-step skill scores to
fall within, per task and region (TC-MU5-01).

**Where we predict they diverge — the headline (MU-5):** the two will *not*
be ranked equal by the judge, because the judge grades calibration and
sharpness, not just error. We predict that **ensemble's disagreement-based
spread is better calibrated than direct's self-predicted error bar**, and so
**ensemble earns the longer trust horizon**.

**Why we expect this (reasoning rewritten 2026-09-28, before any training —
see the note at the end):** direct's error bar is something it *learned to
say*: its variance head is trained on the training pairs, so it can only
report the kind of error it saw there. Nothing in its training tells it
when it is somewhere it has never been. The ensemble's spread is not
learned — it is the disagreement between five networks that start from
different random weights. Where the data pinned the answer down, they
agree; where the data was thin, they drift apart. So we expect direct's
intervals to be too narrow exactly where it matters — **out of region, and
at longer horizons where one-step errors compound** — while the ensemble's
widen there. We expect this to show most on the predator–prey control task
(tight tolerance, where a too-narrow interval is punished fastest) and in
the out-of-region trials of both worlds.

We record this now, before any judged run, precisely so that a contrary
result (direct better calibrated, or the two genuinely indistinguishable on
calibration too) cannot be quietly reinterpreted as what we "expected." Both
outcomes will be published.

## What would make this prediction wrong

- If, in some task and region, the two models are *not* accuracy-matched
  (their one-step skill difference against a baseline is 0.05 or more:
  matched means strictly less than 0.05), that cell is published unchanged
  and marked
  "not accuracy-matched; the headline comparison is not claimed here".
  Nothing is refused, re-tuned or re-run, and the recipe does not change
  (publish and mark, revised 2026-12-27; see the note at the end).
- If the judge ranks direct's calibration at or above ensemble's, the
  prediction is contradicted — and is published as contradicted.

## Revision note (2026-09-28 — before any model was trained or judged)

The prediction itself is unchanged: ensemble better calibrated, ensemble
the longer trust horizon. Only its *reasoning* was rewritten. The first
version leaned on a known weakness of plain Gaussian NLL training, which
makes a variance head overconfident. The recipe now trains direct with
β-NLL (design-review-010), which reduces that weakness, so the old reasoning
no longer described the recipe it was written against. The owner chose to
keep the prediction and restate why. No model had been trained, and no
result of any kind existed, when this was written — which is what keeps it
a prediction.

## Disclosure (2026-10-22 — before the freeze, before any model was judged; owner decision D19)

**In plain words:** while building the ensemble, we looked at how honest both
models' error bars were on the held-out training pairs, and the answer went
against this prediction. We are saying so here, and we are leaving the
prediction exactly as it was.

What was seen (`build/measurements/p3-c04-model-b-real-run.md`, 2026-10-04):
on the 10,000 held-out pairs, which are one-step and from the training region
(not evaluation trials), **direct's error bars were close to honest** (z
standard deviation 0.80–0.98; 82–90% of truths inside one error bar), and
**the ensemble's were too narrow** (z standard deviation up to 3.8 on
predator–prey; 22–48% inside one error bar on the quantities it
under-states). That is the opposite of the prediction above, measured on
the easiest ground: one step, inside the training region.

What we did: nothing. No model, recipe key or threshold was changed because
of it, and the prediction is deliberately **not** revised. Revising it now
would turn a prediction into a description of something already seen. The
prediction is about out-of-region trials and longer horizons, which nobody
has looked at. If the judge confirms the held-out picture there too, the
prediction is published as contradicted (MU-6). The verdict's list of the
judge's own limits also records that this look happened.

## Note (2026-12-27 — before the freeze, before any model was judged; design review Round 11)

**In plain words:** the way the judge grades error bars changed before
anything was judged, so this note says how each part of the prediction above
will now be read. The prediction itself is unchanged.

Detail: `build/spec-corrections-backlog.md` A49 items 1, 4 and 8; owner
decision D22.

1. **Two separate claims.** Since D22, a model's error bar is graded one
   step ahead only, the only step for which it states one (MU-1: the next
   state). The trust horizon is graded on the best guess alone, fed back
   into the model over the whole rollout; the error bar plays no part in it.
   So "ensemble's spread is better calibrated than direct's" (calibration,
   at step 1) and "ensemble earns the longer trust horizon" (the best guess,
   over many steps) are two claims, each judged on its own. The "and so"
   that joins them above is our reasoning, not something the judge measures.
   Each is published as confirmed or contradicted by itself; one can hold
   while the other fails.
2. **The D19 look bears on the in-region, step-1 result.** The disclosure
   above (owner decision D19, 2026-10-22) records a look at both models'
   error bars on the 10,000 held-out training pairs
   (`build/measurements/p3-c04-model-b-real-run.md`, 2026-10-04): one step
   ahead, inside the training region, where direct's error bars were close to
   honest and the ensemble's too narrow. Calibration is now graded at
   exactly that kind of point for the training region: one step ahead of
   starts drawn from inside it. So, for the training region, the
   calibration claim is no longer a blind test. The look was made on held-out training pairs, not on the
   evaluation trials, but it already points against the prediction there, and
   a judged result that agrees with it is not fresh evidence. Only the
   out-of-region step-1 results test the calibration claim on ground nobody
   has looked at.
3. **One clause is no longer graded.** The reasoning above says we expect
   direct's intervals to be too narrow "out of region, and at longer horizons
   where one-step errors compound". The part "at longer horizons where
   one-step errors compound" is no longer graded: no error bar is graded
   beyond step 1, so whether direct's intervals are too narrow many steps
   out is never measured. The same holds for "and longer horizons" in the
   D19 disclosure's "The prediction is about out-of-region trials and longer
   horizons, which nobody has looked at". What remains graded of that
   sentence is its "out of region" part, at step 1. Likewise, the next
   sentence's "most on the predator–prey control task (tight tolerance, where
   a too-narrow interval is punished fastest)": a step-1 error bar is graded
   the same way for both tasks of a world, so a task's tolerance no longer
   bears on calibration, only on the trust horizon.
4. **MU-5: publish and mark.** The first bullet of "What would make this
   prediction wrong" used to say that if the two models were not
   accuracy-matched, judging would not proceed and the recipe would be
   revised and re-run. That rule could never be followed: the match is
   computed from evaluation trials, which nobody may measure before the
   freeze, and after the freeze the recipe never changes (A49 item 4). It now
   says what `wmj run` does: the match is computed after judging for every
   task, region and baseline, strictly less than 0.05 to count; a cell that
   is not matched is published unchanged and marked
   "not accuracy-matched; the headline comparison is not claimed here";
   nothing is re-run. The bullet was rewritten in place; nothing else above
   was.
