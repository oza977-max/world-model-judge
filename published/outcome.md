# The outcome: what was predicted, and what the judge found

**In plain words:** before anything was judged, we wrote down which of our two real models the judge would rate
better, and locked it in public. This page puts that prediction next to the result. The prediction, taken as a
general claim, did not hold. Its half about honest error bars held in three places out of six and failed in the other
three. Its half about trust horizons was not established: of twelve comparisons, five went the predicted way, two went
the other way, and five could not be decided. Nothing was re-run or changed because of it.

- **The prediction:** [`prereg/prediction.md`](../prereg/prediction.md), locked by commit `12de591` on 2026-12-28.
- **The run:** the only one made, from that same commit, on the same day, after the lock was public. It took 463
  seconds on a 4-core cloud machine, against a budget of 600. No code changed between the lock and the run.
- **The check:** nine complete re-runs, each in its own process, gave exactly the same files as the published run (the
  PNG pictures aside, which are not compared). Eight were made from a fresh copy of the public repository. All were on
  the same machine.
- **The result:** [`results.html`](results.html), with every number in [`verdicts/`](verdicts/). It was committed,
  unedited, before this page was written.

Written on 2026-12-28, after the result was known. The results come from the published files; the run time comes from
the log of the run, which is not published. Where a comparison was chosen after seeing the result, this page says so.

## The two models

Both learn to guess the next moment of a toy world: foxes and rabbits (`lv`), or a double pendulum. Both also say how
sure they are, as an error bar. They differ in where the error bar comes from:

- **direct** is one network that states its own error bar.
- **ensemble** is five networks; its error bar comes from how much the five disagree.

Each world is tested in three places: at home (`training`, starts like the ones the models learned from) and in two
unfamiliar places. Each world also has a lever that something outside can pull: removing some animals, say, or kicking the
pendulum's pivot. And each has two tasks, which differ in how far off a forecast may be: **control** (little room for error)
and **planning** (more room).

The models are compared with two simple rules: **"nothing will change"** (the files call it
`persistence`) and **"carry on in a straight line"** (`linear`).

## 1. "The two will tie on ordinary accuracy" — half right

Their one-step scores had to be within 0.05 of each other, measured against both simple rules, to count as matched. That
held in 6 of the 12 task-and-place combinations. In the other 6 the results are published and marked, and no headline
comparison is claimed there. The ensemble's score was better everywhere, matched or not. That score also takes in the
error bar: nearly upside down, the ensemble's best guess on its own was typically the worse one (0.0061 against 0.0037).

| World | Place | Matched? |
|---|---|---|
| foxes and rabbits | home | yes |
| foxes and rabbits | unusual lever pulls (`out-large-action`) | yes |
| foxes and rabbits | unusually big swings (`out-high-amplitude`) | **no** |
| pendulum | home | **no** (missed only against the straight-line rule: 0.064) |
| pendulum | unusual lever pulls (`out-large-action`) | yes |
| pendulum | nearly upside down (`out-near-inverted`) | **no** |

Both tasks of a world give the same answer, so each row stands for two combinations.

## 2. "The ensemble's error bars are more honest" — contradicted as a general claim

A model that says "I am 90% sure" should be wrong about 20 times in 200. This is how often each was wrong, one step
ahead:

| World | Place | Should be | ensemble | direct | Closer to honest |
|---|---|---|---|---|---|
| foxes and rabbits | home (matched) | 20 | 124 | 6 | **direct** |
| foxes and rabbits | unusual lever pulls (matched) | 20 | 138 | 179 | ensemble |
| foxes and rabbits | unusually big swings | 20 | 200 | 200 | neither |
| pendulum | home | 20 | 19 | 1 | ensemble |
| pendulum | unusual lever pulls (matched) | 20 | 180 | 177 | too close to call |
| pendulum | nearly upside down | 20 | 0 | 200 | ensemble |

The prediction file says the prediction is contradicted "if the judge ranks direct's calibration at or above
ensemble's". It did not say how to combine six places, which measure to use, or how to compare two models that both
fail. Counting place by place, by how close the misses are to 20, is our reading, chosen after the result was known. On
that reading, direct was level or ahead in three places of six, two of them among the three matched ones. (The judge's
other honesty figures, its coverage numbers, give the same order, except for the pendulum's unusual lever pulls. There
the order depends on which level of confidence is checked, which is another reason to call that row too close.)

By the judge's own pass band (12 to 29), which was fixed beforehand, only one entry in the whole table passes: the
ensemble on the pendulum at home. The other eleven are all outside even the warning band (8 to 35).

What else a fair reader should know:

- **The two home rows are not fresh evidence.** While building, we had looked at both models' error bars on data like
  this. We said so in the prediction file before the lock, and left the prediction alone. The four unfamiliar places
  were the blind test. There the prediction held in two and failed in two.
- **One of the three wins is a doubtful one.** Nearly upside down, the ensemble was never wrong, because its error bars
  were too wide. The judge marked it red and flagged it as possible hedging, the only such flag in the run.
- **Our reason held only in part.** We expected the ensemble's error bars to widen in unfamiliar places while direct's
  stayed too narrow. Direct's were too narrow in all four. The ensemble's did grow by a larger factor, but from a much narrower
  start: in two of the four places they were still narrower than direct's. In three of the four they were far too
  narrow, and in the fourth too wide.
- **We expected the effect to show most on the foxes-and-rabbits control task.** That could not be tested for honesty:
  error bars are graded the same way for both tasks of a world, as a note in the prediction file said before the lock.
- **Part of the reason was never tested.** We also expected direct's error bars to be too narrow many steps ahead. The
  judge grades error bars one step ahead only, as a note in the prediction file said before the lock.

## 3. "The ensemble earns the longer trust horizon" — not established

The trust horizon is how many steps ahead a model's typical (middle) run stays within the task's tolerance, so up to
half the runs may already be outside it. "At least" means the typical run was still inside when the test ended.

| World and task | Place | ensemble | direct | Longer |
|---|---|---|---|---|
| foxes and rabbits, control and planning | home (matched) | at least 700 | at least 700 | cannot tell |
| foxes and rabbits, control and planning | unusual lever pulls (matched) | at least 700 | at least 700 | cannot tell |
| foxes and rabbits, control | unusually big swings | 279 | 12 | ensemble |
| foxes and rabbits, planning | unusually big swings | 398 | 258 | ensemble |
| pendulum, control | home | at least 5,000 | 2,285 | ensemble |
| pendulum, planning | home | at least 5,000 | at least 5,000 | cannot tell |
| pendulum, control | unusual lever pulls (matched) | 1,938 | 1,549 | ensemble |
| pendulum, planning | unusual lever pulls (matched) | 4,053 | 3,994 | ensemble, barely |
| pendulum, control | nearly upside down | 8 | 13 | **direct** |
| pendulum, planning | nearly upside down | 56 | 62 | **direct** |

Of twelve combinations, the ensemble was longer in five, direct in two, and five could not be told apart because both
models outlasted the test. Among the six matched ones it was two, none and four. Those two are both in one place, and
one of them (4,053 against 3,994) is too small to lean on: the judge states no uncertainty for a trust horizon.

## 4. What this run shows about judging

**Two models can score almost the same and still differ in how far their error bars can be believed.** At home with the
foxes and rabbits, the two were matched. Yet the ensemble's "90% sure" was wrong 124 times in 200, and direct's 6 times.
Neither passed: the ensemble was far too sure of itself, and direct was too cautious. The score alone would not have
shown this. We had seen the same pattern before the lock, so it illustrates the point; it is not a discovery.

**Good at home did not guarantee good away.** Nearly upside down, both learned models did worse than "nothing will
change": their scores against it were −2.7 and −2.9, where zero means no better. On the control task there, the ensemble
was trusted for 8 steps and direct for 13, against 40 for "nothing will change" and 128 for the straight-line rule. The
straight-line rule also scored better than both learned models one step ahead, there and with the foxes and rabbits'
unusually big swings. Unusual lever pulls did far less damage: both models kept a score of 0.96 or more in both worlds.

**In an unfamiliar place, neither real model's error bar could be believed.** Both were marked red in all four.

These hold for small networks in two toy worlds. They are not evidence about any real world model.

## 5. What the result does not settle

- **The headline comparison is not made by the comparison tables.** Those rank models by accuracy and by trust horizon,
  not by honesty of error bars. In neither world do they call the two real models equal in accuracy and different in
  trust. One caption compares direct with the straight-line rule instead, and rests on a single step (13 against 12). The
  other compares the two simple rules.
- **"Ordinary error" in the tables is not the best guess alone.** It is a standard forecasting score (CRPS) that also
  takes in the error bar. It matters: on the pendulum at home, the straight-line rule's best guess was typically closer
  one step ahead than either learned model's, yet it ranks seventh, because its error bar is far too wide. "Matched on
  accuracy" uses the same score.
- **Some tests were too easy.** On the pendulum planning task at home, "nothing will change" also lasted the full 5,000
  steps. With the foxes and rabbits, both real models outlasted the test at home and under unusual lever pulls. So did a
  test model that ignores the lever, which was caught only by the separate lever check and by its scores one step ahead.
- **One run, one seed.** The seed is the number that fixes every random draw. It was locked in advance so that we could
  not pick a lucky one. The cost is that nothing here says how much the numbers would move with another seed.
- **The judge's own limits** are printed at the top of `results.html`, including that one author built both the models and
  the judge.

## 6. The deliberately broken test models

These check the instrument. A fault found in them is not a finding.

| Test model | Built to be | What the judge said |
|---|---|---|
| `fx-overconfident` | accurate, but far too sure | Caught at home in both worlds: wrong 145 and 72 times in 200, where 20 is honest. |
| `fx-honest-rough` | rougher, but honest | Passed at home in both worlds (15 and 13). Red in all four unfamiliar places, because it is built on direct, whose own error bars fail there. |
| `fx-brittle` | good at home, and to answer "nothing changes" away | Scored exactly like direct at home. Worse than "nothing will change" in all four unfamiliar places. Nearly upside down it still beat both real models, which says how badly they did there. |
| `fx-action-blind` | ignores the lever | Flagged in both worlds by the lever check. |

## A small worked example: what it shows, and what it leaves open

This project is one small example of what judging a learned simulator could look like: a prediction locked in public, a
judge that cannot see whose model it is grading, pass marks fixed beforehand, and a result published whichever way it
came out. It shows that this can be done, and that it tells you things an accuracy table does not.

We declared the safeguards complete on 27 December 2026, on purpose. The build had already grown past the smallest honest
version, because a public prediction has to survive a sceptic. More checks would have made this one example harder to
doubt. They would not have made it say more. The known gaps are listed here and in the project's records instead.

It leaves most of the subject open. Some questions this run raises:

1. How should two models be compared when both fail the honesty test?
2. How should an error bar grow over a long forecast? This judge grades only the first step.
3. How certain is a trust horizon, and how should that be stated?
4. How do you choose a task hard enough that doing nothing cannot pass it?
5. What does an ensemble need so that its error bar widens by the right amount, not just in the right direction?
6. Who should own a judge like this, separately from the people who build the model, and who can act on a bad verdict?

The code, the locked prediction and every number are here to be checked, reused and argued with.
`python -m wmj verify` rebuilds the whole result and compares it with these files. Expect an exact match only on the same
processor family and library versions; elsewhere the last digits can differ.
