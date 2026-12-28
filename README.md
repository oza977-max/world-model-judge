# World Model Judge

**A checker that decides how far ahead a learned simulator can be believed.**

> **Status: built, run once for real, and published (28 December 2026).** The prediction, the recipe and the pass
> marks were locked in public first; then the judge was run once, and the result was published as it came out.
> Start with [what was predicted and what the judge found](published/outcome.md). The full result is
> `published/results.html`.

## What the run found

- **Two models scored almost the same, but their error bars did not deserve the same belief.** On the foxes-and-rabbits
  world, starting where they were trained, both models said "90% sure", which should be wrong about 20 times in 200.
  One was wrong 124 times, the other 6. Neither passed: one was far too sure of itself, the other too cautious.
- **Good at home did not guarantee good away.** Starting the pendulum nearly upside down, both learned models did worse
  than a forecast that says "nothing will change".
- **Our own prediction did not hold as a general claim.** We predicted that the ensemble's error bars would be the
  more honest ones. By our count that was so in three places out of six. It is published as it came out.

These are two toy worlds and small networks. Nothing here says anything about a real world model.

This is a small worked example, meant to be checked, reused and argued with. The
[outcome page](published/outcome.md) ends with what it leaves open.

---

## The problem, plainly

Imagine a machine that has never been told how foxes and rabbits work, but has
watched them for a while and now tries to guess what happens next — including
what happens *if you interfere*, say by removing some rabbits.

That is a miniature version of what the AI field calls a **world model**:
something that predicts what the world does next, rather than what word comes
next in a sentence.

It is easy to check whether one guess was right. It is much harder to check what
happens when the machine feeds its own guesses back into itself — guessing
tomorrow from today's guess, then the day after from tomorrow's — because small
errors pile up. Ten steps out it can be confidently describing a world that does
not exist.

**This project builds the checker, not the guessing machine.**

## The four questions the judge asks

1. Is this machine better than doing nothing at all?
2. How fast does it go wrong as it predicts further ahead — and is that worse
   than the world's own natural unpredictability?
3. When it says it is confident, is it actually right that often?
4. At what point should you stop believing it — and stop believing it *for which
   purpose*?

## Where the method comes from

Banks have asked these questions about their own models for decades, because
confident models once lost them enormous amounts of money. They have independent
teams who check, they count the times a model was wrong when it claimed to be
sure, and they have limits that force action when the count gets too high.

Weather forecasters built the measuring techniques — never scoring a forecast
against perfection, always against a reference; separating whether a stated
confidence was honest from whether it was useful; and switching from grading
individual forecasts to grading statistics once prediction becomes impossible.

Neither discipline has been pointed at world models. That gap is what this fills,
at the smallest honest scale we could find.

## What it will and will not do

**Will:** grade simple simulators of two toy systems — predator-prey populations
and a double pendulum — where the true answer is always known, and issue a
verdict stating how far ahead each can be trusted, for which task, against which
baseline, and with an explicit list of what was never tested.

**Will not:** build or improve a world model, touch video or robotics data, or
say anything about whether any real world model is trustworthy. The models being
judged here are deliberately trivial, because the judging is the scarce thing.

## Honest limits

- A toy world validates the checker. It proves nothing about the field.
- This kind of checking is strongest on ordinary cases and weakest on rare
  disasters — which is exactly where the damage happens.
- The judge is plain arithmetic. Its only judgement calls are where its
  thresholds sit, and those are written down before any results are seen.

## The two commands

| Command | What it does |
|---|---|
| `python -m wmj run` | The owner's command. Judges every model on both worlds and writes `out/`: charts, verdict files, a run manifest and `results.html`. It needs the owner's private confidentiality terms, and refuses without them. |
| `python -m wmj verify` | The reader's command, the only one a reader needs, and it runs without the private terms. Runs everything again in a temporary folder and compares the result, byte for byte, with the published copies in `published/`: every verdict file, the run manifest, `results.html`, every chart caption and every SVG chart. It names every difference. Then it checks that the code in this checkout is the code that made the published run. |

`python -m wmj list-models` prints the models the run would judge.

**What `wmj verify` sets aside, and nothing else.** In the run manifest: the machine description
(`runtime_fingerprint`), and the code record, which is the commit that ran (`code_commit`) and the code files
changed since the freeze (`changed_since_freeze`). In `results.html`: the block that prints the code record,
exactly between its two markers, `<!-- wmj:code-record:begin -->` and `<!-- wmj:code-record:end -->`, and only
when it is compared with this run's page. Against the published manifest it is checked: the published
block must be, byte for byte, what the page prints for that manifest's `code_commit` and `changed_since_freeze`.
It prints each set-aside value instead of hiding it. The PNG charts are checked for presence only (see below).

The code record is set aside because the results are published by a later commit than the one that ran. In its
place, `wmj verify` compares the code under `src/`, `pyproject.toml` and `requirements.lock` in this checkout with
the code at the published `code_commit`, and names every file that differs. It also checks the published
`changed_since_freeze` against what git says changed.

### When it refuses to run

The recipes, the expected rankings and the pass marks were written down before any result was seen
(`prereg/`). They count only once they are frozen, by committing the file `prereg/FREEZE`. That was done on
28 December 2026, once, before the judged run.

After its startup checks (below), `wmj run` checks that the freeze exists, that nothing in `prereg/` has changed
since, and that the freeze came before the run. Without a freeze it refuses, so the two real models cannot be
measured early and the experiment cannot be tuned to its result. Even the random seed is fixed in the frozen
recipe. `wmj verify` refuses too, where no real run has been published in `published/`.

With the freeze in place, `wmj run` still refuses, before any model is built and naming what failed, unless:

- the owner's private confidentiality terms are loaded (a scan with nothing to look for would always say clean);
- nothing under `src/`, `pyproject.toml` or `requirements.lock` is uncommitted or untracked (the code lock);
- the code Python loaded is this checkout's: the `wmj` package from its own `src/wmj/`, and no module from
  anywhere else inside the checkout (a stray `numpy.py` at its top, say), the Python installation aside;
- the freeze commit has been pushed, so it is public before the run (nothing is fetched to check this);
- this machine is the recipe's `reference_environment` in all five fields of its description;
- every setting in the recipe's "Measurement definitions" section, and every training constant, equals the value
  the code really uses;
- no maths-library override is set: any `NPY_*` or `OPENBLAS_*` variable, except the `OPENBLAS_NUM_THREADS=1`
  that `python -m wmj` sets itself.

Once every model of a world is built, and before any of them is run on a test trial, it also refuses unless the
models found that are neither a baseline nor a fixture are exactly the recipe's two unrigged models.

`wmj verify` refuses the same maths-library overrides, code loaded from anywhere but this checkout, and anything
under `src/wmj/` that git does not track, with two exceptions only: the byte-code caches Python writes itself in
`__pycache__` folders, and the private terms file. That stops an untracked file from running when the judge looks
for its models or loads the rest of its own modules. It cannot stop a file that shadows one of the modules the
command line loads at start-up, which runs before any check can look, so run `wmj verify` in a fresh clone of the
published commit. It never refuses another machine: it says which of the five fields differ from the recipe's
`reference_environment`.

### What you need

- **A full clone of the repository.** `git clone` with its default settings is fine. A shallow or partial clone
  is refused, because checking the freeze needs the whole history.
- **Python 3.11** (the version it is built and tested on), and the pinned libraries: `pip install -r requirements.lock`, then
  `pip install --no-deps -e .`
- **The one-time hook setup** in each clone: `git config core.hooksPath .githooks`, which turns on the commit,
  merge and push hooks. `wmj run` and `wmj verify` refuse until it is done.
- **For `wmj run` only: the owner's private confidentiality terms** (see "Confidentiality" below). A reader does
  not need them: `wmj verify` runs without them.

## Reproducibility, exactly

- **Byte for byte, by design.** Running the same commit twice on the same CPU family with the same library
  build is meant to give byte-identical verdict files, run manifest, results page, captions and SVG charts.
  That is what `wmj verify` checks. Checked with the real models on 28 December 2026: the published run
  and nine complete re-runs, each in its own process, gave identical bytes. Eight of the nine were made from a fresh
  clone of this repository, set up as described above. All ten ran on the same machine.
- **Charts.** The SVG charts are byte-identical across runs too.
- **PNG images are excluded** from the byte-for-byte promise: image encoders are not guaranteed to write the
  same bytes. The pictures `results.html` shows are these PNGs, and `wmj verify` checks them for presence only.
  Their SVG twins, the same charts written by the same code, are checked byte for byte, so a reader who doubts
  a picture on the page should compare it with its SVG.
- **Another machine.** On a different processor or library build the numbers can differ in the last digits.
  The run manifest records the machine (`runtime_fingerprint`), and `wmj verify` says when the machines
  differ. The published run is the first one completed on the recipe's `reference_environment`, the only
  machine set-up `wmj run` accepts.

## Confidentiality

The repository is public from its first commit, so nothing from the author's professional context may ever
appear in it. Three checks guard that:

- **The commit hooks** search each ordinary commit and merge before it is made: its files, file names, message
  and author. A rebase, cherry-pick, revert, `git am` or `--no-verify` skips them. They
  search for a private list of forbidden terms, and for internal-network host names. They refuse to run at all
  with no terms configured.
- **The pre-push hook** (`.githooks/pre-push`, the third hook layer) searches everything a push would publish,
  before it leaves the machine: every commit in each pushed range, with its message, its author and committer,
  and every file and file name in its tree, and the name of each pushed branch or tag, with the name, tagger and
  message of each annotated tag. A tag that points at a file or a folder instead of a commit is refused, because
  its content is in no commit and so could not be searched: the hook publishes only tags on commits. So a commit
  that skipped the commit hooks is still searched when it is pushed. It names where a match is, never the term, and it too
  refuses to run with no terms configured. `git push --no-verify` skips it.
- **`wmj run` and `wmj verify`** repeat the whole search, history included, every time, even if the hooks were
  never switched on. They say what they searched: "startup checks passed — the confidentiality scan used N
  private term(s) and the generic patterns". `wmj verify` runs with no terms configured, so that anyone can
  check a published run; then only the generic patterns are searched, and the line says so. `wmj run` refuses
  with no private terms loaded.

The private terms are never in the repository. Put them in the environment variable
`WMJ_CONFIDENTIALITY_TERMS`, on one line separated by semicolons, in your private environment settings. Or put
them in `src/wmj/harness/confidentiality_terms.local.txt`, which git ignores; see
`confidentiality_terms.example.txt` beside it.

**Habit: after any change made outside this checkout, run `python -m wmj verify` (or `run`),** and read its
first line. The hooks only see what passes through a checkout where they are switched on. `wmj verify` is the
only check that also covers an edit made on GitHub's website (once you have pulled it) and a push made with
`git push --no-verify`. What matters is the first line,
"startup checks passed", with the number of private terms you expect. A problem found instead reads "refused —
startup checks failed" and lists where.

## Repository

```
requirements/   the requirements, each with a plain-English restatement
risks/          the four ways this project could fail, assessed up front
specs/          the technical specification (Markdown, plus generated HTML pages)
prereg/         the pre-registration: recipe, predictions and pass marks, frozen before any run
published/      the judged run: outcome page, results page, charts, verdict files, run manifest
src/wmj/        the code: worlds, models, judge, harness, reporting
tests/          the tests and gates
build/          the build record: one prompt and one handover per chunk, and the corrections backlog
REMEMBER.md     the project's working memory: open decisions and deferred work
CLAUDE.md       project context and standing rules
```

The HTML pages under `specs/` and `requirements/` are generated from their Markdown by
`python -m wmj.harness.docs --write`, except the essay, `requirements/wordsareamenu.html`, which is written by
hand. Each page carries the SHA-256 fingerprint of the Markdown it came from,
and a check refuses any page that has drifted.

## Licence

**In plain words: take it, change it, build on it, even in a product you sell. Keep the notices and say what
you changed.** The code, documents and published results are under the [Apache License 2.0](LICENSE), copyright
2026 oza977-max. Two things are not covered: the Grounded Vibe Methodology files in `.claude/skills/`, which are
other people's work, and the essay, `requirements/wordsareamenu.html`, which you may quote and link to but
should ask before republishing. [NOTICE](NOTICE) says the same.

Built with the Grounded Vibe Methodology.
