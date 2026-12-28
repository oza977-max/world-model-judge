"""The README's claims are pinned to what the code does (NF-5: no claim exceeds the evidence).

In plain words: the README tells a newcomer how to run the judge, what it needs and what is reproducible. These
tests pin each of those sentences, check the commands it names are the ones the code really has, and check that
sentences made untrue by later work are gone, so the README and the code cannot drift apart unnoticed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from wmj.harness import cli

README = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("claim", [
    ("| `python -m wmj run` | The owner's command. Judges every model on both worlds and writes `out/`: charts, "
     "verdict files, a run manifest and `results.html`. It needs the owner's private confidentiality terms, and "
     "refuses without them. |"),
    ("| `python -m wmj verify` | The reader's command, the only one a reader needs, and it runs without the private "
     "terms. Runs everything again in a temporary folder and compares the result, byte for byte, with the published "
     "copies in `published/`: every verdict file, the run manifest, `results.html`, every chart caption and every "
     "SVG chart. It names every difference. Then it checks that the code in this checkout is the code that made "
     "the published run. |"),
    "They count only once they are frozen, by committing the file `prereg/FREEZE`.",
    "Without a freeze it refuses, so the two real models cannot be\nmeasured early",
    "`wmj verify` refuses too, where no real run has been published in `published/`.",
    "A shallow or partial clone\n  is refused",
    "`git config core.hooksPath .githooks`",
    "`WMJ_CONFIDENTIALITY_TERMS`, on one line separated by semicolons",
    "**PNG images are excluded**",
    # review of P6-C02d, pass 3, 3B-1 (owner decision: disclose): the page shows the PNGs, verify compares the SVGs
    ("- **PNG images are excluded** from the byte-for-byte promise: image encoders are not guaranteed to write the\n"
     "  same bytes. The pictures `results.html` shows are these PNGs, and `wmj verify` checks them for presence only.\n"
     "  Their SVG twins, the same charts written by the same code, are checked byte for byte, so a reader who doubts\n"
     "  a picture on the page should compare it with its SVG."),
    "The SVG charts are byte-identical",
    "**Status: built, run once for real, and published (28 December 2026).**",  # P6-C03
    "[what was predicted and what the judge found](published/outcome.md)",
    "the published run\n  and nine complete re-runs, each in its own process, gave identical bytes.",
    "except the essay, `requirements/wordsareamenu.html`, which is written by\nhand.",
    "A rebase, cherry-pick, revert, `git am` or `--no-verify` skips them.",
    # P6-C02d (reporting ADR-R5; stages A-D): who runs which command, what verify compares and sets aside, what
    # `wmj run` refuses, and the pre-push hook
    "**What `wmj verify` sets aside, and nothing else.**",
    "(`runtime_fingerprint`), and the code record, which is the commit that ran (`code_commit`) and the code files\n"
    "changed since the freeze (`changed_since_freeze`).",
    "It prints each set-aside value instead of hiding it. The PNG charts are checked for presence only",
    # review of P6-C02d, pass 1, B-1: the block is set aside against this run only, and checked against its manifest
    "and only\nwhen it is compared with this run's page. Against the published manifest it is checked: the published\n"
    "block must be, byte for byte, what the page prints for that manifest's `code_commit` and `changed_since_freeze`.",
    "`wmj verify` compares the code under `src/`, `pyproject.toml` and `requirements.lock` in this checkout with\n"
    "the code at the published `code_commit`, and names every file that differs.",
    "It also checks the published\n`changed_since_freeze` against what git says changed.",
    "With the freeze in place, `wmj run` still refuses, before any model is built and naming what failed, unless:",
    "- the owner's private confidentiality terms are loaded",
    "- nothing under `src/`, `pyproject.toml` or `requirements.lock` is uncommitted or untracked (the code lock);",
    "- the freeze commit has been pushed, so it is public before the run (nothing is fetched to check this);",
    "- this machine is the recipe's `reference_environment` in all five fields of its description;",
    "- every setting in the recipe's \"Measurement definitions\" section, and every training constant, equals the value\n"
    "  the code really uses;",
    # code fix-check pass 1, R2-2: the roster check runs once the models are built, so it has its own timing
    "Once every model of a world is built, and before any of them is run on a test trial, it also refuses unless the\n"
    "models found that are neither a baseline nor a fixture are exactly the recipe's two unrigged models.",
    "- no maths-library override is set: any `NPY_*` or `OPENBLAS_*` variable, except the `OPENBLAS_NUM_THREADS=1`\n"
    "  that `python -m wmj` sets itself.",
    # review of P6-C02d, pass 1, A-1: the code Python loaded must be this checkout's, for both commands
    "- the code Python loaded is this checkout's: the `wmj` package from its own `src/wmj/`, and no module from\n"
    "  anywhere else inside the checkout (a stray `numpy.py` at its top, say), the Python installation aside;",
    # review of P6-C02d, passes 3 and 4: verify (no code lock) refuses everything untracked under src/wmj/ but two
    # exceptions, and says plainly what it cannot stop (a file shadowing a start-up module): use a fresh clone
    "`wmj verify` refuses the same maths-library overrides, code loaded from anywhere but this checkout, and anything\n"
    "under `src/wmj/` that git does not track, with two exceptions only: the byte-code caches Python writes itself in\n"
    "`__pycache__` folders, and the private terms file. That stops an untracked file from running when the judge looks\n"
    "for its models or loads the rest of its own modules. It cannot stop a file that shadows one of the modules the\n"
    "command line loads at start-up, which runs before any check can look, so run `wmj verify` in a fresh clone of the\n"
    "published commit. It never refuses another machine: it says which of the five fields differ from the recipe's\n"
    "`reference_environment`.",
    "which turns on the commit,\n  merge and push hooks.",
    "**For `wmj run` only: the owner's private confidentiality terms**",
    "build is meant to give byte-identical verdict files, run manifest, results page, captions and SVG charts.\n"
    "  That is what `wmj verify` checks.",
    "The published run is the first one completed on the recipe's `reference_environment`, the only\n"
    "  machine set-up `wmj run` accepts.",
    "Three checks guard that:",
    "**The pre-push hook** (`.githooks/pre-push`, the third hook layer) searches everything a push would publish,",
    "every commit in each pushed range, with its message, its author and committer,\n"
    "  and every file and file name in its tree, and the name of each pushed branch or tag, with the name, tagger and\n"
    "  message of each annotated tag.",
    "A tag that points at a file or a folder instead of a commit is refused, because\n"
    "  its content is in no commit and so could not be searched: the hook publishes only tags on commits.",
    "It names where a match is, never the term, and it too\n  refuses to run with no terms configured. "
    "`git push --no-verify` skips it.",
    "`wmj verify` runs with no terms configured, so that anyone can\n  check a published run; then only the generic "
    "patterns are searched, and the line says so. `wmj run` refuses\n  with no private terms loaded.",
    "**Habit: after any change made outside this checkout, run `python -m wmj verify` (or `run`),**",
    "`wmj verify` is the\nonly check that also covers an edit made on GitHub's website (once you have pulled it) and "
    "a push made with\n`git push --no-verify`.",
])
def test_the_readme_says_it(claim):
    assert claim in README


def test_every_wmj_command_the_readme_gives_is_one_the_cli_accepts():
    import re

    commands = re.findall(r"python -m wmj ([a-z-]+(?: --[a-z-]+)*)", README)
    assert {"run", "verify", "list-models"} <= set(commands)
    parser = cli._build_parser()
    for command in commands:
        parser.parse_args(command.split())  # an unknown command or option exits: the test fails


def test_every_module_command_the_readme_gives_exists_with_its_options():
    import importlib
    import re

    for module, options in re.findall(r"python -m (wmj\.[a-z_.]+) ?((?:--[a-z-]+ ?)*)", README):
        importlib.import_module(module)
        if module == "wmj.harness.docs":
            assert options.split() in (["--write"], ["--check"], ["--check", "--staged"])


def test_the_startup_line_the_readme_quotes_is_what_the_commands_print(monkeypatch, tmp_path):
    from wmj.harness import confidentiality, run

    monkeypatch.setenv(confidentiality.TERMS_ENV, "qwvmplxt;jorplzz")
    assert run.scan_coverage(tmp_path) == "the confidentiality scan used 2 private term(s) and the generic patterns"
    assert "startup checks passed — the confidentiality scan used N\n  private term(s) and the generic patterns" in README


@pytest.mark.parametrize("stale", [
    "but then only the generic patterns are searched",  # `wmj run` now refuses with no private terms (TC-NF4-05)
    "With no terms configured they still run",
    # P6-C03: the freeze and the judged run exist
    "not yet run for real",
    "nothing here is a result yet",
    "refuses to run today",
    "Today both commands then refuse",
    "can only happen after the\n  freeze",
    "before every push,**",  # the pre-push hook now searches every push itself (TC-NF4-04)
    "Two checks guard that:",
    "compares the verdict files and the run manifest (its machine description aside)",  # verify compares more now
    # code fix-check pass 1, R2-2: this check is made after the models are built, not before
    "- the models found that are neither a baseline nor a fixture are exactly the recipe's two unrigged models;",
])
def test_the_readme_no_longer_says_what_stages_a_to_d_made_untrue(stale):
    assert stale not in README


def test_the_result_the_readme_quotes_is_the_published_one():
    """The two numbers in "What the run found" are read back from the published verdict files (NF-5)."""
    import json

    published = Path(__file__).resolve().parents[2] / "published"
    observed = {}
    for model in ("ensemble", "direct"):
        verdict = json.loads((published / "verdicts" / f"lv-{model}.json").read_text(encoding="utf-8"))["verdict"]
        cells = [c for c in verdict["exceptions"]["per_task"] if c["region"] == "training"]
        assert cells and all((c["n_trials"], c["expected"]) == (200, 20.0) for c in cells)
        (observed[model],) = {c["observed"] for c in cells}
    assert (f"wrong about 20 times in 200.\n  One was wrong {observed['ensemble']} times, the other "
            f"{observed['direct']}.") in README


def test_what_the_readme_says_verify_sets_aside_is_what_verify_sets_aside():
    from wmj.harness import run
    from wmj.reporting import page

    assert run.SET_ASIDE == ("runtime_fingerprint", "code_commit", "changed_since_freeze")
    for key in run.SET_ASIDE:
        assert f"(`{key}`)" in README
    assert f"`{page.CODE_RECORD_BEGIN}` and `{page.CODE_RECORD_END}`" in README
    assert run.PNG == ".png" and set(run.CODE_BLOCK) == {page.CODE_RECORD_BEGIN.encode(), page.CODE_RECORD_END.encode()}


def test_the_code_paths_and_overrides_the_readme_names_are_the_ones_the_code_checks():
    from wmj.harness import freeze_integrity

    assert freeze_integrity.LOCKED_PATHS == ("src", "pyproject.toml", "requirements.lock")
    assert freeze_integrity.OVERRIDES_REFUSED == ("NPY_*", "OPENBLAS_* (except OPENBLAS_NUM_THREADS=1)")
    assert len(freeze_integrity.REFERENCE_FIELDS) == 5  # "all five fields"


def test_the_pre_push_hooks_own_header_says_what_it_refuses():
    text = (Path(__file__).resolve().parents[2] / ".githooks" / "pre-push").read_text(encoding="utf-8")
    assert "A tag that points at a file or a folder instead of a commit is refused" in text
    assert "the hook publishes only tags on commits" in text


def test_the_hooks_the_readme_names_are_the_ones_the_startup_gates_require():
    from wmj.harness import run

    assert set(run.HOOKS) == {"pre-commit", "commit-msg", "pre-merge-commit", "pre-push"}
    assert (Path(__file__).resolve().parents[2] / ".githooks" / "pre-push").is_file()
