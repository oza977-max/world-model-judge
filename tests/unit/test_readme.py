"""The README's claims are pinned to what the code does (NF-5: no claim exceeds the evidence).

In plain words: the README tells a newcomer how to run the judge, what it needs and what is reproducible. These
tests pin each of those sentences, and check the commands it names are the ones the code really has, so the
README and the code cannot drift apart unnoticed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from wmj.harness import cli

README = (Path(__file__).resolve().parents[2] / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("claim", [
    ("| `python -m wmj run` | Judges every model on both worlds and writes `out/`: charts, verdict files, a run "
     "manifest and `results.html`. |"),
    ("| `python -m wmj verify` | The sceptic's command. Runs everything again in a temporary folder and compares "
     "the verdict files and the run manifest (its machine description aside), byte for byte, with the published "
     "copies in `published/`, naming every difference. |"),
    "They count only once they are frozen, by committing the file `prereg/FREEZE`.",
    "Until then it refuses, so the two real models cannot be\nmeasured early",
    "`wmj verify` refuses too, until a real run has been published in `published/`.",
    "A shallow or partial clone\n  is refused",
    "`git config core.hooksPath .githooks`",
    "`WMJ_CONFIDENTIALITY_TERMS`, on one line separated by semicolons",
    "**PNG images are excluded**",
    "The SVG charts are byte-identical",
    "**Habit: run `python -m wmj verify` (or `run`) before every push,** and read its first line.",
    "but then only the generic patterns are searched, and the line says so.",
    "No\n> verdict has been published, so nothing here is a result yet.",
    "except the essay, `requirements/wordsareamenu.html`, which is written by\nhand.",
    "A rebase, cherry-pick, revert, `git am` or `--no-verify` skips them.",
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
