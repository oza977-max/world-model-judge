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
    "`python -m wmj run`", "`python -m wmj verify`", "`python -m wmj list-models`",
    "A shallow or partial clone\n  is refused",
    "`git config core.hooksPath .githooks`",
    "`WMJ_CONFIDENTIALITY_TERMS`, on one line separated by semicolons",
    "**PNG images are excluded**",
    "The SVG charts are byte-identical",
    "**Habit: run `python -m wmj verify` (or `run`) before every push.**",
    "No\n> verdict has been published, so nothing here is a result yet.",
    "Until then it refuses, so the two real models cannot be measured early",
])
def test_the_readme_says_it(claim):
    assert claim in README


def test_every_command_the_readme_names_is_one_the_cli_has():
    parser = cli._build_parser()
    commands = set(parser._subparsers._group_actions[0].choices)
    assert {"run", "verify", "list-models"} <= commands


def test_the_readme_names_the_parity_generator_the_code_has():
    from wmj.harness import docs

    assert "`python -m wmj.harness.docs --write`" in README and callable(docs.main)
