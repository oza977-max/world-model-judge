"""TC-NF3-01: the project needs only the libraries it promises (NF-3; cross-cutting ADR-001, Dependency Budget).

In plain words: the project promises to need two libraries to run (numpy, matplotlib) and one to test (pytest).
These tests read the actual dependency files and check that promise, so a new library cannot arrive unnoticed.
"""

from __future__ import annotations

import re
import tomllib
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = {"numpy", "matplotlib"}
DEV = {"pytest"}


def _name(requirement: str) -> str:
    return re.split(r"[\s<>=!~;\[(]", requirement.strip(), maxsplit=1)[0].lower().replace("_", "-")


def required_closure(roots: set[str]) -> set[str]:
    """The packages `roots` need, and what those need, read from the installed packages' own metadata."""
    seen, todo = set(), list(roots)
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        try:
            requires = distribution(name).requires or []
        except PackageNotFoundError:
            continue
        todo += [_name(r) for r in requires if "extra ==" not in r]  # an optional extra is not required
    return seen


def lock_names(text: str) -> set[str]:
    return {_name(line) for line in text.splitlines() if line.strip() and not line.startswith("#")}


def test_tc_nf3_01_the_manifest_names_exactly_the_promised_libraries():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert {_name(r) for r in project["dependencies"]} == RUNTIME
    assert {_name(r) for r in project["optional-dependencies"]["dev"]} == DEV
    assert set(project["optional-dependencies"]) == {"dev"}


def test_tc_nf3_01_the_lock_holds_only_the_promised_libraries_and_what_they_require():
    locked = lock_names((ROOT / "requirements.lock").read_text(encoding="utf-8"))
    allowed = required_closure(RUNTIME | DEV)
    assert RUNTIME | DEV <= locked
    assert locked - allowed == set(), f"in the lock but required by nothing promised: {sorted(locked - allowed)}"


def test_the_gate_fails_on_a_planted_extra_dependency():
    locked = lock_names("numpy==1.26.4\nmatplotlib==3.11.1\npytest==9.1.1\nrequests==2.32.0\n")
    assert locked - required_closure(RUNTIME | DEV) == {"requests"}


@pytest.mark.parametrize("line, name", [("numpy>=1.26,<2.0", "numpy"), ("python_dateutil==2.9", "python-dateutil"),
                                        ("Pillow==12.3.0", "pillow"), ("pytest ; extra == 'x'", "pytest")])
def test_requirement_names_are_read_the_way_pip_reads_them(line, name):
    assert _name(line) == name
