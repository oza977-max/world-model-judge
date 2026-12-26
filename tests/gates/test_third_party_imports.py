"""Every library the code imports is one the dependency budget names (NF-3, ADR-001; P6-C02b review).

In plain words: the dependency check reads the project's two dependency files. But the code could import a
library that is installed only because matplotlib needs it (Pillow, say) without anyone adding it to those
files. This test reads every `import` in the code itself and refuses any library outside the budget: numpy and
matplotlib for the code; those plus pytest and packaging for the tests.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
# mpl_toolkits ships inside matplotlib; it is not a separate library.
ALLOWED = {"src": {"numpy", "matplotlib", "mpl_toolkits", "wmj"},
           "tests": {"numpy", "matplotlib", "mpl_toolkits", "wmj", "pytest", "packaging", "tests"}}


def top_level_imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def outside_budget(folder: str) -> dict[str, set[str]]:
    found = {}
    for path in sorted((ROOT / folder).rglob("*.py")):
        extra = top_level_imports(path) - sys.stdlib_module_names - ALLOWED[folder]
        if extra:
            found[path.relative_to(ROOT).as_posix()] = extra
    return found


@pytest.mark.parametrize("folder", ["src", "tests"])
def test_every_import_is_the_standard_library_or_in_the_budget(folder):
    assert outside_budget(folder) == {}


def test_the_check_sees_an_undeclared_import(tmp_path):
    planted = tmp_path / "planted.py"
    planted.write_text("import numpy\nfrom PIL import Image\nimport dateutil.parser\nfrom . import sibling\n"
                       "from mpl_toolkits.mplot3d import Axes3D\n")  # part of matplotlib: allowed
    assert top_level_imports(planted) - sys.stdlib_module_names - ALLOWED["src"] == {"PIL", "dateutil"}
