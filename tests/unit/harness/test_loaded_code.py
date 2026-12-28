"""The code that runs is the code that was locked (review of P6-C02d, pass 1, A-1; ADR-003 "Freeze integrity" 1).

In plain words: the code lock, the recorded `code_commit` and `wmj verify`'s code check all look at the folder
`wmj` is run from. But Python can load its code from somewhere else: an install pointing at another copy of the
repository, a `PYTHONPATH`, or a stray file such as `numpy.py` at the top of the checkout (`python -m` looks there
first). Then other code would run under a clean folder's commit. So before any model is built, `wmj run` and
`wmj verify` check what Python really loaded (`freeze_integrity.check_loaded_code`):
- the `wmj` package itself must be the one in this checkout's `src/wmj/`; a `wmj` from a second checkout (through
  `PYTHONPATH`, or through the editable install, which points at the main checkout) is refused, naming both paths;
- no module loaded may come from anywhere else inside the checkout (outside `src/wmj/` and outside the Python
  installation itself); a planted root-level `numpy.py` that quietly passes the real numpy through is refused,
  naming the module and its path;
- the normal case passes: the run goes on to its later checks;
- a stray file never runs before the code lock can refuse it (review of P6-C02d, pass 2, 2A-1): the check imports
  only the modules git tracks under `src/wmj/`, and in `wmj run` it comes after the code lock. An untracked
  `src/wmj/zz_scratch.py` (a syntax error, a silent `SystemExit(0)`, a marker written, or the code lock replaced)
  is refused by the lock in `wmj run`, naming it, and never runs. A tracked module that fails to import (or is
  missing from disk) is a refusal naming it, never a traceback, never an exit 0;
- `wmj verify` has no code lock. So before importing anything the check refuses any file under `src/wmj/` that
  git does not track and that Python could import as code, naming it (review of P6-C02d, pass 3, A3-1). These
  tests reach past the roster: the copied code's `run_trials` is stopped before any model is built (`STOP`), and
  the recipe, prediction and thresholds are the real ones, so every check before the run passes on a clean copy;
- pass 4 closed the class with two rules, each tested on its own. Rule 1: a judged run finds its models by
  importing only the `wmj.models` modules git tracks, never by walking the folder. Rule 2: every path under
  `src/wmj/` that git does not track is refused, whatever its shape (a link to a folder, a nested repository, a
  package named `__pycache__`, a note), but a real byte-code cache and the private terms file.

These tests copy this checkout's whole `src/wmj/` into a frozen throwaway repository (the private terms file is
never copied or read) and run the real `python -m wmj run` and `python -m wmj verify` there, in a subprocess whose
`PYTHONPATH` names the copy's own `src`, which is how a real run in that checkout imports its code. "The normal case
passes" is shown by the run going past this check and stopping at a later one, the measurement definitions (the
throwaway recipe pins the tests' small sizes, the copied code its real ones): every check before it has passed,
and no model is built. The invented private term, "qwvmplxt", is set in each subprocess's environment only (not
the usual "zorbaquix": the copied scanner names that one in its own comments, and the startup scan would find it).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit.harness.test_run_command import ROOT, _frozen_repo
from wmj.harness import confidentiality, run

TERM = "qwvmplxt"  # invented; not "zorbaquix", which the copied scanner's own comments name
LOADED = "the code Python loaded is not this checkout's"  # the start of both refusals
LATER = "the recipe pins trials_per_region"  # the measurement-definitions refusal: past every earlier check
UNTRACKED = "under src/wmj/ that git does not track"  # the untracked-path refusal (passes 3 and 4)
SHADOW = '''"""A planted shadow of numpy: `python -m` puts the current folder first on sys.path, so this file is found
first. It loads the real numpy under its own name and passes everything through, so nothing visibly breaks."""
import importlib.machinery
import importlib.util
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.machinery.PathFinder.find_spec(
    "numpy", [p for p in sys.path if os.path.abspath(p or os.curdir) != _here])
_shadow = sys.modules["numpy"]
_real = importlib.util.module_from_spec(_spec)
sys.modules["numpy"] = _real
_spec.loader.exec_module(_real)
sys.modules["numpy"] = _shadow
globals().update({k: v for k, v in vars(_real).items()
                  if k not in ("__name__", "__file__", "__spec__", "__loader__", "__cached__")})
'''


def _code_files():
    """This checkout's `src/wmj/`, file by file: no byte-code cache, and never the private terms file (not read)."""
    files = {}
    for path in sorted((ROOT / "src" / "wmj").rglob("*")):
        relative = path.relative_to(ROOT).as_posix()
        if relative == confidentiality.LOCAL_TERMS.as_posix() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.is_file():
            files[relative] = path.read_bytes().decode("utf-8")
    return files


@pytest.fixture(scope="module")
def code_files():
    return _code_files()


def _checkout(tmp_path, code_files, *, published=False):
    """A frozen throwaway repository holding a full copy of this checkout's code, its freeze pushed to `origin`."""
    repo, _sha = _frozen_repo(tmp_path, files=code_files)
    if published:  # the smallest published set `wmj verify` accepts before its run
        for folder in ("verdicts", "charts", "captions"):
            (repo / "published" / folder).mkdir(parents=True)
        (repo / "published" / "run-manifest.json").write_text("{}")
        (repo / "published" / "results.html").write_text("")
    return repo


def _wmj(repo, command, *, pythonpath):
    """`python -m wmj <command>` run in `repo`, importing its code from `pythonpath` (None: no PYTHONPATH at all,
    so `wmj` comes from wherever the installed package points)."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", confidentiality.TERMS_ENV)}
    env[confidentiality.TERMS_ENV] = TERM
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if pythonpath is not None:
        env["PYTHONPATH"] = str(pythonpath)
    return subprocess.run([sys.executable, "-m", "wmj", command], cwd=repo, env=env, capture_output=True, text=True,
                          check=False, timeout=600)


@pytest.mark.parametrize("command", ["run", "verify"])
def test_the_normal_case_passes_the_check_and_goes_on_to_the_later_ones(tmp_path, code_files, command):
    repo = _checkout(tmp_path, code_files, published=command == "verify")
    result = _wmj(repo, command, pythonpath=repo / "src")
    assert result.returncode == 1 and f"wmj {command}: refused" in result.stderr, result.stderr
    assert LOADED not in result.stderr and LATER in result.stderr, result.stderr
    assert not (repo / "out").exists()


@pytest.mark.parametrize("command", ["run", "verify"])
def test_a_wmj_loaded_from_a_second_checkout_is_refused_naming_both_paths(tmp_path, code_files, command):
    repo = _checkout(tmp_path, code_files, published=command == "verify")
    other = tmp_path / "second-checkout"
    shutil.copytree(repo / "src", other / "src")  # the same code, byte for byte, but not this checkout's
    result = _wmj(repo, command, pythonpath=other / "src")
    assert result.returncode == 1 and f"wmj {command}: refused" in result.stderr, result.stderr
    assert LOADED in result.stderr, result.stderr
    assert str((other / "src" / "wmj" / "__init__.py").resolve()) in result.stderr
    assert str((repo / "src" / "wmj" / "__init__.py").resolve()) in result.stderr
    assert not (repo / "out").exists()


def test_a_wmj_from_the_editable_install_of_another_checkout_is_refused(tmp_path, code_files):
    """No PYTHONPATH: the installed package is an editable install of the main checkout, so that is the `wmj` that
    loads, not the throwaway checkout's: refused, naming both."""
    repo = _checkout(tmp_path, code_files)
    result = _wmj(repo, "run", pythonpath=None)
    assert result.returncode == 1 and LOADED in result.stderr, result.stderr
    assert str((ROOT / "src" / "wmj" / "__init__.py").resolve()) in result.stderr
    assert str((repo / "src" / "wmj" / "__init__.py").resolve()) in result.stderr


@pytest.mark.parametrize("command", ["run", "verify"])
def test_a_planted_root_level_numpy_shadow_is_refused_naming_the_module_and_its_path(tmp_path, code_files, command):
    """`numpy.py` at the top of the checkout, untracked and outside the code lock: `python -m` finds it first, and it
    passes the real numpy through, so the run would work, on code nobody locked."""
    repo = _checkout(tmp_path, code_files, published=command == "verify")
    (repo / "numpy.py").write_text(SHADOW, encoding="utf-8")
    result = _wmj(repo, command, pythonpath=repo / "src")
    assert result.returncode == 1 and f"wmj {command}: refused" in result.stderr, result.stderr
    assert "loaded from inside this checkout but outside src/wmj" in result.stderr, result.stderr
    assert f"numpy ({(repo / 'numpy.py').resolve()})" in result.stderr, result.stderr
    assert not (repo / "out").exists()


def test_a_module_planted_anywhere_in_the_checkout_and_loaded_is_refused(tmp_path, code_files):
    """Any planted module, not only a shadow: a `sitecustomize.py` in a folder of the checkout that `PYTHONPATH`
    names is loaded by Python itself at startup, before `wmj` runs."""
    repo = _checkout(tmp_path, code_files)
    (repo / "tools").mkdir()
    (repo / "tools" / "sitecustomize.py").write_text('"""Loaded by Python at startup."""\n', encoding="utf-8")
    result = _wmj(repo, "run", pythonpath=os.pathsep.join([str(repo / "src"), str(repo / "tools")]))
    assert result.returncode == 1 and "outside src/wmj" in result.stderr, result.stderr
    assert f"sitecustomize ({(repo / 'tools' / 'sitecustomize.py').resolve()})" in result.stderr, result.stderr


def test_this_checkout_with_its_own_virtual_environment_inside_it_passes_the_check():
    """The real checkout keeps its libraries in `.venv/`, inside the checkout: the Python installation's own modules
    are not code the lock covers, so they are not refused. Only the check runs here, never `wmj run`."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe = ("import sys, numpy, matplotlib\nfrom pathlib import Path\nfrom wmj.harness import freeze_integrity\n"
             "freeze_integrity.check_loaded_code(Path.cwd())\n"
             "print('passed', Path(numpy.__file__).resolve().is_relative_to(Path.cwd().resolve()))\n")
    result = subprocess.run([sys.executable, "-c", probe], cwd=ROOT, env=env, capture_output=True, text=True,
                            check=False, timeout=300)
    assert result.returncode == 0, result.stderr
    in_checkout = Path(sys.prefix).resolve().is_relative_to(ROOT.resolve())  # true here: the case worth testing
    assert result.stdout.split() == ["passed", str(in_checkout)]


def test_the_check_is_in_the_documented_order_for_both_commands():
    """After the code lock (review of P6-C02d, pass 2, 2A-1): the lock reads git only and runs no code, so an
    untracked file is refused before the loaded-code check imports anything."""
    names = [name for name, _who in run.CHECK_ORDER]
    position = next(i for i, name in enumerate(names) if name.startswith("the code Python loaded"))
    assert run.CHECK_ORDER[position][1] == "both"
    assert names[position - 1].startswith("the code lock") and names[position + 1].startswith("the freeze commit")
    # before the roster is built, in both commands: the untracked-path refusal comes first (review of P6-C02d,
    # pass 3, A3-1); since pass 4 the judged roster imports only tracked modules too (Rule 1), so each guards alone
    roster = next(i for i, name in enumerate(names) if name.startswith("every model the recipe names as unrigged"))
    assert position < roster and run.CHECK_ORDER[roster][1] == "both"
    assert "untracked" in names[position]


# ---- review of P6-C02d, pass 2, 2A-1: a stray file is never run before the code lock can refuse it -------------

STRAY = "src/wmj/zz_scratch.py"  # untracked: never committed in the throwaway checkout


def _strays(marker):
    """Four untracked files that would each do harm if imported: a syntax error (a raw traceback), a silent
    `SystemExit(0)` (`wmj run` exiting 0 having done nothing; `wmj verify` exiting 0 having compared nothing), a
    marker written (code that ran), and the code lock itself replaced before it runs."""
    mark = f"open({str(marker)!r}, 'w', encoding='utf-8').write('ran')\n"
    return {
        "a-syntax-error": "def broken(:\n",
        "a-silent-exit": mark + "raise SystemExit(0)\n",
        "a-marker": mark,
        "the-lock-replaced": "from wmj.harness import freeze_integrity\n"
                             "freeze_integrity.check_code_lock = lambda repo: None\n" + mark,
    }


STRAY_KINDS = ["a-syntax-error", "a-silent-exit", "a-marker", "the-lock-replaced"]


@pytest.mark.parametrize("kind", STRAY_KINDS)
def test_wmj_run_refuses_an_untracked_file_by_the_code_lock_without_running_it(tmp_path, code_files, kind):
    """`wmj run`: the code lock comes first and names the untracked file; the file never ran (no marker)."""
    repo = _checkout(tmp_path, code_files)
    marker = tmp_path / "it-ran"
    (repo / STRAY).write_text(_strays(marker)[kind], encoding="utf-8")
    result = _wmj(repo, "run", pythonpath=repo / "src")
    assert result.returncode == 1 and "wmj run: refused" in result.stderr, (result.returncode, result.stderr)
    assert "the code lock" in result.stderr and f"{STRAY} (untracked)" in result.stderr, result.stderr
    assert "Traceback" not in result.stderr, result.stderr
    assert not marker.exists()
    assert not (repo / "out").exists()


@pytest.mark.parametrize("kind", STRAY_KINDS)
def test_wmj_verify_refuses_an_untracked_file_naming_it_without_running_it(tmp_path, code_files, kind):
    """`wmj verify` has no code lock (its code check comes after the run): the loaded-code check refuses the
    untracked file, naming it, before it imports anything, so the stray file never runs (review of P6-C02d,
    pass 3, A3-1; pass 2's verify went on, and the roster later ran any such file in `src/wmj/models/`)."""
    repo = _checkout(tmp_path, code_files, published=True)
    marker = tmp_path / "it-ran"
    (repo / STRAY).write_text(_strays(marker)[kind], encoding="utf-8")
    result = _wmj(repo, "verify", pythonpath=repo / "src")
    assert result.returncode == 1 and "wmj verify: refused" in result.stderr, (result.returncode, result.stderr)
    assert UNTRACKED in result.stderr and STRAY in result.stderr, result.stderr
    assert "Traceback" not in result.stderr, result.stderr
    assert not marker.exists()


TRACKED = "src/wmj/zz_tracked.py"


def _commit_tracked(repo, text):
    """A module committed after the freeze (the commit hooks bypassed: no term is configured for them)."""
    (repo / TRACKED).write_text(text, encoding="utf-8")
    for args in (("add", TRACKED), ("commit", "-q", "-m", "a tracked module")):
        subprocess.run(["git", "-C", str(repo), "-c", "core.hooksPath=/dev/null", *args], check=True,
                       capture_output=True)


@pytest.mark.parametrize("command", ["run", "verify"])
@pytest.mark.parametrize("text", ["def broken(:\n", "raise SystemExit(0)\n", "raise RuntimeError('no')\n"],
                         ids=["a-syntax-error", "a-silent-exit", "an-error"])
def test_a_tracked_module_that_fails_to_import_is_a_named_refusal_never_a_traceback(tmp_path, code_files, command,
                                                                                   text):
    """Committed, so the code lock passes; the loaded-code check imports it and it fails: a refusal in plain words
    naming the module, never a traceback, and never an exit 0 that looks like success."""
    repo = _checkout(tmp_path, code_files, published=command == "verify")
    _commit_tracked(repo, text)
    result = _wmj(repo, command, pythonpath=repo / "src")
    assert result.returncode == 1 and f"wmj {command}: refused" in result.stderr, (result.returncode, result.stderr)
    assert "wmj.zz_tracked" in result.stderr and "failed to import" in result.stderr, result.stderr
    assert "Traceback" not in result.stderr, result.stderr


def test_a_tracked_module_missing_from_disk_is_a_named_refusal_in_verify(tmp_path, code_files):
    """`wmj verify` has no code lock to name it first: the import of a module git tracks but the disk lacks fails,
    and that is a refusal naming it."""
    repo = _checkout(tmp_path, code_files, published=True)
    _commit_tracked(repo, '"""A module git tracks."""\n')
    (repo / TRACKED).unlink()
    result = _wmj(repo, "verify", pythonpath=repo / "src")
    assert result.returncode == 1 and "wmj verify: refused" in result.stderr, result.stderr
    assert "wmj.zz_tracked" in result.stderr and "failed to import" in result.stderr, result.stderr
    assert "Traceback" not in result.stderr, result.stderr


def test_an_uncommitted_edit_to_a_tracked_module_is_refused_by_the_code_lock_before_it_can_run(tmp_path, code_files):
    """The order itself, in `wmj run`: a module git tracks, edited and not committed, would run if imported. The
    code lock, which runs nothing, comes first, names it, and the edit never runs (review of P6-C02d, pass 2,
    2A-1)."""
    repo = _checkout(tmp_path, code_files)
    _commit_tracked(repo, '"""A module git tracks."""\n')
    marker = tmp_path / "it-ran"
    (repo / TRACKED).write_text(_strays(marker)["the-lock-replaced"], encoding="utf-8")
    result = _wmj(repo, "run", pythonpath=repo / "src")
    assert result.returncode == 1 and "wmj run: refused" in result.stderr, (result.returncode, result.stderr)
    assert "the code lock" in result.stderr and f"{TRACKED} (uncommitted change" in result.stderr, result.stderr
    assert not marker.exists()


# ---- review of P6-C02d, pass 3, A3-1: `wmj verify` never runs an untracked file, the roster included ------------

STOP = "TEST-STOP: run_trials reached, before any model is built"


def _stopped(code_files):
    """The copied code with `run_trials` stopped at its first line: a test that reaches the run builds no model, so
    no metric of any model is ever computed (backlog A42)."""
    files = dict(code_files)
    source = files["src/wmj/harness/trials.py"]
    start = source.index("def run_trials(")
    body = source.index('"""', source.index('"""', start) + 3) + 3  # just after the docstring
    files["src/wmj/harness/trials.py"] = source[:body] + f"\n    raise TrialsError({STOP!r})\n" + source[body:]
    return files


@pytest.fixture(scope="module")
def stopped_files(code_files):
    return _stopped(code_files)


def _reaching_checkout(tmp_path, files, *, published):
    """A frozen copy whose recipe, prediction and thresholds are the real ones (this machine as the reference), so
    on a clean copy both commands pass every check before the run, the roster names included, and stop at
    `STOP`."""
    import re

    from tests.unit.harness.test_run_command import this_machine

    real = lambda name: (ROOT / "prereg" / name).read_text(encoding="utf-8")  # noqa: E731
    recipe, count = re.subn(r"^reference_environment:.*$", lambda _m: f"reference_environment: {this_machine()}",
                            real("recipe.md"), flags=re.MULTILINE)
    assert count == 1
    repo, _sha = _frozen_repo(tmp_path, recipe=recipe, prediction=real("prediction.md"),
                              thresholds=real("thresholds.json"), files=files)
    assert STOP in (repo / "src" / "wmj" / "harness" / "trials.py").read_text(encoding="utf-8")
    if published:
        for folder in ("verdicts", "charts", "captions"):
            (repo / "published" / folder).mkdir(parents=True)
        (repo / "published" / "run-manifest.json").write_text("{}")
        (repo / "published" / "results.html").write_text("")
    return repo


def _compiled(tmp_path, text, target):
    """A sourceless `.pyc` at `target` (Python imports one found beside the sources, with no `.py`), compiled from
    `text` kept outside the checkout."""
    import py_compile

    source = tmp_path / "compiled-source.py"
    source.write_text(text, encoding="utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    py_compile.compile(str(source), cfile=str(target), doraise=True)


MODELS_STRAY = "src/wmj/models/zz_scratch.py"
SHADOW_PACKAGE = "src/wmj/models/baselines/__init__.py"  # shadows the tracked src/wmj/models/baselines.py
COMPILED = "src/wmj/models/zz_compiled.pyc"


def _plant(repo, tmp_path, kind, marker):
    """Plant one untracked file in the copy; returns its path relative to the checkout."""
    mark = f"open({str(marker)!r}, 'w', encoding='utf-8').write('ran')\n"
    if kind == "a-compiled-file":
        _compiled(tmp_path, mark, repo / COMPILED)
        return COMPILED
    path, text = {
        "a-silent-exit": (MODELS_STRAY, mark + "raise SystemExit(0)\n"),
        "a-syntax-error": (MODELS_STRAY, "def broken(:\n"),
        "a-marker": (MODELS_STRAY, mark),
        "a-shadow-package": (SHADOW_PACKAGE, mark),
    }[kind]
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(text, encoding="utf-8")
    return path


PLANTED = ["a-silent-exit", "a-syntax-error", "a-marker", "a-shadow-package", "a-compiled-file"]


@pytest.mark.parametrize("command", ["run", "verify"])
def test_a_clean_copy_reaches_the_stopped_run_past_the_roster(tmp_path, stopped_files, command):
    """The control: with no stray file both commands pass every check before the run and reach `run_trials`, which
    stops before any model is built. So a refusal in the tests below is the stray file's, nothing else's."""
    repo = _reaching_checkout(tmp_path, stopped_files, published=command == "verify")
    result = _wmj(repo, command, pythonpath=repo / "src")
    assert result.returncode == 1 and STOP in result.stderr, (result.returncode, result.stderr)
    assert "Traceback" not in result.stderr, result.stderr


@pytest.mark.parametrize("kind", PLANTED)
def test_wmj_verify_refuses_an_untracked_file_in_the_models_folder_naming_it_and_never_runs_it(tmp_path, stopped_files,
                                                                                               kind):
    """The roster imports every module in `src/wmj/models/`, tracked or not, and verify has no code lock: before
    this fix a silent `SystemExit(0)` there made verify exit 0 having compared nothing, a syntax error gave a raw
    traceback, a marker was written, an untracked package shadowing `baselines.py` ran, and so did a sourceless
    `.pyc`. Now each is refused, naming the file, before anything is imported."""
    repo = _reaching_checkout(tmp_path, stopped_files, published=True)
    marker = tmp_path / "it-ran"
    planted = _plant(repo, tmp_path, kind, marker)
    result = _wmj(repo, "verify", pythonpath=repo / "src")
    assert result.returncode == 1 and "wmj verify: refused" in result.stderr, (result.returncode, result.stderr)
    assert UNTRACKED in result.stderr and planted in result.stderr, result.stderr
    assert "Traceback" not in result.stderr and STOP not in result.stderr, result.stderr
    assert not marker.exists()


@pytest.mark.parametrize("kind", PLANTED)
def test_wmj_run_refuses_an_untracked_file_in_the_models_folder_by_the_code_lock(tmp_path, stopped_files, kind):
    """`wmj run`: the code lock comes first, names the file, and nothing ran (as before this fix)."""
    repo = _reaching_checkout(tmp_path, stopped_files, published=False)
    marker = tmp_path / "it-ran"
    planted = _plant(repo, tmp_path, kind, marker)
    result = _wmj(repo, "run", pythonpath=repo / "src")
    assert result.returncode == 1 and "wmj run: refused" in result.stderr, (result.returncode, result.stderr)
    assert "the code lock" in result.stderr and planted in result.stderr, result.stderr
    assert "Traceback" not in result.stderr and STOP not in result.stderr, result.stderr
    assert not marker.exists()


def test_a_byte_code_cache_file_is_not_refused(tmp_path, stopped_files):
    """A real byte-code cache inside a `__pycache__` folder (named for this interpreter's tag) is accepted (backlog
    A51 item 6 records the limit; since pass 4 nothing else in a `__pycache__` folder is): verify goes on to the
    stopped run."""
    repo = _reaching_checkout(tmp_path, stopped_files, published=True)
    _compiled(tmp_path, '"""cache"""\n', repo / "src" / "wmj" / "models" / "__pycache__" / f"zz_cache.{TAG}.pyc")
    result = _wmj(repo, "verify", pythonpath=repo / "src")
    assert result.returncode == 1 and STOP in result.stderr, (result.returncode, result.stderr)
    assert UNTRACKED not in result.stderr, result.stderr


def test_a_git_failure_while_listing_untracked_files_is_a_refusal(tmp_path, monkeypatch):
    """`git ls-files --others` failing is a `FreezeIntegrityError` in plain words, never a pass."""
    from wmj.harness import freeze_integrity

    real = freeze_integrity._run_git

    def failing(repo, *args, **kwargs):
        if "--others" in args:
            return subprocess.CompletedProcess(args, 128, "", "fatal: broken")
        return real(repo, *args, **kwargs)

    monkeypatch.setattr(freeze_integrity, "_run_git", failing)
    with pytest.raises(freeze_integrity.FreezeIntegrityError, match="git ls-files.*failed"):
        freeze_integrity.check_loaded_code(ROOT)


# ---- review of P6-C02d, pass 4 (owner decision "close the class"): two rules -----------------------------------
#
# Rule 1: finding the models never walks a folder in a judged run. The roster is built by importing only the
# `wmj.models.<name>` modules git tracks, so a file nobody committed is never found, whatever its shape.
# Rule 2: `wmj verify` (and `wmj run`, through the same check) refuses every path under src/wmj/ that git does not
# track, whatever its name or kind (a folder link, a nested repository, a note), with two exceptions only: a real
# byte-code cache (`<name>.<this interpreter's tag>.pyc` inside a `__pycache__` folder) and the private terms file.
# Each rule is tested on its own: the Rule 1 tests switch Rule 2 off.

TAG = sys.implementation.cache_tag  # e.g. cpython-311: the only tag a real cache of this interpreter carries


def _git_init(folder):
    subprocess.run(["git", "init", "-q", str(folder)], check=True, capture_output=True)


def test_rule_2_every_untracked_path_is_refused_but_a_real_cache_and_the_terms_file(tmp_path):
    """The rule itself, on a small repository: what `untracked_code` keeps (refuses) and what it lets through."""
    from wmj.harness import freeze_integrity

    repo = tmp_path / "repo"
    _git_init(repo)
    tracked = repo / "src" / "wmj" / "models" / "tracked.py"
    tracked.parent.mkdir(parents=True)
    tracked.write_text('"""tracked"""\n', encoding="utf-8")
    (repo / ".gitignore").write_text("__pycache__/\n*.pyc\nsrc/wmj/harness/confidentiality_terms.local.txt\n")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.hooksPath=/dev/null",
                    "commit", "-q", "-m", "tracked"], check=True)
    accepted = [f"src/wmj/models/__pycache__/tracked.{TAG}.pyc", f"src/wmj/models/__pycache__/tracked.{TAG}.opt-1.pyc",
                f"src/wmj/models/__pycache__/other.{TAG}.opt-2.pyc", confidentiality.LOCAL_TERMS.as_posix()]
    refused_files = ["src/wmj/models/__pycache__/__init__.py", "src/wmj/models/__pycache__/__init__.pyc",
                     "src/wmj/models/__pycache__/notes.txt", "src/wmj/models/__pycache__/tracked.cpython-399.pyc",
                     f"src/wmj/models/__pycache__/tracked.{TAG}.opt-x!.pyc", f"src/wmj/models/tracked.{TAG}.pyc",
                     "src/wmj/notes.txt", "src/wmj/confidentiality_terms.local.txt", "src/wmj/models/zz_scratch.py"]
    for path in accepted + refused_files:
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_bytes(b"qwvmplxt\n")
    target = tmp_path / "linked-target"
    target.mkdir()
    (target / "__init__.py").write_text("raise SystemExit(0)\n")
    os.symlink(target, repo / "src" / "wmj" / "models" / "zz_linked", target_is_directory=True)
    os.symlink(target, repo / "src" / "wmj" / "__pycache__", target_is_directory=True)  # a link named like a cache
    nested = repo / "src" / "wmj" / "models" / "zz_nested"
    _git_init(nested)
    (nested / "__init__.py").write_text("raise SystemExit(0)\n")
    refused = sorted(refused_files + ["src/wmj/models/zz_linked", "src/wmj/__pycache__", "src/wmj/models/zz_nested/"])
    assert freeze_integrity.untracked_code(repo) == refused


STOPPED = "src/wmj/models/__pycache__"


def _plant_shape(repo, tmp_path, kind, marker):
    """Plant one untracked shape the pass-3 suffix filter let through; returns the path the refusal must name."""
    harm = f"open({str(marker)!r}, 'w', encoding='utf-8').write('ran')\nraise SystemExit(0)\n"
    models = repo / "src" / "wmj" / "models"
    if kind == "a-linked-folder":  # an untracked link to a folder holding a package (A4-1 / 4B-1)
        target = tmp_path / "linked-target"
        target.mkdir()
        (target / "__init__.py").write_text(harm, encoding="utf-8")
        os.symlink(target, models / "zz_linked", target_is_directory=True)
        return "src/wmj/models/zz_linked"
    if kind == "a-nested-repository":  # a git repository inside the models folder (A4-1 / 4B-1)
        _git_init(models / "zz_nested")
        (models / "zz_nested" / "__init__.py").write_text(harm, encoding="utf-8")
        return "src/wmj/models/zz_nested/"
    if kind == "a-cache-folder-package":  # a package named __pycache__ (A4-2)
        (models / "__pycache__").mkdir()
        (models / "__pycache__" / "__init__.py").write_text(harm, encoding="utf-8")
        return "src/wmj/models/__pycache__/__init__.py"
    if kind == "a-cache-folder-compiled-package":  # the same, sourceless (A4-2)
        _compiled(tmp_path, harm, models / "__pycache__" / "__init__.pyc")
        return "src/wmj/models/__pycache__/__init__.pyc"
    if kind == "a-note-in-a-cache-folder":
        (models / "__pycache__").mkdir()
        (models / "__pycache__" / "notes.txt").write_text("a note\n", encoding="utf-8")
        return "src/wmj/models/__pycache__/notes.txt"
    assert kind == "a-note"  # not code at all: still refused, whatever it is
    (repo / "src" / "wmj" / "notes.txt").write_text("a note\n", encoding="utf-8")
    return "src/wmj/notes.txt"


SHAPES = ["a-linked-folder", "a-nested-repository", "a-cache-folder-package", "a-cache-folder-compiled-package",
          "a-note-in-a-cache-folder", "a-note"]


@pytest.mark.parametrize("command", ["verify", "run"])
@pytest.mark.parametrize("kind", SHAPES)
def test_rule_2_any_untracked_path_under_src_wmj_is_refused_naming_it_and_nothing_runs(tmp_path, stopped_files, kind,
                                                                                       command):
    """Before this fix a link to a folder, a nested repository or a package named `__pycache__` in the models
    folder was imported by the roster (its `SystemExit(0)` made `wmj verify` exit 0 having compared nothing), and a
    note was let through. Now each is refused by name, nothing runs, and the run never starts."""
    repo = _reaching_checkout(tmp_path, stopped_files, published=command == "verify")
    marker = tmp_path / "it-ran"
    planted = _plant_shape(repo, tmp_path, kind, marker)
    result = _wmj(repo, command, pythonpath=repo / "src")
    assert result.returncode == 1 and f"wmj {command}: refused" in result.stderr, (result.returncode, result.stderr)
    assert planted in result.stderr, result.stderr
    if command == "verify":
        assert UNTRACKED in result.stderr and "two exceptions only" in result.stderr, result.stderr
        assert "Commit it or remove it, or verify in a fresh clone" in result.stderr, result.stderr
    assert "Traceback" not in result.stderr and STOP not in result.stderr, result.stderr
    assert not marker.exists()


def _accepted(repo, kind):
    if kind == "a-real-cache":  # what importing a tracked module with byte code on writes
        import importlib.util
        import py_compile

        source = repo / "src" / "wmj" / "models" / "baselines.py"
        written = py_compile.compile(str(source), doraise=True)
        assert Path(written) == Path(importlib.util.cache_from_source(str(source))) and TAG in written
        return
    assert kind == "the-private-terms-file"  # invented content; the real one is never read
    (repo / confidentiality.LOCAL_TERMS).write_text(f"{TERM}\n", encoding="utf-8")


@pytest.mark.parametrize("command", ["verify", "run"])
@pytest.mark.parametrize("kind", ["a-real-cache", "the-private-terms-file"])
def test_rule_2_a_real_cache_and_the_private_terms_file_are_the_two_exceptions(tmp_path, stopped_files, kind, command):
    repo = _reaching_checkout(tmp_path, stopped_files, published=command == "verify")
    _accepted(repo, kind)
    result = _wmj(repo, command, pythonpath=repo / "src")
    assert result.returncode == 1 and STOP in result.stderr, (result.returncode, result.stderr)
    assert UNTRACKED not in result.stderr and "Traceback" not in result.stderr, result.stderr


def test_rule_1_with_rule_2_switched_off_verify_still_never_imports_an_untracked_model_file(tmp_path, stopped_files):
    """Rule 1 on its own, in a real `wmj verify`: the copy's untracked-path refusal is switched off (a later
    definition replaces `untracked_code` with one that finds nothing), and an untracked model file is planted. The
    roster imports only the model modules git tracks, so the file never runs and verify reaches the stopped run."""
    files = dict(stopped_files)
    files["src/wmj/harness/freeze_integrity.py"] += "\n\ndef untracked_code(repo):  # TEST: Rule 2 switched off\n" \
                                                     "    return []\n"
    repo = _reaching_checkout(tmp_path, files, published=True)
    marker = tmp_path / "it-ran"
    (repo / MODELS_STRAY).write_text(f"open({str(marker)!r}, 'w', encoding='utf-8').write('ran')\n", encoding="utf-8")
    result = _wmj(repo, "verify", pythonpath=repo / "src")
    assert result.returncode == 1 and STOP in result.stderr, (result.returncode, result.stderr)
    assert not marker.exists()


class _Stopped(Exception):
    """Raised where the judged run would start building models."""


def _judged_until_the_run(tmp_path, monkeypatch, seen):
    """An in-process `run.judged_run` on a frozen throwaway repository, with the loaded-code check (Rule 2 with it)
    switched off and the run stopped where it would build its first model; `seen` gets the roster the names check
    was given and what `run_trials` was handed. The real roster code is used: nothing replaces it."""
    from tests.unit.harness.test_run_command import SMALL
    from tests.unit.harness.test_run_command import TERM as RUN_TERM
    from wmj.harness import freeze_integrity, trials

    repo, _sha = _frozen_repo(tmp_path)
    monkeypatch.setenv(confidentiality.TERMS_ENV, RUN_TERM)
    real_config = run.RunConfig
    monkeypatch.setattr(run, "RunConfig", lambda **kw: real_config(**{**kw, **SMALL}))
    monkeypatch.setattr(freeze_integrity, "check_loaded_code", lambda _repo: None)  # Rule 2 off
    monkeypatch.setattr(freeze_integrity, "check_roster_names",
                        lambda unrigged, names: seen.update(names_checked=names))

    def stop(config, meta, **kwargs):
        seen.update(run_trials=kwargs)
        raise _Stopped

    monkeypatch.setattr(trials, "run_trials", stop)
    with pytest.raises(_Stopped):
        run.judged_run(repo, repo / "out")
    return repo


def test_rule_1_in_process_an_untracked_model_module_is_never_imported(tmp_path, monkeypatch):
    """The models package is given a second folder holding an untracked `zz_scratch.py`: a folder walk of
    `wmj.models` would import it (and write the marker). The judged roster imports only what git tracks."""
    import wmj.models

    extra = tmp_path / "extra-models"
    extra.mkdir()
    marker = tmp_path / "it-ran"
    (extra / "zz_scratch.py").write_text(f"open({str(marker)!r}, 'w', encoding='utf-8').write('ran')\n")
    monkeypatch.setattr(wmj.models, "__path__", [*wmj.models.__path__, str(extra)])
    monkeypatch.delitem(sys.modules, "wmj.models.zz_scratch", raising=False)
    try:
        _judged_until_the_run(tmp_path, monkeypatch, {})
    finally:
        sys.modules.pop("wmj.models.zz_scratch", None)
    assert not marker.exists()


def test_rule_1_no_folder_walk_on_the_judged_path_and_the_roster_checked_is_the_roster_run(tmp_path, monkeypatch):
    """`pkgutil.iter_modules` (the folder walk) fails if called, and `trials.roster` (which walks) too; the judged
    run still reaches the run, and `run_trials` is handed the very roster the names check saw."""
    import pkgutil

    from wmj.harness import trials

    def walk(*_args, **_kwargs):
        raise AssertionError("a folder walk of the models package on the judged path")

    monkeypatch.setattr(pkgutil, "iter_modules", walk)
    monkeypatch.setattr(trials, "roster", walk)
    seen = {}
    _judged_until_the_run(tmp_path, monkeypatch, seen)
    assert seen["run_trials"]["models"] is seen["names_checked"]
    assert {"persistence", "linear"} <= set(seen["names_checked"])
