"""wmj.harness.freeze_integrity — what `wmj run` checks besides the four frozen files (P6-C02d).

In plain words: the freeze locks four files in `prereg/`. But much of what decides the measurement lives in the
code — the trial count, the task tolerances, the training settings — and the freeze does not lock the code. Design
review Round 11 showed an uncommitted edit to a task tolerance passing the freeze check. So, before any model is
built, `wmj run` also checks (cross-cutting ADR-003 "Freeze integrity", ADR-002 rule 1, the NF-4 section):
1. **No maths-library override.** No `NPY_*` variable and no `OPENBLAS_*` variable is set (except the thread count
   of 1 the entry point sets itself): each can change which low-level routine computes a result, and so the bytes,
   with no change to the code.
2. **The reference machine.** The recipe's `reference_environment` names the machine set-up of the published run;
   `wmj run` refuses on any other, naming each field that differs (`wmj verify` only reports them).
3. **The private confidentiality terms are loaded.** A scan with nothing to look for passes everything.
4. **The code lock.** Nothing under `src/`, `pyproject.toml` or `requirements.lock` is uncommitted or untracked.
   It reads git and the files' bytes only, and runs none of them, so it comes before the next check, which imports.
4a. **The code that runs is this checkout's** (`check_loaded_code`, `wmj verify` too). First it refuses every
   path under `src/wmj/` that git does not track, whatever it is (a source or compiled file, a link to a folder,
   a nested repository, a note), naming each, with two exceptions only: a real byte-code cache (a
   `<module>.<tag>.pyc` file inside a `__pycache__` folder, for this interpreter's tag) and the private terms file
   (backlog A51 item 6; review of P6-C02d, pass 4). Then it imports only the modules git tracks, and checks that
   the `wmj` package Python loaded is the one in this checkout's `src/wmj/` and that no module loaded comes from
   anywhere else inside the checkout (a stray `numpy.py` at its top, which `python -m` would find first), the
   Python installation aside. Finding the models never walks a folder either: the judged run imports only the
   `wmj.models` modules git tracks (`model_modules`). So an untracked file never runs when the judge loads the
   rest of its own modules or looks for its models: in `wmj run` the code lock refuses most such paths first
   and this check the rest (an ignored file in a `__pycache__` folder, say); in `wmj verify`, which has no code
   lock, this check refuses them all. What it cannot stop is a file that shadows one of the modules the
   command line loads at start-up (most of `wmj`, imported before any check can look); that file has run already.
   So a reader runs `wmj verify` in a fresh clone of the published commit.
5. **The freeze is witnessed.** The freeze commit has been pushed: it is in the history of a branch of `origin`
   as this clone last saw it. Nothing is fetched.
6. **The measurement definitions.** Every line of the recipe's "Measurement definitions" section, and every
   training constant, equals the value the code really uses, read from the code's own module.
7. **The unrigged models.** The models the run finds that are neither baselines nor fixtures are exactly the
   recipe's `unrigged_models`.
Each refusal names what failed: the variable, the field, the path, the key, with both values.

`wmj verify` shares three of these: the override check (it refuses the same variables), the loaded-code check (it
refuses the same way), and the code lock's looks,
with the published run's `code_commit` in place of HEAD (`code_differences`): a reader verifies from a later commit,
so verify asks whether the code on disk is the code that made the published run, and reports every path that is
not, never refusing for it.

What these checks cannot do, disclosed: they read only this clone. A `refs/remotes/origin/...` ref can be written
by hand without any push, and history before the push is the owner's (judge ADR-J7). The loaded-code check reads
what Python has loaded when it runs (it first imports every module of `wmj` that git tracks, numpy and
matplotlib, so the run's own code is all loaded by then); it does not vouch for the Python installation itself (its standard library and
installed libraries, `.venv/` included, are recorded by the runtime fingerprint, not locked), for a module first
imported after the check, or for a module that took itself out of Python's list of loaded modules.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import wmj
from wmj.errors import WmjError
from wmj.harness import action_response, confidentiality, trials
from wmj.harness.prereg import (
    _PLAIN_DECIMAL,
    GIT_TIMEOUT_SECONDS,
    _git,
    _git_argv,
    _git_env,
    _run_git,
)
from wmj.harness.serialize import canonical_serialize
from wmj.judge import calibration, verdict

SECTION = "Measurement definitions"
REFERENCE_KEY = "reference_environment"
UNRIGGED_KEY = "unrigged_models"
REFERENCE_FIELDS = ("platform", "cpu_features", "python", "numpy", "blas")  # harness/fingerprint.py (ADR-002 rule 1)
LOCKED_PATHS = ("src", "pyproject.toml", "requirements.lock")  # the code lock (ADR-003 "Freeze integrity" 1)
ORIGIN_REFS = "refs/remotes/origin/"
# what the run refuses in the environment, as the manifest records it (ADR-002 rule 1)
OVERRIDES_REFUSED = ("NPY_*", "OPENBLAS_* (except OPENBLAS_NUM_THREADS=1)")
LONGEST_TASK = "longest-task"  # how the recipe writes a run length left to the world's longest task (None in code)
# the training constants (backlog A45 item 3): recipe key -> the modules whose own constant the training uses
TRAINING_CONSTANTS = (
    ("epochs", (("wmj.models.direct", "EPOCHS"), ("wmj.models.ensemble", "EPOCHS"))),
    ("batch_size", (("wmj.models.direct", "BATCH_SIZE"), ("wmj.models.ensemble", "BATCH_SIZE"))),
    ("beta_nll", (("wmj.models.direct", "BETA_NLL"),)),
    ("lr_initial", (("wmj.models.direct", "LEARNING_RATE"),)),
    ("lr_final", (("wmj.models.direct", "LR_FINAL"),)),
    ("ensemble_members", (("wmj.models.ensemble", "ENSEMBLE_MEMBERS"),)),
    ("sufficiency_tolerance", (("wmj.harness.sufficiency", "SUFFICIENCY_TOLERANCE"),)),
    ("sufficiency_seeds", (("wmj.harness.sufficiency", "SUFFICIENCY_SEEDS"),)),
)
TRAINING_KEYS = tuple(key for key, _sources in TRAINING_CONSTANTS)
_NAME = re.compile(r"[A-Za-z0-9_-]+")  # a model name, as the pre-registration token check reads one
_WHOLE = re.compile(r"0|[1-9][0-9]{0,15}")


class FreezeIntegrityError(WmjError):
    """`wmj run` cannot start: something the measurement depends on is not as the freeze fixed it."""


# ---- 1. the environment ---------------------------------------------------------------------------------------


def check_environment_overrides(environ: Mapping[str, str] | None = None) -> None:
    """Refuse any `NPY_*` or `OPENBLAS_*` variable, naming each, except `OPENBLAS_NUM_THREADS=1`.

    One shared function: `wmj run` and `wmj verify` both refuse the same overrides (TC-NF1-11). Names are compared
    without regard to case, so a Windows-style `npy_...` is caught too. The spec names `OPENBLAS_CORETYPE` among the
    OpenBLAS variables; every other `OPENBLAS_*` is refused as well, because several (the block and cache sizes)
    change how sums are split, and so the last digits (a stricter reading, recorded in the P6-C02d report)."""
    environ = os.environ if environ is None else environ
    found = sorted(
        name for name in environ
        if name.upper().startswith("NPY_")
        or (name.upper().startswith("OPENBLAS_") and not (name == "OPENBLAS_NUM_THREADS" and environ[name] == "1"))
    )
    if found:
        raise FreezeIntegrityError(
            f"the environment sets {', '.join(found)}: a maths-library override can change which low-level routine "
            "computes a result, and so the bytes, with no change to the code; unset it and run again "
            "(OPENBLAS_NUM_THREADS=1, which `python -m wmj` sets itself, is the one exception; cross-cutting ADR-002 "
            "rule 1, TC-NF1-11)"
        )


# ---- 2. the reference environment ----------------------------------------------------------------------------


def _section_span(recipe_text: str) -> tuple[int, int]:
    """Where the recipe's "Measurement definitions" section starts (its heading) and ends; it must appear once."""
    headings = list(re.finditer(rf"^## {re.escape(SECTION)}[ \t]*$", recipe_text, re.MULTILINE))
    if len(headings) != 1:
        raise FreezeIntegrityError(
            f"the recipe must have exactly one '## {SECTION}' section (it has {len(headings)}): the settings that "
            "decide what is measured are pinned there (ADR-003 'Freeze integrity', TC-MU6-11)"
        )
    start = headings[0].end()
    end = re.search(r"^## ", recipe_text[start:], re.MULTILINE)
    return headings[0].start(), start + end.start() if end else len(recipe_text)


def _section(recipe_text: str) -> str:
    """The text of the recipe's "Measurement definitions" section."""
    start, end = _section_span(recipe_text)
    return recipe_text[start:end]


def without_section(recipe_text: str) -> str:
    """The recipe with its "Measurement definitions" section cut out (the section must appear exactly once).

    A model's pre-registration entry (`prereg.check_model_entry`) is read from this text: the section's
    `unrigged_models` line names the contestants for the roster check, and is not by itself a model's entry, so a
    model named there and nowhere else in the recipe is still refused (a stricter reading, P6-C02d report)."""
    start, end = _section_span(recipe_text)
    return recipe_text[:start] + recipe_text[end:]


def _line(recipe_text: str, key: str, *, in_section: bool) -> str:
    """The value of `key: value`, which must appear exactly once at the left margin (a `# note` may follow), in
    the Measurement definitions section if `in_section` (and nowhere else)."""
    pattern = rf"^{re.escape(key)}:[ \t]*([^\n#]*)"
    found = re.findall(pattern, recipe_text, re.MULTILINE)
    if not found:
        raise FreezeIntegrityError(f"the recipe has no '{key}:' line (ADR-003 'Freeze integrity', TC-MU6-11)")
    if len(found) > 1:
        raise FreezeIntegrityError(f"the recipe pins '{key}' more than once ({found}): a later line could disagree "
                                   "with the one that was checked (TC-MU6-11)")
    if in_section and not re.search(pattern, _section(recipe_text), re.MULTILINE):
        raise FreezeIntegrityError(f"the recipe's '{key}:' line is outside the '{SECTION}' section, where it "
                                   "belongs (TC-MU6-11)")
    return found[0].strip()


def parse_reference_environment(recipe_text: str) -> dict[str, Any]:
    """The recipe's `reference_environment`: one JSON object of exactly the five fingerprint fields."""
    raw = _line(recipe_text, REFERENCE_KEY, in_section=True)

    def no_repeats(pairs: list) -> dict:
        keys = [key for key, _value in pairs]
        if len(set(keys)) != len(keys):
            raise ValueError(f"a field appears twice: {sorted({k for k in keys if keys.count(k) > 1})}")
        return dict(pairs)

    try:
        recorded = json.loads(raw, object_pairs_hook=no_repeats)
    except (ValueError, RecursionError) as error:
        raise FreezeIntegrityError(f"the recipe's {REFERENCE_KEY} is not one JSON object: {error}") from error
    if type(recorded) is not dict or set(recorded) != set(REFERENCE_FIELDS):
        raise FreezeIntegrityError(
            f"the recipe's {REFERENCE_KEY} must hold exactly the fields {list(REFERENCE_FIELDS)} of the runtime "
            f"fingerprint, got {sorted(recorded) if type(recorded) is dict else type(recorded).__name__}"
        )
    for field in REFERENCE_FIELDS:
        value = recorded[field]
        good = (type(value) is list and all(type(v) is str for v in value)) if field == "cpu_features" \
            else type(value) is str
        if not good:
            raise FreezeIntegrityError(f"the recipe's {REFERENCE_KEY} field '{field}' has the wrong form: {value!r}")
    return recorded


def reference_differences(recorded: Mapping[str, Any], fingerprint: Mapping[str, Any]) -> list[str]:
    """The reference fields whose recorded value differs from this machine's (shared with `wmj verify`)."""
    return [field for field in REFERENCE_FIELDS if recorded[field] != fingerprint.get(field)]


def check_reference_environment(recipe_text: str, fingerprint: Mapping[str, Any]) -> None:
    """Refuse unless all five fields equal this machine's, naming each that differs with both values."""
    recorded = parse_reference_environment(recipe_text)
    differing = reference_differences(recorded, fingerprint)
    if differing:
        detail = "; ".join(f"'{f}': the recipe has {recorded[f]!r}, this machine {fingerprint.get(f)!r}"
                           for f in differing)
        raise FreezeIntegrityError(
            f"this machine is not the recipe's {REFERENCE_KEY} ({detail}). Only a run on the reference set-up can "
            "be the published one; `wmj verify` runs anywhere (cross-cutting ADR-002 rule 1, TC-NF1-11)"
        )


# ---- 3. the private terms -------------------------------------------------------------------------------------


def check_private_terms(terms: Iterable[str]) -> None:
    """Refuse with no private confidentiality term loaded (A49 item 7a; `wmj verify` never calls this)."""
    if not tuple(terms):
        raise FreezeIntegrityError(
            "no private confidentiality terms are loaded (neither WMJ_CONFIDENTIALITY_TERMS nor "
            f"{confidentiality.LOCAL_TERMS} holds one): the generic patterns alone cannot recognise the author's "
            "professional context, so the judged run would publish a repository nobody checked for it. Load the "
            "private terms first (owner action D23); `wmj verify` runs without them (NF-4, TC-NF4-05)"
        )


# ---- 4a. the code that runs is this checkout's --------------------------------------------------------------

RUN_LIBRARIES = ("numpy", "matplotlib")  # the two libraries the run uses (NF-3), imported before the check looks
PACKAGE_DIR = "src/wmj"  # where the tracked modules of `wmj` live, relative to the checkout
MODELS_PACKAGE = "wmj.models"  # the package whose tracked modules a judged run imports to find its models


def _real_cache(path: str) -> bool:
    """A byte-code cache Python itself writes: a `.pyc` file directly inside a `__pycache__` folder, named
    `<module>.<this interpreter's tag>.pyc` (optionally `.opt-N` before `.pyc`), which `source_from_cache` reads."""
    folder, _slash, name = path.rpartition("/")
    tag = sys.implementation.cache_tag
    if tag is None or folder.rpartition("/")[2] != "__pycache__":
        return False
    if not re.fullmatch(rf"[^./]+\.{re.escape(tag)}(?:\.opt-[0-9]+)?\.pyc", name):
        return False
    try:
        importlib.util.source_from_cache(path)
    except (ValueError, NotImplementedError):
        return False
    return True


def untracked_code(repo: Path) -> list[str]:
    """Every path under `src/wmj/` that git does not track, sorted, but the two exceptions.

    In plain words: `git ls-files --others` lists what git does not track, ignored paths included (there is no
    `--exclude-standard`). Every row counts, whatever it is: a source file, a compiled file, a note, a link to a
    folder (listed as one row), a nested git repository (listed as its folder, ending in `/`). Only two are let
    through: a real byte-code cache (`_real_cache`: a `<module>.<tag>.pyc` file inside a `__pycache__` folder, for
    this interpreter's tag; nothing else in a `__pycache__` folder) and the private terms file at its one exact path,
    `src/wmj/harness/confidentiality_terms.local.txt`, which is never read here. Patching one file shape at a time took three review passes, so the rule
    is a whole class: nothing untracked, two named exceptions (review of P6-C02d, pass 4, owner decision)."""
    listing = _run_git(Path(repo), "ls-files", "-z", "--full-name", "--others", "--", PACKAGE_DIR)
    if listing.returncode != 0:
        raise FreezeIntegrityError(f"`git ls-files` failed in {repo}, so the code that runs cannot be checked: "
                                   f"{listing.stderr.strip()[:300]}")
    terms = confidentiality.LOCAL_TERMS.as_posix()
    return sorted(path for path in listing.stdout.split("\0")
                  if path and path != terms and not _real_cache(path))


def model_modules(repo: Path) -> tuple[str, ...]:
    """The model modules a judged run may import: the direct children of `wmj.models` that git tracks, sorted.

    In plain words: the judged run finds its models from this list, read from git, never by walking the models
    folder, so a file nobody committed is never found there, whatever its shape (review of P6-C02d, pass 4)."""
    return tuple(name for name in tracked_modules(repo) if name.rpartition(".")[0] == MODELS_PACKAGE)


def tracked_modules(repo: Path) -> dict[str, str]:
    """The modules of `wmj` that git tracks, `{module name: path}`, sorted: every `.py` file `git ls-files` lists
    under `src/wmj/` (`src/wmj/harness/run.py` is `wmj.harness.run`; a package's `__init__.py` is the package), but
    `wmj.__main__`, the entry point.

    In plain words: the list comes from git, never from the folder, so a file git does not track (a scratch file
    left in `src/wmj/`) is never imported by the check, and so never runs before the code lock can refuse it
    (review of P6-C02d, pass 2, 2A-1)."""
    listing = _run_git(Path(repo), "ls-files", "-z", "--full-name", "--", PACKAGE_DIR)
    if listing.returncode != 0:
        raise FreezeIntegrityError(f"`git ls-files` failed in {repo}, so the code that runs cannot be checked: "
                                   f"{listing.stderr.strip()[:300]}")
    modules = {}
    for path in (p for p in listing.stdout.split("\0") if p.endswith(".py")):
        parts = path[len("src/"):-len(".py")].split("/")
        if parts[-1] == "__init__":
            parts = parts[:-1]
        name = ".".join(parts)
        if name != "wmj.__main__":
            modules[name] = path
    return dict(sorted(modules.items()))


def _import_for_the_check(name: str, path: str | None) -> None:
    """Import one module the check needs loaded. Any failure, `SystemExit` included (a module that exits would
    otherwise end the run looking like success), is a refusal naming the module; only an interrupt passes."""
    try:
        importlib.import_module(name)
    except KeyboardInterrupt:
        raise
    except BaseException as error:  # noqa: BLE001 - every way an import can fail is a refusal, never a pass
        where = f" ({path}, which git tracks)" if path else ""
        raise FreezeIntegrityError(
            f"the code that runs cannot be checked: the module {name}{where} failed to import "
            f"({type(error).__name__}: {error}). The check imports every module git tracks under {PACKAGE_DIR}/, "
            "and the two libraries the run uses, before it looks, so a module that cannot be imported is refused, "
            "never skipped (ADR-003 'Freeze integrity')"
        ) from None


def check_loaded_code(repo: Path) -> None:
    """Refuse unless the code Python loaded is this checkout's (`wmj run` and `wmj verify`, before any model).

    In plain words: the code lock and the recorded commit look at the folder given; this checks that the code
    really running comes from it. First, any path under `src/wmj/` that git does not track (`untracked_code`:
    whatever it is, but a real byte-code cache and the private terms file) is a refusal naming it: `wmj verify` has
    no code lock, so this is what keeps a file nobody committed from running when the judge loads the rest of its
    own modules or looks for its models (review of P6-C02d, passes 3 and 4). It cannot stop a file that shadows one
    of the modules the command line loaded at start-up (most of `wmj`, imported before any check can look): that
    one has run already, which is why a reader verifies in a fresh clone of the published commit. Then every module
    of `wmj` that git tracks (`tracked_modules`: read from git, not from the folder; `wmj run` makes this check
    after its code lock) and the two libraries the run uses are imported, so what the run will use is loaded
    before anything is looked at. A module that fails to import, or exits, is a refusal naming it. Then two rules:
    1. `wmj` itself must be `src/wmj/__init__.py` of this checkout (paths compared after resolving links). A `wmj`
       from a second checkout, through `PYTHONPATH` or an install that points elsewhere, is refused, naming both.
    2. No loaded module may have its file inside this checkout but outside `src/wmj/`, unless it lies inside the
       Python installation that is running (`sys.prefix` and its relatives: a virtual environment kept in the
       checkout, `.venv/`, holds the installed libraries). This catches a root-level `numpy.py` shadowing the
       library, or any other module planted in the checkout and loaded. Each is named with its path, nothing else."""
    root = Path(repo).resolve()
    stray = untracked_code(root)
    if stray:
        raise FreezeIntegrityError(
            f"the code that runs cannot be checked: these paths under {PACKAGE_DIR}/ that git does not track are "
            f"refused: {'; '.join(stray)}. Every untracked path there is refused, whatever it is (a source or compiled "
            "file, a link to a folder, a nested repository, a note), with two exceptions only: a byte-code cache "
            f"Python writes itself (a <module>.{sys.implementation.cache_tag}.pyc file inside a __pycache__ folder) "
            f"and the private terms file {confidentiality.LOCAL_TERMS.as_posix()}. The judge has not yet looked for "
            "its models or loaded the rest of its own modules, so none of these ran there; but the modules the "
            "command line loads at start-up were imported before any check could look, so a path shadowing one of "
            "them may already have run. Commit it or remove it, or verify in a fresh clone (ADR-003 'Freeze "
            "integrity')"
        )
    package = root / "src" / "wmj"
    expected, loaded = package / "__init__.py", Path(wmj.__file__).resolve()
    if loaded != expected:
        raise FreezeIntegrityError(
            f"the code Python loaded is not this checkout's: the wmj package was loaded from {loaded}, but this "
            f"checkout's is {expected}. The code lock and the recorded commit describe this checkout, so the code "
            "that runs must come from it: run from the checkout with its own src first on the path (its editable "
            "install, or PYTHONPATH=src), not another copy (ADR-003 'Freeze integrity')"
        )
    for name in RUN_LIBRARIES:
        _import_for_the_check(name, None)
    for name, path in tracked_modules(root).items():
        _import_for_the_check(name, path)
    installation = {Path(p).resolve() for p in (sys.prefix, sys.exec_prefix, sys.base_prefix, sys.base_exec_prefix)}
    planted = []
    for name, module in sorted(list(sys.modules.items()), key=lambda item: item[0]):
        file = getattr(module, "__file__", None)
        if type(file) is not str:
            continue  # a built-in module, or a namespace package: no file of its own
        path = Path(file).resolve()
        if path.is_relative_to(root) and not path.is_relative_to(package) \
                and not any(path.is_relative_to(place) for place in installation):
            planted.append(f"{name} ({path})")
    if planted:
        raise FreezeIntegrityError(
            "the code Python loaded is not this checkout's: these modules were loaded from inside this checkout but "
            f"outside src/wmj/, so the code lock does not cover them: {'; '.join(planted)}. Remove them, or run "
            "with nothing but the checkout's own src on the path (ADR-003 'Freeze integrity')"
        )


# ---- 4. the code lock -----------------------------------------------------------------------------------------


def _allowed_ignored(path: str) -> bool:
    """An ignored path the lock accepts: a byte-code cache, a build record, or the private terms file. Any other
    ignored path (a loose `.pyc` beside the sources, a file hidden by `.git/info/exclude`) could still be imported,
    so it is refused (a stricter reading of "ignored paths are not changes", recorded in the P6-C02d report)."""
    parts = path.split("/")
    return "__pycache__" in parts[:-1] or any(p.endswith(".egg-info") for p in parts[:-1]) \
        or path == confidentiality.LOCAL_TERMS.as_posix()


def check_code_lock(repo: Path) -> None:
    """Refuse uncommitted or untracked code under `src/`, `pyproject.toml`, `requirements.lock`, naming each path.

    Two looks. First `git status --porcelain` (the spec's definition of a change; renames off, every untracked file
    listed one by one, ignored files listed so they can be judged). Then every file those paths hold at HEAD is
    compared byte for byte with the file on disk, because `git status` can be told to look away (a file marked
    `--assume-unchanged` or `--skip-worktree`, or a clean filter in the repository's own settings)."""
    repo = Path(repo)
    status = _run_git(repo, "-c", "core.untrackedCache=false", "status", "--porcelain=v1", "-z", "--no-renames",
                      "--untracked-files=all", "--ignored=traditional", "--ignore-submodules=none", "--",
                      *LOCKED_PATHS)
    if status.returncode != 0:
        raise FreezeIntegrityError(f"`git status` failed in {repo}, so the code lock cannot be checked: "
                                   f"{status.stderr.strip()[:300]}")
    problems = []
    for entry in (e for e in status.stdout.split("\0") if e):
        code, path = entry[:2], entry[3:]
        if code == "!!":
            if not _allowed_ignored(path):
                problems.append(f"{path} (ignored by git, but Python could still import it)")
        elif code == "??":
            problems.append(f"{path} (untracked)")
        else:
            problems.append(f"{path} (uncommitted change, git status {code.strip()})")
    problems += [f"{path} ({why})" for path, why in _differs_from(repo, "HEAD")
                 if not any(p.startswith(path + " ") for p in problems)]
    if problems:
        raise FreezeIntegrityError(
            "the code lock: the judged run must come from committed code, and these differ from the commit being "
            "run: " + "; ".join(sorted(problems)) + ". Commit or remove them (ADR-003 'Freeze integrity', TC-MU6-10)"
        )


def _tree(repo: Path, commit: str) -> list[tuple[str, str, str, str]]:
    """Every entry under the locked paths in `commit`'s tree: (mode, kind, object id, path)."""
    listing = _git(repo, "ls-tree", "-r", "-z", "--full-tree", commit, "--", *LOCKED_PATHS)
    entries = []
    for row in (r for r in listing.split("\0") if r):
        meta, path = row.split("\t", 1)
        mode, kind, sha = meta.split()
        entries.append((mode, kind, sha, path))
    return entries


def _differs_from(repo: Path, commit: str) -> list[tuple[str, str]]:
    """Every file under the locked paths in `commit` whose bytes on disk are not the committed bytes."""
    entries = _tree(repo, commit)
    blobs = [e for e in entries if e[1] == "blob"]
    contents = _blobs(repo, [sha for _mode, _kind, sha, _path in blobs])
    found = [(path, "a submodule, which the code lock cannot vouch for") for _m, kind, _s, path in entries
             if kind != "blob"]
    for (mode, _kind, sha, path), committed in zip(blobs, contents):
        on_disk = repo / path
        try:
            actual = os.readlink(on_disk).encode() if mode == "120000" else (
                None if on_disk.is_symlink() else on_disk.read_bytes())
        except OSError:
            actual = None
        if actual is None:
            found.append((path, "missing, unreadable or replaced by a link"))
        elif actual != committed:
            found.append((path, "its bytes differ from the commit, though git status may not say so"))
    return found


_FULL_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")  # a full SHA-1 or SHA-256 commit id, as the writer records it


def code_differences(repo: Path, commit: object) -> list[str]:
    """For `wmj verify`: every way the code at the checkout is not the code at `commit`, one entry per path.

    In plain words: the published run records the commit whose code made it (`code_commit`). A reader verifies
    from a later commit (the one that adds `published/`), so verify cannot ask for the same commit; it asks
    instead whether the code it is about to run is that commit's code. "The code at the checkout" is what is on
    disk under `src/`, `pyproject.toml` and `requirements.lock` in the repository given, whatever git has been
    told: the same looks as the code lock (`check_code_lock`), with `commit` in place of HEAD:
    - every file `commit` holds there is compared byte for byte with the file on disk (changed, removed or
      replaced by a link is named);
    - every file there that `commit` does not hold is named: tracked (committed or staged since), untracked, or
      ignored by git but importable by Python (a byte-code cache, a build record and the private terms file are
      the only ignored paths allowed, as for the lock).
    A `commit` that is not a full commit id, or that this repository does not hold (a shallow clone, a wrong hash),
    is named too: the code cannot then be compared, which is never treated as a match. An empty list means the
    code at the checkout is exactly the code at `commit`."""
    repo = Path(repo)
    if type(commit) is not str or not _FULL_COMMIT.fullmatch(commit):
        return [f"the published code_commit {commit!r} is not a full commit id, so the code that made the "
                "published run cannot be compared with this checkout"]
    if _run_git(repo, "cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
        return [f"the published code_commit {commit} is not in this repository (a shallow clone, or a wrong hash), so "
                "the code that made the published run cannot be compared with this checkout; fetch the full history "
                "and verify again"]
    try:
        held = {path for _mode, _kind, _sha, path in _tree(repo, commit)}
        problems = [f"{path} ({why})" for path, why in _differs_from(repo, commit)]
        tracked = {p for p in _git(repo, "ls-files", "-z", "--cached", "--", *LOCKED_PATHS).split("\0") if p}
        tracked |= {path for _mode, _kind, _sha, path in _tree(repo, "HEAD")}
        problems += [f"{path} (at this checkout, tracked by git, but not in the code at {commit[:10]})"
                     for path in sorted(tracked - held) if os.path.lexists(repo / path)]
        status = _run_git(repo, "-c", "core.untrackedCache=false", "status", "--porcelain=v1", "-z", "--no-renames",
                          "--untracked-files=all", "--ignored=traditional", "--ignore-submodules=none", "--",
                          *LOCKED_PATHS)
        if status.returncode != 0:
            raise FreezeIntegrityError(f"`git status` failed: {status.stderr.strip()[:300]}")
        for entry in (e for e in status.stdout.split("\0") if e):
            code, path = entry[:2], entry[3:]
            if code == "??" and path not in held:
                problems.append(f"{path} (untracked: at this checkout, not in the code at {commit[:10]})")
            elif code == "!!" and not _allowed_ignored(path):
                problems.append(f"{path} (ignored by git, but Python could still import it)")
    except WmjError as error:  # a git failure (FreezeIntegrityError, PreregError): the code cannot be compared, said as such
        return [f"the code at this checkout could not be compared with the published code_commit {commit}: {error}"]
    return sorted(set(problems))


def _blobs(repo: Path, shas: list[str]) -> list[bytes]:
    """The committed bytes of each blob, read in one `git cat-file --batch` call, by git's own size headers."""
    if not shas:
        return []
    try:
        done = subprocess.run(_git_argv(repo, "cat-file", "--batch"), input="".join(f"{s}\n" for s in shas).encode(),
                              capture_output=True, env=_git_env(), check=False, timeout=GIT_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as error:  # in words, as `_run_git` does for every other git call
        raise FreezeIntegrityError(f"git did not finish within {GIT_TIMEOUT_SECONDS} s while reading the committed "
                                   "code (cat-file --batch), so the code cannot be checked: a repository that does "
                                   "not answer cannot vouch for the code") from error
    if done.returncode != 0:
        raise FreezeIntegrityError(f"git could not read the committed code: {done.stderr.decode(errors='replace')[:300]}")
    out, position, contents = done.stdout, 0, []
    for sha in shas:
        header_end = out.index(b"\n", position)
        header = out[position:header_end].split()
        if len(header) != 3 or header[0].decode() != sha:
            raise FreezeIntegrityError(f"git did not return the committed blob {sha[:10]}")
        size = int(header[2])
        contents.append(out[header_end + 1:header_end + 1 + size])
        position = header_end + 1 + size + 1  # the content, then one newline
    return contents


def code_commit(repo: Path) -> str:
    """The commit being run (HEAD), recorded in the manifest as `code_commit`."""
    return _git(Path(repo), "rev-parse", "--verify", "HEAD^{commit}").strip()


def changed_since_freeze(repo: Path, freeze_sha: str, commit: str) -> list[str]:
    """The sorted paths under the locked paths that differ between the freeze commit and `commit`."""
    names = _git(Path(repo), "diff", "--name-only", "-z", "--no-renames", "--no-ext-diff", "--no-textconv",
                 freeze_sha, commit, "--", *LOCKED_PATHS)
    return sorted(name for name in names.split("\0") if name)


# ---- 5. the freeze witnessed ----------------------------------------------------------------------------------


def check_freeze_witnessed(repo: Path, freeze_sha: str) -> None:
    """Refuse unless the freeze commit is in the history of some `refs/remotes/origin/*` ref. Never fetches.

    A local branch or a tag does not count: only what this clone recorded of `origin`, which a push or a fetch
    writes (TC-MU6-12)."""
    refs = _git(Path(repo), "for-each-ref", "--format=%(refname)", "--contains", freeze_sha, ORIGIN_REFS).split()
    if not refs:
        raise FreezeIntegrityError(
            f"the freeze commit {freeze_sha[:10]} has not been pushed to origin: no branch of origin, as this clone "
            "last saw it, contains it (a local branch or a tag does not count). 'Fixed in advance' means public "
            "before the judged run: push the freeze first (nothing is fetched here; ADR-003 'Freeze integrity', "
            "TC-MU6-12)"
        )


# ---- 6. the measurement definitions ---------------------------------------------------------------------------


def region_boxes_fingerprint() -> str:
    """SHA-256 of the canonical serialisation of every world's region boxes, as the run samples from them."""
    boxes = {}
    for name, world in sorted(trials.WORLDS.items()):
        spec = world.regions()
        boxes[name] = {
            "training_state_box": spec.training_state_box,
            "training_action_interval": spec.training_action_interval,
            "out_regions": [{"region_name": o.region_name, "axis": o.axis, "state_box": o.state_box,
                             "action_box": o.action_box} for o in spec.out_regions],
        }
    return hashlib.sha256(canonical_serialize(boxes)).hexdigest()


def _task_key(task_name: str, what: str) -> str:
    return f"{task_name.replace('-', '_')}_{what}"


def code_definitions(config: trials.RunConfig) -> dict[str, list[tuple[Any, str]]]:
    """Every measurement definition and training constant as the code really uses it: key -> [(value, where)].

    The run sizes are read from `config`, the very `RunConfig` the run is about to use (its defaults are the
    production constants); everything else from the module that uses it. A key with two sources (the graded step,
    the shared epochs and batch size) must equal both."""
    action_tolerance = inspect.signature(action_response.check_action_response).parameters["tolerance"].default
    found: dict[str, list[tuple[Any, str]]] = {
        "warm_start": [(trials.WARM_START, "wmj.harness.trials.WARM_START")],
        "rollout_rule": [(trials.ROLLOUT_RULE, "wmj.harness.trials.ROLLOUT_RULE")],
        "graded_step": [(calibration.GRADED_STEP, "wmj.judge.calibration.GRADED_STEP"),
                        (verdict.GRADED_STEP, "wmj.judge.verdict.GRADED_STEP")],
        "trials_per_region": [(config.n_trials, "RunConfig.n_trials")],
        "rollout_horizon": [(config.horizon, "RunConfig.horizon")],
        "training_horizon": [(config.training_horizon, "RunConfig.training_horizon")],
        "climatology_tables": [(trials.CLIMATOLOGY_TABLES, "wmj.harness.trials.CLIMATOLOGY_TABLES")],
        "climatology_starts": [(config.climatology_starts, "RunConfig.climatology_starts")],
        "climatology_steps_per_start": [(config.climatology_steps, "RunConfig.climatology_steps")],
        "climatology_bins": [(config.climatology_bins, "RunConfig.climatology_bins")],
        "climatology_min_samples_per_bin": [(config.climatology_min_samples, "RunConfig.climatology_min_samples")],
        "divergence_starts": [(config.divergence_starts, "RunConfig.divergence_starts")],
        "action_response_tolerance": [(action_tolerance, "check_action_response's tolerance")],
        "action_response_probe_states": [(config.probe_states, "RunConfig.probe_states")],
    }
    for world_name, world in sorted(trials.WORLDS.items()):
        for task in world.tasks():
            where = f"wmj.worlds.{world_name} task {task.name}"
            found[_task_key(task.name, "tolerance")] = [(task.tolerance, where)]
            found[_task_key(task.name, "horizon")] = [(task.horizon, where)]
    found["region_boxes_sha256"] = [(region_boxes_fingerprint(), "the worlds' region boxes")]
    for key, sources in TRAINING_CONSTANTS:
        found[key] = [(getattr(importlib.import_module(module), name), f"{module}.{name}") for module, name in sources]
    return found


def _equal(key: str, raw: str, value: Any) -> bool:
    """Does the recipe's text `raw` say `value`? The form the text must take follows the code value's type."""
    if value is None:
        return raw == LONGEST_TASK
    if type(value) is bool:
        raise FreezeIntegrityError(f"measurement definition '{key}' has a true/false code value, which has no form")
    if isinstance(value, int):
        if not _WHOLE.fullmatch(raw):
            if raw == LONGEST_TASK:
                return False
            raise FreezeIntegrityError(f"the recipe's '{key}:' value {raw!r} is not a plain whole number (TC-MU6-11)")
        return int(raw) == value
    if isinstance(value, float):
        if not _PLAIN_DECIMAL.fullmatch(raw):
            raise FreezeIntegrityError(f"the recipe's '{key}:' value {raw!r} is not a plain decimal number (TC-MU6-11)")
        return float(raw) == value
    return raw == value


def check_measurement_definitions(recipe_text: str, config: trials.RunConfig) -> None:
    """Refuse unless every key equals the code: a key missing, repeated, unknown, malformed or different.

    `unrigged_models` is compared with the roster (`check_roster_names`, `check_built_roster`) and
    `reference_environment` with the machine (`check_reference_environment`); both must be in the section."""
    code = code_definitions(config)
    section = _section(recipe_text)
    known = set(code) | {UNRIGGED_KEY, REFERENCE_KEY}
    unknown = sorted(set(re.findall(r"^([A-Za-z0-9_]+):", section, re.MULTILINE)) - known)
    if unknown:
        raise FreezeIntegrityError(
            f"the recipe's '{SECTION}' section has {unknown}, which is not a measurement definition the code knows: "
            "a setting the code does not check would look pinned and not be (TC-MU6-11)"
        )
    for key in (UNRIGGED_KEY, REFERENCE_KEY):
        _line(recipe_text, key, in_section=True)
    for key, sources in code.items():
        raw = _line(recipe_text, key, in_section=key not in TRAINING_KEYS)
        for value, where in sources:
            if not _equal(key, raw, value):
                shown = LONGEST_TASK if value is None else value
                raise FreezeIntegrityError(
                    f"the recipe pins {key}: {raw!r}, but the code uses {shown!r} ({where}); the frozen recipe and "
                    "the code must agree, or the run is not measuring what was pre-registered (ADR-003 'Freeze "
                    "integrity', TC-MU6-11)"
                )


# ---- 7. the unrigged models -----------------------------------------------------------------------------------


def parse_unrigged_models(recipe_text: str) -> tuple[str, ...]:
    """The recipe's `unrigged_models: a, b`: model names, comma-separated, none repeated; sorted."""
    raw = _line(recipe_text, UNRIGGED_KEY, in_section=True)
    names = [part.strip() for part in raw.split(",")]
    if not raw or any(not _NAME.fullmatch(name) for name in names) or len(set(names)) != len(names):
        raise FreezeIntegrityError(
            f"the recipe's {UNRIGGED_KEY} {raw!r} must be model names separated by commas, none repeated (TC-MU6-11)"
        )
    return tuple(sorted(names))


def check_roster_names(unrigged: Iterable[str], roster_names: Iterable[str]) -> None:
    """Before any model is built: every model the recipe names as unrigged is in the roster (none dropped)."""
    dropped = sorted(set(unrigged) - set(roster_names))
    if dropped:
        raise FreezeIntegrityError(
            f"the recipe's {UNRIGGED_KEY} names {dropped}, which the roster does not hold: an unrigged model was "
            "dropped after the freeze (TC-MU6-11)"
        )


def check_built_roster(unrigged: Iterable[str], flags: Mapping[str, Mapping[str, bool]]) -> None:
    """Once every model of a world is built, before any rollout: the models that are neither baselines nor
    fixtures (their own flags, models ADR-M1) are exactly the recipe's `unrigged_models`."""
    built = {name for name, f in flags.items() if not f["is_baseline"] and not f["is_fixture"]}
    added, missing = sorted(built - set(unrigged)), sorted(set(unrigged) - built)
    if added or missing:
        parts = ([f"{added} built as unrigged but not named" if added else ""]
                 + [f"{missing} named but built as a baseline, a fixture or not at all" if missing else ""])
        raise FreezeIntegrityError(
            f"the roster's unrigged models are not the recipe's {UNRIGGED_KEY} {list(unrigged)}: "
            + "; ".join(p for p in parts if p) + " (TC-MU6-11)"
        )
