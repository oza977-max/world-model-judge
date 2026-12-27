"""wmj.harness.run — `wmj run` and `wmj verify` (reporting §3 and ADR-R5; P6-C01b).

In plain words: `wmj run` is the real run, in five steps:
1. It checks, before anything else, everything the result depends on (`CHECK_ORDER`, below): the
   confidentiality scan; no override of the maths library; the pre-registration (the freeze exists, the frozen
   files are unchanged, the freeze came before this run); the machine is the recipe's reference set-up; the
   private confidentiality terms are loaded; no uncommitted code; the freeze has been pushed to `origin`; every
   setting the recipe pins equals the code (`harness.freeze_integrity`). If any check fails it stops, naming
   what failed, and nothing has been trained or measured (backlog A42).
2. It takes the recipe, the thresholds, the matching margin and the run seed from the exact bytes that were
   just checked. Nothing in `prereg/` is read twice.
3. It runs every model on every world (`harness.trials`). Each model's own pre-registration entry is checked
   after it is built and before it is run, and once every model of a world is built the unrigged ones must be
   exactly the recipe's `unrigged_models`.
4. Once every verdict exists, it measures MU-5's accuracy match (`accuracy_match`): for every world, task,
   region and baseline, how far apart the two unrigged models' one-step skill is. A cell is matched only when
   the difference is strictly less than the recipe's margin. A cell that is not matched stops nothing and changes
   no number: it is published unchanged and marked (models ADR-M3, "publish and mark"); nothing is re-run.
5. It hands the envelopes and that record to the writer, which writes `out/`, with the commit that ran, every code
   file changed since the freeze and every accuracy-match cell recorded in the manifest and printed on the
   results page; each cell that is not matched is also marked in Chart 4.

`wmj verify` is the sceptic's command. It does the same run into a fresh temporary folder and compares the
verdict files and the run manifest with the published copies in `published/`. The machine description in the
manifest (the runtime fingerprint) is set aside and reported: identical bytes are promised only on the same
CPU family and library build (backlog A29).
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from wmj.errors import WmjError
from wmj.harness import confidentiality, freeze_integrity, trials
from wmj.harness.fingerprint import runtime_fingerprint
from wmj.harness.prereg import (
    certify_prereg,
    check_model_entry,
    parse_matching_margin,
    parse_run_seed,
    within_matching_margin,
)
from wmj.harness.serialize import canonical_serialize
from wmj.harness.training import parse_training_recipe
from wmj.harness.trials import RunConfig
from wmj.reporting.writer import check_out_dir, write_run

OUT_DIR = "out"
PUBLISHED_DIR = "published"
THRESHOLDS_FILE = "prereg/thresholds.json"
MANIFEST = "run-manifest.json"
VERDICTS = "verdicts"
FINGERPRINT_KEY = "runtime_fingerprint"


class RunCommandError(WmjError):
    """`wmj run` or `wmj verify` cannot go ahead; the message says what is missing and what to do."""


class AccuracyMatchError(WmjError):
    """The verdicts cannot be read as MU-5's pair (a fault in the run, reported as failed, never a refusal): an
    unmatched cell is never this error, it is published and marked."""


@dataclass(frozen=True)
class _Entry:
    """A model as the pre-registration check sees it: its roster name and its two flags."""

    name: str
    is_baseline: bool
    is_fixture: bool


def platform_name() -> str:
    """judge §5: the coarse composite, so two machines of the same kind record the same platform."""
    return f"{sys.platform}-{platform.machine()}"


HOOKS_PATH = ".githooks"
HOOKS = ("pre-commit", "commit-msg", "pre-merge-commit")


def startup_gates(repo: Path) -> tuple[str, ...]:
    """The checks `wmj run` and `wmj verify` make before anything else (NF-4; cross-cutting, the second layer).

    They repeat the whole confidentiality scan, whether or not the commit hooks ever ran, and check that the
    hooks are switched on (`git config core.hooksPath .githooks`). Every problem is collected and reported
    together. With no terms configured the scan still runs its generic patterns, so a sceptic without the
    owner's private list can run `verify`; the configured terms are what the owner's own runs add. Returns the
    terms used."""
    repo = Path(repo)
    problems: list[str] = []
    terms: tuple[str, ...] = ()
    try:
        terms = confidentiality.load_terms(repo / confidentiality.LOCAL_TERMS)
        matches = confidentiality.scan_repository(repo, terms)
        if matches:
            problems.append("the confidentiality scan found (NF-4):\n" + confidentiality.format_report(matches))
    except confidentiality.ConfidentialityError as error:
        problems.append(f"the confidentiality scan could not run: {error}")
    try:
        configured = confidentiality.git_config(repo, "core.hooksPath")
    except confidentiality.ConfidentialityError as error:
        configured = None
        problems.append(f"cannot read the git settings: {error}")
    else:
        if configured != HOOKS_PATH:
            problems.append(
                f"the commit hooks are not switched on (core.hooksPath is {configured or 'unset'}): run "
                f"`git config core.hooksPath {HOOKS_PATH}` once in this clone"
            )
    missing = [hook for hook in HOOKS if not (repo / HOOKS_PATH / hook).is_file()
               or not os.access(repo / HOOKS_PATH / hook, os.X_OK)]  # git silently skips a hook it cannot run
    if configured == HOOKS_PATH and missing:
        problems.append(f"the commit hooks {missing} are missing from {HOOKS_PATH}/ or cannot be run")
    if problems:  # a git error or a hooks path can hold a configured term: withhold before showing
        shown = [confidentiality.withhold(p, terms) if terms else confidentiality.safe_message(p, repo) for p in problems]
        raise RunCommandError("startup checks failed:\n" + "\n".join(f"* {p}" for p in shown))
    return terms


def scan_coverage(repo: Path) -> str:
    """In words, what the confidentiality scan searched for (printed by the CLI after a run)."""
    try:
        terms = confidentiality.load_terms(Path(repo) / confidentiality.LOCAL_TERMS)
    except confidentiality.ConfidentialityError:
        return "the confidentiality scan's terms could not be read"
    if not terms:
        return "the confidentiality scan used the generic patterns only (no private terms configured)"
    return f"the confidentiality scan used {len(terms)} private term(s) and the generic patterns"


# The order of the checks `judged_run` makes before any model is built (P6-C02d pinned decision 1). Each is a
# refusal that names what failed. "run" marks the checks only `wmj run` makes; `wmj verify` makes the others.
CHECK_ORDER = (
    ("startup gates: the full confidentiality scan and the hooks switched on (NF-4)", "both"),
    ("no maths-library override in the environment (ADR-002 rule 1)", "both"),
    ("the pre-registration certified: the freeze, the four files byte-equal, the order (models ADR-M5)", "both"),
    ("this machine is the recipe's reference_environment (ADR-002 rule 1)", "run"),
    ("at least one private confidentiality term loaded (NF-4)", "run"),
    ("the code lock: nothing uncommitted or untracked under src/, pyproject.toml, requirements.lock", "run"),
    ("the freeze commit witnessed on origin", "run"),
    ("the output folder usable", "both"),
    ("prereg/thresholds.json: one JSON object, no key repeated, usable for every world", "both"),
    ("every measurement definition and training constant equals the code (ADR-003 'Freeze integrity')", "both"),
    ("the recipe names exactly two unrigged models, the pair MU-5's accuracy match compares (models ADR-M3)", "both"),
    ("every model the recipe names as unrigged is in the roster", "both"),
)
# ... and once every model of a world is built, before any rollout: the unrigged models are exactly the recipe's.


class RepeatedKeyError(ValueError):
    """A JSON object names the same key twice: a later copy would silently replace the one that was checked."""

    def __init__(self, keys: list[str]) -> None:
        super().__init__(f"a key appears twice: {keys}")
        self.keys = keys


def judged_run(repo: Path, out_dir: Path, *, now: int | None = None, gated: bool = False,
               command: str = "run") -> Path:
    """The whole run: the checks in `CHECK_ORDER`, then every model, then `out_dir` written. Returns `out_dir`.

    `gated=True` says the caller has just run `startup_gates` (as `verify` does), so they are not repeated.
    `command="verify"` is `wmj verify`'s fresh run: it skips the checks marked "run" in `CHECK_ORDER` (a reader
    has no private terms and may be on another machine; verify compares the code itself, reporting §3)."""
    if command not in ("run", "verify"):
        raise RunCommandError(f"judged_run is for `wmj run` or `wmj verify`, not {command!r}")
    repo = Path(repo)
    if not gated:
        startup_gates(repo)
    try:
        freeze_integrity.check_environment_overrides()
    except freeze_integrity.FreezeIntegrityError as error:
        raise RunCommandError(str(error)) from error
    certified = certify_prereg(repo, [], run_timestamp=int(time.time()) if now is None else now)
    recipe, prediction = certified.text("recipe.md"), certified.text("prediction.md")
    fingerprint = runtime_fingerprint()
    try:
        if command == "run":
            freeze_integrity.check_reference_environment(recipe, fingerprint)
            freeze_integrity.check_private_terms(confidentiality.load_terms(repo / confidentiality.LOCAL_TERMS))
            freeze_integrity.check_code_lock(repo)
            freeze_integrity.check_freeze_witnessed(repo, certified.freeze_sha)
        commit = freeze_integrity.code_commit(repo)
        changed = freeze_integrity.changed_since_freeze(repo, certified.freeze_sha, commit)
    except (freeze_integrity.FreezeIntegrityError, confidentiality.ConfidentialityError) as error:
        raise RunCommandError(confidentiality.safe_message(str(error), repo)) from error
    check_out_dir(out_dir)  # a folder in the way is refused now, not after the whole run
    try:
        thresholds = json.loads(certified.text("thresholds.json"), object_pairs_hook=_no_repeats)
    except RepeatedKeyError as error:
        raise RunCommandError(
            f"{THRESHOLDS_FILE} repeats the key(s) {', '.join(repr(k) for k in error.keys)}: JSON keeps only the last "
            "copy, so a later line would silently replace the value that was checked"
        ) from error
    except (ValueError, RecursionError) as error:
        raise RunCommandError(f"{THRESHOLDS_FILE} is not valid JSON: {error}") from error
    if type(thresholds) is not dict:
        raise RunCommandError(f"{THRESHOLDS_FILE} must hold one JSON object of thresholds")
    for world_name, world in sorted(trials.WORLDS.items()):  # a thresholds file the run cannot use is a refusal
        try:
            trials.judge_thresholds(thresholds, world_name, world.scale)
        except (trials.TrialsError, WmjError) as error:
            raise RunCommandError(f"{THRESHOLDS_FILE} cannot be used: {error}") from error
    seed = parse_run_seed(recipe)
    margin = parse_matching_margin(recipe)
    config = RunConfig(run_seed=seed, recipe=parse_training_recipe(recipe), thresholds=thresholds)
    try:
        freeze_integrity.check_measurement_definitions(recipe, config)
        unrigged = freeze_integrity.parse_unrigged_models(recipe)
        if len(unrigged) != 2:  # MU-5 is a fixed pairwise comparison between the two named models (models ADR-M3)
            raise RunCommandError(
                f"the recipe's {freeze_integrity.UNRIGGED_KEY} names {list(unrigged)}: MU-5's accuracy match "
                "compares exactly two unrigged models, so the recipe must name exactly two (models ADR-M3)"
            )
        freeze_integrity.check_roster_names(unrigged, trials.roster())
    except freeze_integrity.FreezeIntegrityError as error:
        raise RunCommandError(str(error)) from error
    meta = {"seed": seed, "platform": platform_name(), "prereg_commit": certified.freeze_sha,
            "thresholds_file": THRESHOLDS_FILE}

    entries = freeze_integrity.without_section(recipe)  # the unrigged_models line is not itself an entry

    def admit(name: str, flags: dict) -> None:  # stage 2: before this model is run, never after
        check_model_entry(entries, prediction, _Entry(name, flags["is_baseline"], flags["is_fixture"]))

    def admit_roster(flags: dict) -> None:  # every model built, nothing rolled out yet
        try:
            freeze_integrity.check_built_roster(unrigged, flags)
        except freeze_integrity.FreezeIntegrityError as error:
            raise RunCommandError(str(error)) from error

    result = trials.run_trials(config, meta, admit=admit, admit_roster=admit_roster)
    provenance = {"code_commit": commit, "changed_since_freeze": changed,
                  "environment_overrides_refused": list(freeze_integrity.OVERRIDES_REFUSED)}
    matches = accuracy_match(result.envelopes, unrigged, margin)  # after every verdict exists; never a refusal
    write_run(result.envelopes, result.baseline_names, Path(out_dir), margin, fingerprint, provenance=provenance,
              accuracy_match=matches)
    return Path(out_dir)


def accuracy_match(envelopes: list[dict], unrigged: tuple[str, ...], margin: float) -> list[dict]:
    """MU-5's accuracy match, one cell per (world, task, region, baseline) (models ADR-M3; TC-MU5-01, TC-MU5-06).

    In plain words: for each world, each (task, region) entry of the two unrigged models' skill blocks, and each of
    the two baselines the skill block compares against (`persistence`, then `linear`), the cell records both
    models' one-step skill, read unchanged from their verdicts, and the difference between them. The difference is
    **signed**: the first model of the pair minus the second, the pair in the recipe's `unrigged_models` order
    (sorted by name, `freeze_integrity.parse_unrigged_models`). `matched` is the one pre-registered test,
    `harness.prereg.within_matching_margin` (strictly less than the margin, either way round), asked here and
    nowhere else in the harness. Worlds come in sorted order, (task, region) pairs in sorted order within a world,
    and the baselines in the skill block's own order, so the record is the same on every run of the same verdicts.

    A cell that is not matched is recorded like any other: nothing is refused and nothing is re-run. Only a run
    whose verdicts cannot be read as the pair (one missing, a fixture, two models judged on different tasks or
    regions) is an `AccuracyMatchError`: a fault in the run, never a judgment."""
    if len(unrigged) != 2 or len(set(unrigged)) != 2:
        raise AccuracyMatchError(f"MU-5 compares exactly two different unrigged models, got {list(unrigged)}")
    first, second = unrigged
    worlds: dict[str, dict[str, list[dict]]] = {}
    for env in envelopes:
        worlds.setdefault(env["verdict"]["world"], {}).setdefault(env["model_name"], []).append(env)
    cells = []
    for world in sorted(worlds):
        skills = []
        for name in (first, second):
            found = worlds[world].get(name, [])
            if len(found) != 1:
                raise AccuracyMatchError(f"world {world!r}: unrigged model {name!r} has {len(found)} envelopes, not one")
            if found[0]["is_fixture"]:
                raise AccuracyMatchError(f"world {world!r}: {name!r} is a fixture; MU-5 compares the unrigged models")
            skills.append({(e["task"], e["region"]): e for e in found[0]["verdict"]["skill"]["per_task_region"]})
        if set(skills[0]) != set(skills[1]):
            raise AccuracyMatchError(
                f"world {world!r}: {first!r} and {second!r} were judged on different (task, region) pairs, so their "
                "skill cannot be compared cell by cell"
            )
        for task, region in sorted(skills[0]):
            for baseline in trials.BASELINES:
                skill_a = skills[0][(task, region)][f"vs_{baseline}"]
                skill_b = skills[1][(task, region)][f"vs_{baseline}"]
                cells.append({"world": world, "task": task, "region": region, "baseline": baseline,
                              "model_a": first, "skill_a": skill_a, "model_b": second, "skill_b": skill_b,
                              "difference": skill_a - skill_b,
                              "matched": within_matching_margin(skill_a, skill_b, margin=margin)})
    return cells


@dataclass(frozen=True)
class VerifyReport:
    identical: bool  # every verdict file and the manifest (machine description aside) match the published copies
    lines: tuple[str, ...]  # what was found, in plain words, one line each


def _published(repo: Path) -> Path:
    """The published folder, checked before the run so a broken one is refused before any work."""
    published = repo / PUBLISHED_DIR
    if not (published / VERDICTS).is_dir() or not (published / MANIFEST).is_file():
        raise RunCommandError(
            f"nothing to verify against: {PUBLISHED_DIR}/{VERDICTS}/ and {PUBLISHED_DIR}/{MANIFEST} hold the "
            "published run, and they are committed only after the real run (P6-C03)"
        )
    _manifest_without_machine(published / MANIFEST)  # every check compare_runs will make, made now
    for entry in (published / VERDICTS).iterdir():  # and every published verdict can be read, before the run
        if entry.is_file():
            _bytes(entry)
    return published


def _no_repeats(pairs: list) -> dict:
    """A JSON object hook that refuses a key named twice (`RepeatedKeyError`, a `ValueError`), at any depth."""
    keys = [key for key, _value in pairs]
    if len(set(keys)) != len(keys):
        raise RepeatedKeyError(sorted({k for k in keys if keys.count(k) > 1}))
    return dict(pairs)


def _read_manifest(path: Path) -> tuple[dict, bytes]:
    """A run manifest as data, and its bytes. A file that is not one plain JSON object is refused in words."""
    try:
        data = path.read_bytes()
        parsed = json.loads(data.decode("utf-8"), object_pairs_hook=_no_repeats)
    except (OSError, ValueError, RecursionError) as error:  # bad UTF-8, bad JSON, a repeated key, absurd nesting
        raise RunCommandError(f"{path} is not a readable run manifest: {error}") from error
    if type(parsed) is not dict:
        raise RunCommandError(f"{path} is not a run manifest (one JSON object)")
    return parsed, data


def _manifest_without_machine(path: Path) -> tuple[bytes, object, bool]:
    """The manifest without its machine description, in canonical form; that description; and whether the
    file's own bytes are already canonical (the writer only ever writes canonical bytes)."""
    data, raw = _read_manifest(path)
    try:
        canonical = raw == canonical_serialize(data)
        machine = data.pop(FINGERPRINT_KEY, None)
        return canonical_serialize(data), machine, canonical
    except (WmjError, RecursionError) as error:  # NaN, Infinity, or nesting too deep to write back
        raise RunCommandError(f"{path} is not a run manifest the writer could have written: {error}") from error


def _bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise RunCommandError(f"cannot read {path}: {error}") from error


def _entries(folder: Path, lines: list) -> dict[str, Path]:
    """The plain files in `folder`. Anything else there (a folder, a link) is named as a difference."""
    files = {}
    for entry in sorted(folder.iterdir()):
        if entry.is_symlink() or not entry.is_file():
            lines.append(f"differ: {folder.parent.name}/{folder.name}/{entry.name} is not a plain file")
        else:
            files[entry.name] = entry
    return files


def compare_runs(fresh: Path, published: Path) -> VerifyReport:
    """Compare a fresh `out/` with the published copies, file by file and byte by byte."""
    lines: list[str] = []
    fresh_files, published_files = _entries(fresh / VERDICTS, lines), _entries(published / VERDICTS, lines)
    same = not lines
    fresh_names, published_names = set(fresh_files), set(published_files)
    for name in sorted(published_names - fresh_names):
        same = False
        lines.append(f"differ: {VERDICTS}/{name} is published but this run did not produce it")
    for name in sorted(fresh_names - published_names):
        same = False
        lines.append(f"differ: {VERDICTS}/{name} was produced but is not published")
    for name in sorted(fresh_names & published_names):
        if _bytes(fresh_files[name]) != _bytes(published_files[name]):
            same = False
            lines.append(f"differ: {VERDICTS}/{name} is not byte-identical to the published copy")
    fresh_manifest, fresh_machine, _ = _manifest_without_machine(fresh / MANIFEST)
    published_manifest, published_machine, canonical = _manifest_without_machine(published / MANIFEST)
    if not canonical:
        same = False
        lines.append(f"differ: {MANIFEST} is not in the form the writer writes (its bytes were changed by hand)")
    if fresh_manifest != published_manifest:
        same = False
        lines.append(f"differ: {MANIFEST} (seed, platform, freeze commit, thresholds file or library versions)")
    if fresh_machine != published_machine:
        lines.append(
            "note: this machine is described differently from the one that made the published run (the runtime "
            "fingerprint). Identical bytes are promised only on the same CPU family and library build; "
            "if anything above differs, that may be why."
        )
    if same:
        lines.insert(0, f"identical: all {len(fresh_names)} verdict files and the run manifest match the published "
                        "copies, byte for byte (the manifest's machine description aside)")
    return VerifyReport(same, tuple(lines))


def verify(repo: Path, *, now: int | None = None, gated: bool = False) -> VerifyReport:
    """`wmj verify`: run again into a temporary folder and compare with `published/`.

    `gated=True` says the caller has just run `startup_gates` (the CLI does, to report them), so not again."""
    repo = Path(repo)
    if not gated:
        startup_gates(repo)
    published = _published(repo)
    scratch = Path(tempfile.mkdtemp(prefix="wmj-verify-"))
    try:
        fresh = judged_run(repo, scratch / OUT_DIR, now=now, gated=True, command="verify")
        return compare_runs(fresh, published)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
